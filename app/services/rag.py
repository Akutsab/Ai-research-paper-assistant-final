"""RAG over uploaded papers: indexing, hybrid retrieval (BM25 + embeddings), cited answers."""
import re
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from app import config
from app.prompts import ANSWER_SYSTEM, REWRITE_SYSTEM
from app.utils.text import clean_research_text, format_context, tokenize


class PaperRAG:
    """`embeddings` and `llm` can be injected (used by the tests); otherwise they are created lazily."""

    def __init__(self, data_dir=None, embeddings=None, llm=None,
                 embedding_model=None, gemini_model=None):
        self.data_dir = Path(data_dir or config.DATA_DIR)
        (self.data_dir / "uploads").mkdir(parents=True, exist_ok=True)
        self.gemini_model = gemini_model or config.GEMINI_MODEL
        self._llm = llm

        if embeddings is None:
            from langchain_huggingface import HuggingFaceEmbeddings

            embeddings = HuggingFaceEmbeddings(
                model_name=embedding_model or config.EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        self.embeddings = embeddings

        from langchain_chroma import Chroma

        self.store = Chroma(
            collection_name="research_papers",
            embedding_function=self.embeddings,
            persist_directory=str(self.data_dir / "chroma"),
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.chunks = []
        self.bm25 = None
        self._load_chunks_from_store()

    # ------------------------------------------------------------------ LLM
    @property
    def llm(self):
        """Created on first use so the API can start (and classify/recommend) without a Gemini key."""
        if self._llm is None:
            from langchain_google_genai import ChatGoogleGenerativeAI

            self._llm = ChatGoogleGenerativeAI(model=self.gemini_model, temperature=0)
        return self._llm

    def make_llm(self, api_key=None):
        """LLM for one request. A caller-supplied key is used for that call only and never stored."""
        if api_key:
            if self._llm is not None:  # injected (tests)
                return self._llm
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(model=self.gemini_model, temperature=0, google_api_key=api_key)
        return self.llm

    # ------------------------------------------------------------------ indexing
    def _load_chunks_from_store(self):
        data = self.store.get(include=["documents", "metadatas"])
        self.chunks = [
            Document(page_content=d, metadata=m)
            for d, m in zip(data.get("documents") or [], data.get("metadatas") or [])
        ]
        self._rebuild_bm25()

    def _rebuild_bm25(self):
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in self.chunks]) if self.chunks else None

    def remove_paper(self, name: str) -> int:
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.metadata.get("paper") != name]
        removed = before - len(self.chunks)
        if removed:
            self.store._collection.delete(where={"paper": name})
            self._rebuild_bm25()
        return removed

    def index_pdf(self, path, paper_name=None) -> dict:
        import fitz  # PyMuPDF

        path = Path(path)
        name = paper_name or path.stem
        self.remove_paper(name)  # re-uploading replaces the old copy

        with fitz.open(str(path)) as pdf:
            raw_pages = [page.get_text() for page in pdf]
            meta_title = (pdf.metadata or {}).get("title") or ""
        if not raw_pages:
            raise ValueError("No pages could be read from this PDF.")

        first_raw = raw_pages[0]
        pages = [
            Document(page_content=clean_research_text(text),
                     metadata={"paper": name, "page": i})  # 1-indexed page numbers
            for i, text in enumerate(raw_pages, 1)
        ]

        new_chunks = self.splitter.split_documents(pages)
        if new_chunks:
            self.store.add_documents(new_chunks)
            self.chunks.extend(new_chunks)
            self._rebuild_bm25()
        return {"paper": name, "pages": len(pages), "chunks": len(new_chunks),
                "first_page_text": first_raw, "meta_title": meta_title}

    def list_papers(self) -> list:
        counts = {}
        for c in self.chunks:
            n = c.metadata.get("paper", "?")
            counts[n] = counts.get(n, 0) + 1
        return [{"paper": n, "chunks": counts[n]} for n in sorted(counts)]

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, query: str, k: int = None, mode: str = "hybrid") -> list:
        """mode='mmr'    -> original diverse vector search
           mode='hybrid' -> MMR vector search + BM25 keyword search fused with Reciprocal Rank Fusion"""
        k = k or config.RETRIEVE_K
        if not self.chunks:
            return []
        vec_docs = self.store.max_marginal_relevance_search(
            query, k=k, fetch_k=config.RETRIEVE_FETCH_K)
        if mode == "mmr" or self.bm25 is None:
            return vec_docs

        scores = self.bm25.get_scores(tokenize(query))
        top_idx = np.argsort(-scores)[:k]
        bm_docs = [self.chunks[i] for i in top_idx if scores[i] > 0]

        fused = {}
        for ranked in (vec_docs, bm_docs):
            for rank, d in enumerate(ranked):
                key = (d.metadata.get("paper"), d.metadata.get("page"), d.page_content)
                if key not in fused:
                    fused[key] = [d, 0.0]
                fused[key][1] += 1.0 / (60 + rank + 1)  # RRF, constant 60
        ordered = sorted(fused.values(), key=lambda x: -x[1])
        return [d for d, _ in ordered][:k]

    # ------------------------------------------------------------------ question answering
    def answer(self, question: str, history: list, mode: str = "hybrid", llm=None) -> dict:
        if not self.chunks:
            return {"answer": "No papers are indexed yet. Upload a PDF first.",
                    "sources": [], "rewritten_query": question}

        llm = llm or self.llm
        query = question
        if history:  # turn follow-ups into standalone queries
            rewrite = ChatPromptTemplate.from_messages([
                ("system", REWRITE_SYSTEM), MessagesPlaceholder("history"), ("human", "{question}"),
            ]) | llm | StrOutputParser()
            query = rewrite.invoke({"question": question, "history": history})

        docs = self.retrieve(query, mode=mode)
        answer_chain = ChatPromptTemplate.from_messages([
            ("system", ANSWER_SYSTEM), MessagesPlaceholder("history"), ("human", "{question}"),
        ]) | llm | StrOutputParser()
        reply = answer_chain.invoke(
            {"question": question, "history": history, "context": format_context(docs)})

        sources = []
        if re.search(r"\[\d+\]", reply):  # only show sources if the answer cites something
            sources = [{"id": i, "paper": d.metadata["paper"], "page": d.metadata["page"]}
                       for i, d in enumerate(docs, 1)]
        return {"answer": reply, "sources": sources, "rewritten_query": query}
