"""Facade that wires the classifier, recommender and RAG together."""
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from app import config
from app.utils.text import extract_abstract, guess_title


class PaperAssistant:
    def __init__(self, artifacts_dir=None, data_dir=None,
                 classifier=None, recommender=None, rag=None):
        from app.services.rag import PaperRAG
        from app.services.tools import build_tools

        artifacts_dir = Path(artifacts_dir or config.ARTIFACTS_DIR)
        self.data_dir = Path(data_dir or config.DATA_DIR)
        if classifier is None:  # imported lazily: TensorFlow is only needed when actually loading it
            from app.services.classifier import PaperClassifier

            classifier = PaperClassifier(artifacts_dir)
        if recommender is None:
            from app.services.recommender import PaperRecommender

            recommender = PaperRecommender(artifacts_dir)
        self.classifier = classifier
        self.recommender = recommender
        self.rag = rag or PaperRAG(data_dir=self.data_dir)
        self.tools = build_tools(self.classifier, self.recommender, self.rag)
        self.histories = {}

    # ---- thin wrappers
    def classify(self, text, threshold=0.5, top_k=5):
        return self.classifier.predict(text, threshold=threshold, top_k=top_k)

    def recommend(self, query, k=5):
        return self.recommender.recommend(query, k=k)

    def list_papers(self):
        return self.rag.list_papers()

    def remove_paper(self, name):
        return self.rag.remove_paper(name)

    @property
    def chunk_count(self):
        return len(self.rag.chunks)

    # ---- the merged workflow: index + classify + recommend
    def analyze_pdf(self, path, paper_name=None, k=5) -> dict:
        info = self.rag.index_pdf(path, paper_name)
        first = info.pop("first_page_text")
        meta_title = info.pop("meta_title")
        abstract = extract_abstract(first)
        info["title"] = guess_title(first, meta_title, info["paper"])
        info["abstract"] = abstract
        info["classification"] = self.classify(abstract)
        info["similar_papers"] = self.recommend(abstract, k=k)
        return info

    # ---- chat
    def reset(self, session_id="default"):
        self.histories[session_id] = []

    def ask(self, question, session_id="default", mode="hybrid", use_tools=False, api_key=None) -> dict:
        history = self.histories.setdefault(session_id, [])
        llm = self.rag.make_llm(api_key)  # the caller's own Gemini key, if they sent one
        if use_tools:
            from app.services.tools import run_tool_agent

            answer, used = run_tool_agent(llm, self.tools, history, question)
            result = {"answer": answer, "sources": [], "rewritten_query": question, "tools_used": used}
        else:
            result = self.rag.answer(question, history, mode=mode, llm=llm)
            result["tools_used"] = []
        history += [HumanMessage(content=question), AIMessage(content=result["answer"])]
        self.histories[session_id] = history[-config.HISTORY_MESSAGES:]
        return result
