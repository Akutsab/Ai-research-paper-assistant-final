"""RAG + assistant tests using fake embeddings and a fake LLM (no downloads, no API key)."""
import pytest

fitz = pytest.importorskip("fitz")
pytest.importorskip("chromadb")
pytest.importorskip("langchain_chroma")
pytest.importorskip("rank_bm25")

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from app.services.assistant import PaperAssistant
from app.services.rag import PaperRAG

ABSTRACT = ("We propose the zebracorn network, a novel architecture for sequence modelling that "
            "relies entirely on attention mechanisms and dispenses with recurrence. Experiments on "
            "translation benchmarks show better quality while requiring less training time. ") * 2


def make_pdf(path, title="Zebracorn Networks For Sequences"):
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_textbox(fitz.Rect(40, 40, 550, 120), title, fontsize=16)
    p1.insert_textbox(fitz.Rect(40, 130, 550, 500), "Abstract\n" + ABSTRACT + "\n1 Introduction\nIntro text.", fontsize=10)
    p2 = doc.new_page()
    p2.insert_textbox(fitz.Rect(40, 40, 550, 400), "Results section. The quokkafish dataset was used for evaluation. " * 5, fontsize=10)
    doc.save(str(path))
    doc.close()
    return path


class FakeClassifier:
    def predict(self, text, threshold=0.5, top_k=5):
        return {"labels": ["cs.LG"], "top_predictions": [{"label": "cs.LG", "probability": 0.9}]}


class FakeRecommender:
    def recommend(self, query, k=5):
        return [{"title": "Some Similar Paper", "score": 0.8}][:k]


@pytest.fixture
def rag(tmp_path):
    return PaperRAG(data_dir=tmp_path / "data", embeddings=DeterministicFakeEmbedding(size=32),
                    llm=GenericFakeChatModel(messages=iter(["The quokkafish dataset was used [1].", "again [2]"])))


def test_index_list_remove_and_reindex(rag, tmp_path):
    pdf = make_pdf(tmp_path / "zebra.pdf")
    info = rag.index_pdf(pdf)
    assert info["pages"] == 2 and info["chunks"] >= 2
    assert rag.list_papers()[0]["paper"] == "zebra"
    n = len(rag.chunks)
    rag.index_pdf(pdf)  # same name: replaced, not duplicated
    assert len(rag.chunks) == n
    assert rag.remove_paper("zebra") == n and rag.chunks == [] and rag.bm25 is None
    assert rag.retrieve("anything") == []


def test_hybrid_finds_keyword_chunk_and_page_numbers_are_1_indexed(rag, tmp_path):
    rag.index_pdf(make_pdf(tmp_path / "zebra.pdf"))
    docs = rag.retrieve("quokkafish", k=3, mode="hybrid")
    assert any("quokkafish" in d.page_content and d.metadata["page"] == 2 for d in docs)
    assert rag.retrieve("quokkafish", k=3, mode="mmr")  # original retriever still works


def test_chunks_survive_restart(rag, tmp_path):
    rag.index_pdf(make_pdf(tmp_path / "zebra.pdf"))
    again = PaperRAG(data_dir=rag.data_dir, embeddings=DeterministicFakeEmbedding(size=32))
    assert len(again.chunks) == len(rag.chunks) and again.bm25 is not None


def test_answer_has_sources_only_when_cited(rag, tmp_path):
    assert "No papers" in rag.answer("hi", [])["answer"]
    rag.index_pdf(make_pdf(tmp_path / "zebra.pdf"))
    out = rag.answer("what dataset?", [])
    assert out["sources"] and out["sources"][0]["paper"] == "zebra"


def test_assistant_analyze_pdf_and_chat_memory(rag, tmp_path):
    a = PaperAssistant(data_dir=tmp_path / "data", classifier=FakeClassifier(),
                       recommender=FakeRecommender(), rag=rag)
    res = a.analyze_pdf(make_pdf(tmp_path / "zebra.pdf"))
    assert res["classification"]["labels"] == ["cs.LG"] and res["similar_papers"][0]["title"] == "Some Similar Paper"
    assert res["abstract"].startswith("We propose the zebracorn")
    assert res["title"].startswith("Zebracorn")
    a.ask("q1")
    assert len(a.histories["default"]) == 2
    a.reset()
    assert a.histories["default"] == []
