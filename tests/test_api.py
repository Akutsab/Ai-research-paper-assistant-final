"""API tests with a fake assistant (no TensorFlow / models needed)."""
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main


class FakeAssistant:
    def __init__(self, tmp):
        self.data_dir = Path(tmp)
        self.papers = {}
        self.resets = []

    chunk_count = 3

    def classify(self, text, threshold=0.5, top_k=5):
        return {"labels": ["cs.LG"], "top_predictions": [{"label": "cs.LG", "probability": 0.9}]}

    def recommend(self, query, k=5):
        return [{"title": f"paper {i}", "score": 1 - i / 10} for i in range(k)]

    def analyze_pdf(self, path, paper_name=None, k=5):
        name = Path(path).stem
        self.papers[name] = 2
        return {"paper": name, "pages": 1, "chunks": 2, "title": "T", "abstract": "A",
                "classification": self.classify("x"), "similar_papers": self.recommend("x", 2)}

    def list_papers(self):
        return [{"paper": n, "chunks": c} for n, c in self.papers.items()]

    def remove_paper(self, name):
        return self.papers.pop(name, 0)

    def ask(self, question, session_id="default", mode="hybrid", use_tools=False, api_key=None):
        self.last_key = api_key
        return {"answer": f"echo:{question}", "sources": [{"id": 1, "paper": "p", "page": 2}],
                "rewritten_query": question, "tools_used": ["search_papers"] if use_tools else []}

    def reset(self, session_id="default"):
        self.resets.append(session_id)


@pytest.fixture
def client(tmp_path):
    main.state["assistant"] = FakeAssistant(tmp_path)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_classify_and_validation(client):
    ok = client.post("/classify", json={"text": "deep learning for computer vision " * 3})
    assert ok.status_code == 200 and ok.json()["labels"] == ["cs.LG"]
    assert client.post("/classify", json={"text": "too short"}).status_code == 422


def test_recommend(client):
    r = client.post("/recommend", json={"query": "attention", "k": 3})
    assert len(r.json()["recommendations"]) == 3


def test_upload_list_delete(client):
    files = [("files", ("my paper.pdf", io.BytesIO(b"%PDF-1.4 fake"), "application/pdf"))]
    r = client.post("/papers", files=files)
    assert r.status_code == 200 and r.json()["papers"][0]["paper"] == "my_paper"
    assert client.get("/papers").json()["papers"][0]["paper"] == "my_paper"
    assert client.delete("/papers/my_paper").status_code == 200
    assert client.delete("/papers/my_paper").status_code == 404


def test_upload_rejects_non_pdf(client):
    files = [("files", ("notes.txt", io.BytesIO(b"hi"), "text/plain"))]
    assert client.post("/papers", files=files).status_code == 400


def test_chat_and_reset(client):
    r = client.post("/chat", json={"question": "hi", "use_tools": True}, headers={"X-Gemini-Key": "k"})
    body = r.json()
    assert body["answer"] == "echo:hi" and body["tools_used"] == ["search_papers"]
    assert client.post("/chat/reset", json={"session_id": "s1"}).json()["status"] == "reset"
    assert client.post("/chat", json={"question": "x", "mode": "bogus"},
                       headers={"X-Gemini-Key": "k"}).status_code == 422


def test_chat_requires_users_own_key(client, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "owners-key")      # even if the server has a key...
    monkeypatch.setattr(main.config, "REQUIRE_USER_KEY", True)
    r = client.post("/chat", json={"question": "hi"})
    assert r.status_code == 401 and "X-Gemini-Key" in r.json()["detail"]
    assert client.get("/health").json()["user_gemini_key_required"] is True

    ok = client.post("/chat", json={"question": "hi"}, headers={"X-Gemini-Key": "  users-key  "})
    assert ok.status_code == 200
    assert main.state["assistant"].last_key == "users-key"   # trimmed, passed through, not the owner's


def test_server_key_fallback_only_when_allowed(client, monkeypatch):
    monkeypatch.setattr(main.config, "REQUIRE_USER_KEY", False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert client.post("/chat", json={"question": "hi"}).status_code == 401   # no server key at all
    monkeypatch.setenv("GOOGLE_API_KEY", "owners-key")
    assert client.post("/chat", json={"question": "hi"}).status_code == 200   # allowed + configured
    assert main.state["assistant"].last_key is None


def test_shared_api_key_guard(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.get("/health").status_code == 200                              # open path
    assert client.post("/recommend", json={"query": "abc"}).status_code == 401   # missing -> clean 401
    assert client.post("/recommend", json={"query": "abc"},
                       headers={"X-API-Key": "secret"}).status_code == 200


def test_bad_gemini_key_maps_to_401_and_is_not_echoed(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("400 API key not valid. key=users-key")
    monkeypatch.setattr(main.state["assistant"], "ask", boom)
    r = client.post("/chat", json={"question": "hi"}, headers={"X-Gemini-Key": "users-key"})
    assert r.status_code == 401 and "users-key" not in r.text
