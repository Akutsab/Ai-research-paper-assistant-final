import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import AIMessage

from app.services.tools import build_tools, run_tool_agent


class StubRAG:
    def retrieve(self, q, mode="hybrid"):
        return []

    def list_papers(self):
        return [{"paper": "p1", "chunks": 3}]


class StubClassifier:
    def predict(self, text):
        return {"labels": ["cs.CV"]}


class StubRecommender:
    def recommend(self, q, k=5):
        return [{"title": "x", "score": 1.0}]


class ScriptedLLM:
    """Pretends to be a tool-calling chat model: first asks for two tools, then answers."""

    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, msgs):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(content="", tool_calls=[
                {"name": "list_indexed_papers", "args": {}, "id": "a"},
                {"name": "classify_abstract", "args": {"text": "vision paper"}, "id": "b"},
                {"name": "does_not_exist", "args": {}, "id": "c"},
            ])
        tool_outputs = [m.content for m in msgs if m.type == "tool"]
        return AIMessage(content=[{"type": "text", "text": "Final: " + " | ".join(tool_outputs)}])


def test_tool_loop():
    tools = build_tools(StubClassifier(), StubRecommender(), StubRAG())
    assert {t.name for t in tools} == {"search_papers", "classify_abstract",
                                       "recommend_similar_papers", "list_indexed_papers"}
    answer, used = run_tool_agent(ScriptedLLM(), tools, [], "which papers?")
    assert used == ["list_indexed_papers", "classify_abstract", "does_not_exist"]
    assert '"p1"' in answer and "cs.CV" in answer and "Unknown tool" in answer
