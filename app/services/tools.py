"""LangChain tools the LLM can call, plus a small tool-calling loop."""
import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from app.prompts import AGENT_SYSTEM
from app.utils.text import msg_text


def build_tools(classifier, recommender, rag) -> list:
    @tool
    def search_papers(query: str) -> str:
        """Search the uploaded research papers and return the most relevant passages with paper name and page."""
        docs = rag.retrieve(query, mode="hybrid")
        if not docs:
            return "No indexed papers or no relevant passages."
        return "\n\n".join(
            f"[{d.metadata['paper']}, p.{d.metadata['page']}]\n{d.page_content}" for d in docs)

    @tool
    def classify_abstract(text: str) -> str:
        """Predict arXiv subject categories (e.g. cs.CV, cs.LG) for an abstract or paper summary."""
        return json.dumps(classifier.predict(text))

    @tool
    def recommend_similar_papers(title_or_abstract: str) -> str:
        """Recommend similar papers from the arXiv corpus given a paper title or abstract."""
        return json.dumps(recommender.recommend(title_or_abstract, k=5))

    @tool
    def list_indexed_papers() -> str:
        """List the uploaded papers that are currently indexed."""
        return json.dumps(rag.list_papers())

    return [search_papers, classify_abstract, recommend_similar_papers, list_indexed_papers]


def run_tool_agent(llm, tools, history, question, max_steps: int = 5):
    """Let the model call tools until it produces a final answer. Returns (answer, tools_used)."""
    tool_map = {t.name: t for t in tools}
    llm_tools = llm.bind_tools(tools)
    msgs = [SystemMessage(content=AGENT_SYSTEM)] + list(history) + [HumanMessage(content=question)]
    used, ai = [], None
    for _ in range(max_steps):
        ai = llm_tools.invoke(msgs)
        msgs.append(ai)
        if not ai.tool_calls:
            break
        for call in ai.tool_calls:
            t = tool_map.get(call["name"])
            try:
                out = t.invoke(call["args"]) if t else f"Unknown tool: {call['name']}"
            except Exception as e:  # send tool errors back to the model instead of crashing
                out = f"Tool error: {e}"
            used.append(call["name"])
            msgs.append(ToolMessage(content=str(out), tool_call_id=call["id"], name=call["name"]))
    answer = msg_text(ai) if ai is not None else ""
    return (answer or "I could not finish answering with the available tools."), used
