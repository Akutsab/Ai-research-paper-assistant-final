"""FastAPI service: classify, recommend, upload papers, chat."""
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from app import config, schemas

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "assistant" not in state:  # tests pre-fill `state` with a fake assistant
        from app.services.assistant import PaperAssistant  # heavy imports happen here, once

        state["assistant"] = PaperAssistant()
    yield
    state.clear()


app = FastAPI(
    title="AI Research Paper Assistant",
    description="Classify arXiv categories, recommend similar papers, and chat with uploaded papers (RAG).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def api_key_guard(request, call_next):
    """Optional shared password for the whole API: active only when API_KEY is set on the server."""
    expected = os.getenv("API_KEY")
    open_paths = {"/", "/health", "/docs", "/openapi.json", "/redoc"}
    if request.method == "OPTIONS":  # CORS preflight carries no custom headers: never block it
        return await call_next(request)
    if (expected and request.url.path not in open_paths
            and request.headers.get("X-API-Key") != expected):
        return JSONResponse({"detail": "Invalid or missing API key"}, status_code=401)
    return await call_next(request)


# CORS lets a browser app on another origin (e.g. the Flutter web UI) call this API.
# Added AFTER the guard so it is the outermost layer and answers preflight requests first.
# Restrict in production with CORS_ORIGINS="https://my-ui.example.com,https://other.example.com".
_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"], allow_headers=["*"])


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root():
    return """
    <html>
      <head><title>AI Research Paper Assistant</title></head>
      <body style="font-family: sans-serif; max-width: 600px; margin: 80px auto;">
        <h1>AI Research Paper Assistant</h1>
        <p>Classify arXiv categories, get similar paper recommendations, and chat with your papers.</p>
        <p><a href="/docs">Open the interactive API docs</a></p>
      </body>
    </html>
    """


def assistant():
    if "assistant" not in state:
        raise HTTPException(503, "Assistant is not loaded yet.")
    return state["assistant"]


@app.get("/health")
def health():
    a = assistant()
    return {"status": "ok", "indexed_chunks": a.chunk_count, "papers": len(a.list_papers()),
            "user_gemini_key_required": config.REQUIRE_USER_KEY or not os.getenv("GOOGLE_API_KEY")}


@app.post("/papers", response_model=schemas.UploadResponse)
def upload_papers(files: List[UploadFile] = File(...)):
    a = assistant()
    upload_dir = Path(a.data_dir) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for f in files:
        filename = Path(f.filename or "paper.pdf").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(400, f"{filename}: only PDF files are supported.")
        dest = upload_dir / re.sub(r"[^\w.\-]", "_", filename)
        dest.write_bytes(f.file.read())
        try:
            results.append(a.analyze_pdf(dest))
        except Exception as e:
            raise HTTPException(422, f"{filename}: could not process PDF ({e})")
    return {"papers": results}


@app.get("/papers")
def list_papers():
    return {"papers": assistant().list_papers()}


@app.delete("/papers/{name}")
def delete_paper(name: str):
    removed = assistant().remove_paper(name)
    if not removed:
        raise HTTPException(404, "Paper not found.")
    return {"deleted": name, "chunks_removed": removed}


@app.post("/classify", response_model=schemas.ClassifyResponse)
def classify(req: schemas.ClassifyRequest):
    return assistant().classify(req.text, threshold=req.threshold)


@app.post("/recommend", response_model=schemas.RecommendResponse)
def recommend(req: schemas.RecommendRequest):
    return {"recommendations": assistant().recommend(req.query, k=req.k)}


@app.post("/chat", response_model=schemas.ChatResponse)
def chat(
    req: schemas.ChatRequest,
    x_gemini_key: Optional[str] = Header(
        None, description="Your own Gemini API key (https://aistudio.google.com/apikey). "
                          "Used for this request only; the server never stores or logs it."),
):
    user_key = (x_gemini_key or "").strip() or None
    server_key_allowed = bool(os.getenv("GOOGLE_API_KEY")) and not config.REQUIRE_USER_KEY
    if user_key is None and not server_key_allowed:
        raise HTTPException(
            401, "Send your own Gemini API key in the X-Gemini-Key header "
                 "(get a free one at https://aistudio.google.com/apikey).")
    try:
        return assistant().ask(req.question, session_id=req.session_id, mode=req.mode,
                               use_tools=req.use_tools, api_key=user_key)
    except HTTPException:
        raise
    except Exception as e:
        msg = str(e)
        if user_key:
            msg = msg.replace(user_key, "***")  # never echo the key back
        if "API key" in msg or "API_KEY_INVALID" in msg:
            raise HTTPException(401, "Gemini rejected the API key. Check that it is correct and active.")
        raise HTTPException(502, f"LLM call failed: {msg[:500]}")


@app.post("/chat/reset")
def chat_reset(req: schemas.ResetRequest):
    assistant().reset(req.session_id)
    return {"status": "reset", "session_id": req.session_id}

from fastapi.staticfiles import StaticFiles

UI_DIR = Path(__file__).resolve().parent.parent / "paper_assistant_ui" / "build" / "web"
if UI_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=UI_DIR, html=True), name="ui")