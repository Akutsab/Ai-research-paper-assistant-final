"""Central configuration. Everything can be overridden with environment variables / a .env file."""
import os
from pathlib import Path

try:  # optional: load a local .env during development
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT_DIR = Path(__file__).resolve().parent.parent

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", ROOT_DIR / "artifacts"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))

# Models
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")  # RAG embeddings
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-3-flash-preview")
DEFAULT_REC_MODEL = "all-MiniLM-L6-v2"  # recommender (must match the saved embeddings)

# Bring-your-own-key: when True (default) /chat requires the caller's own Gemini key in the
# X-Gemini-Key header and the server's GOOGLE_API_KEY is never used for API requests.
REQUIRE_USER_KEY = os.getenv("REQUIRE_USER_KEY", "true").strip().lower() in {"1", "true", "yes"}

# RAG settings (same values as the original notebook)
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120
RETRIEVE_K = 6
RETRIEVE_FETCH_K = 20
HISTORY_MESSAGES = 8  # last 4 exchanges
