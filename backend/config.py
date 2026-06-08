import os
from pathlib import Path

from dotenv import dotenv_values, load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(ENV_PATH)
DOTENV_VALUES = dotenv_values(ENV_PATH)

STORAGE_DIR = Path(os.environ.get("RAG_LITE_STORAGE_DIR", BASE_DIR / "storage"))
UPLOADS_DIR = STORAGE_DIR / "uploads"
CHROMA_DIR = STORAGE_DIR / "chroma"
SQLITE_PATH = STORAGE_DIR / "rag_lite.sqlite3"

DEVEXPERT_API_KEY = (DOTENV_VALUES.get("DEVEXPERT_API_KEY") or "").strip()
DEVEXPERT_BASE_URL = "https://inference.devexpert.io/v1"
DEFAULT_CHAT_MODEL = "mimo-v2.5"
PRO_CHAT_MODEL = "mimo-v2.5-pro"
EMBEDDING_MODEL = "text-embedding-3-small"
ALLOW_LOCAL_EMBEDDINGS_FALLBACK = (DOTENV_VALUES.get("ALLOW_LOCAL_EMBEDDINGS_FALLBACK") or "").strip() == "1"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
