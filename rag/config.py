"""Settings, read from environment variables or a .env file."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional
    load_dotenv = None

ROOT = Path(__file__).resolve().parent.parent
if load_dotenv:
    load_dotenv(ROOT / ".env")

DOCS_DIR = ROOT / "documents"
INDEX_DIR = ROOT / "index"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
LLM_MODEL = (os.getenv("LLM_MODEL") or "").strip()
ANTHROPIC_API_KEY = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
OLLAMA_URL = (os.getenv("OLLAMA_URL") or "http://localhost:11434").rstrip("/")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE") or 800)
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP") or 150)
TOP_K = int(os.getenv("TOP_K") or 4)
MIN_SCORE = float(os.getenv("MIN_SCORE") or 0.25)

SUPPORTED = {".pdf", ".txt", ".md", ".docx"}
