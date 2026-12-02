from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


APP_NAME = os.getenv("APP_NAME", "RPD RAG Checker")
HOST = os.getenv("HOST", "127.0.0.1")
WEB_PORT = _int("WEB_PORT", 8000)
MCP_HOST = os.getenv("MCP_HOST", "127.0.0.1")
MCP_PORT = _int("MCP_PORT", 3001)
MCP_URL = os.getenv("MCP_URL", f"http://{MCP_HOST}:{MCP_PORT}/mcp")

DATABASE_PATH = BASE_DIR / os.getenv("DATABASE_PATH", "data/app.db")
UPLOAD_DIR = BASE_DIR / os.getenv("UPLOAD_DIR", "data/uploads")
REPORT_DIR = BASE_DIR / os.getenv("REPORT_DIR", "data/reports")
RAG_INDEX_DIR = BASE_DIR / os.getenv("RAG_INDEX_DIR", "data/rag_index")

# Вторая база: внешняя SQLite с текстами РПД (только чтение) и её собственный векторный индекс
REFERENCE_DB_PATH = BASE_DIR / os.getenv("REFERENCE_DB_PATH", "data/rpd_reference.sqlite")
REFERENCE_INDEX_DIR = BASE_DIR / os.getenv("REFERENCE_INDEX_DIR", "data/rag_index_reference")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

# Эмбеддинги (через Ollama)
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text-v2-moe").strip()
EMBED_PREFIX = os.getenv("EMBED_PREFIX", "search_document:").strip()
EMBED_BATCH_SIZE = max(1, _int("EMBED_BATCH_SIZE", 8))
EMBED_TIMEOUT_SECONDS = _int("EMBED_TIMEOUT_SECONDS", 120)

# Разбиение на фрагменты и поиск
CHUNK_SIZE_WORDS = _int("CHUNK_SIZE_WORDS", 100)
CHUNK_OVERLAP_WORDS = _int("CHUNK_OVERLAP_WORDS", 25)
TOP_K = _int("TOP_K", 5)
SEMANTIC_THRESHOLD = _float("SEMANTIC_THRESHOLD", 0.85)

# Какую долю текстов эталонной SQLite-базы индексировать, % (100 = все). Выбор постоянный: один и тот же текст
# всегда либо входит, либо не входит, поэтому позже долю можно увеличить и индекс лишь достроится.
REFERENCE_SAMPLE_PERCENT = max(1, min(100, _int("REFERENCE_SAMPLE_PERCENT", 100)))
# Тексты короче этого числа слов в эталонной базе пропускаются (подписи, номера, «лекция», «опрос» и т.п.)
REFERENCE_MIN_WORDS = max(1, _int("REFERENCE_MIN_WORDS", 8))

# LLM
LLM_ENABLED = _bool("LLM_ENABLED", True)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip()
LLM_TIMEOUT_SECONDS = _int("LLM_TIMEOUT_SECONDS", 180)
LLM_NUM_CTX = _int("LLM_NUM_CTX", 4096)
LLM_MAX_EXPLANATIONS = _int("LLM_MAX_EXPLANATIONS", 5)
LLM_WARMUP = _bool("LLM_WARMUP", True)

UNIVERSITY_API_URL = os.getenv("UNIVERSITY_API_URL", "").strip()
UNIVERSITY_API_TOKEN = os.getenv("UNIVERSITY_API_TOKEN", "").strip()
EXCLUDED_SECTION_PATTERNS = [
    item.strip().lower()
    for item in os.getenv("EXCLUDED_SECTION_PATTERNS", "").split(";")
    if item.strip()
]

for folder in (UPLOAD_DIR, REPORT_DIR, RAG_INDEX_DIR, REFERENCE_INDEX_DIR, DATABASE_PATH.parent):
    folder.mkdir(parents=True, exist_ok=True)