from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.db import init_db  # noqa: E402
from app.services.rag_service import RAGService  # noqa: E402

init_db()
result = RAGService().rebuild(full=True)
print(f"RAG index построен: {result['chunks']} chunks, режим={result['mode']}, посчитано эмбеддингов: {result['embedded_now']}")