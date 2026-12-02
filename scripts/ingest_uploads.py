from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import UPLOAD_DIR  # noqa: E402
from app.db import init_db  # noqa: E402
from app.services.ingest import ingest_pdf  # noqa: E402
from app.services.rag_service import RAGService  # noqa: E402

init_db()
for pdf in sorted(UPLOAD_DIR.glob("*.pdf")):
    title = pdf.stem.split("_", 1)[-1]  # убираем uuid-префикс
    ingest_pdf(pdf, title)
    print("добавлен:", title)

result = RAGService().rebuild()
print(f"Индекс: {result['chunks']} фрагментов, новых эмбеддингов: {result['embedded_now']}")