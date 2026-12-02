from __future__ import annotations

import hashlib
from pathlib import Path

from ..config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS
from ..db import replace_chunks, upsert_rpd
from .pdf_service import chunk_pdf


def text_to_chunks(text: str) -> list[dict]:
    """Единый чанкер для текста без страниц (/api/sync и seed_demo). Размеры берутся из .env."""
    words = text.split()
    size = max(10, CHUNK_SIZE_WORDS)
    step = max(1, size - min(CHUNK_OVERLAP_WORDS, size - 1))
    chunks: list[dict] = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(
            {
                "chunk_index": len(chunks),
                "page": 1,
                "text": " ".join(words[start:end]),
                "word_start": start,
                "word_end": end,
            }
        )
        if end >= len(words):
            break
        start += step
    return chunks


def ingest_pdf(pdf_path: Path, title: str) -> int:
    """Добавляет PDF в базу РПД. Один и тот же файл (по SHA-256) не дублируется."""
    file_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    rpd_id = upsert_rpd(f"upload:{file_hash[:16]}", "upload", title, source="upload")
    chunks = chunk_pdf(pdf_path, CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS)
    replace_chunks(
        rpd_id,
        [
            {
                "chunk_index": c.chunk_index,
                "page": c.page,
                "text": c.text,
                "word_start": c.word_start,
                "word_end": c.word_end,
            }
            for c in chunks
        ],
    )
    return rpd_id