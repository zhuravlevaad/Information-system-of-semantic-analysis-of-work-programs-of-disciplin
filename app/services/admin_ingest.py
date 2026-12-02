"""Пополнение эталонной базы администратором.

PDF-файл режется на фрагменты, записывается в эталонную SQLite (новые таблицы app_admin_rpd и app_admin_chunks;
остальные таблицы не затрагиваются), а векторы новых фрагментов дописываются в индекс эталонной базы.
В app.db эти файлы не попадают и на антиплагиат не проверяются.
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS, REFERENCE_DB_PATH
from .pdf_service import chunk_pdf
from .reference_db import ADMIN_CHUNKS_TABLE, ADMIN_RPD_TABLE, admin_chunk_item, reference_available
from .section_filter import NotRpdError, ensure_is_rpd


class AdminUploadError(RuntimeError):
    """Понятная пользователю причина, по которой файл не добавлен в базу."""


_lock = threading.Lock()  # одновременно обрабатывается только одна загрузка

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS {ADMIN_RPD_TABLE} (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    title TEXT NOT NULL,
    file_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS {ADMIN_CHUNKS_TABLE} (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rpd_id INTEGER NOT NULL REFERENCES {ADMIN_RPD_TABLE}(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page INTEGER NOT NULL DEFAULT 1,
    text TEXT NOT NULL,
    word_start INTEGER NOT NULL DEFAULT 0,
    word_end INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_{ADMIN_CHUNKS_TABLE}_rpd ON {ADMIN_CHUNKS_TABLE}(rpd_id);
"""


def add_pdf_to_reference(pdf_path: Path, filename: str, rag: Any) -> dict[str, Any]:
    """Добавляет PDF в эталонную базу и в её индекс. Либо всё получилось, либо в базе ничего не меняется.

    rag: объект поиска из create_rag() (у него есть .reference и .add_chunks).
    Ошибки: AdminUploadError (понятное сообщение), EmbeddingError (Ollama), RuntimeError (индекс не готов).
    """
    if not reference_available():
        raise AdminUploadError("Файл эталонной базы не найден. Проверьте REFERENCE_DB_PATH в .env.")
    rag.reload()
    if rag.reference.mode != "numpy":
        raise AdminUploadError(
            "Индекс эталонной базы не готов. Сначала выполните: python scripts/build_reference_index.py"
        )

    file_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    chunks = chunk_pdf(pdf_path, CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS)
    if not chunks:
        raise AdminUploadError("В PDF не найден текстовый слой. Для сканированного PDF нужен OCR.")
    try:
        ensure_is_rpd(chunks)  # в эталонную базу попадают только настоящие РПД
    except NotRpdError as exc:
        raise AdminUploadError(str(exc)) from exc
    title = Path(filename).stem

    with _lock:
        conn = sqlite3.connect(REFERENCE_DB_PATH, timeout=30)
        try:
            conn.executescript(_SCHEMA)
            if conn.execute(f"SELECT 1 FROM {ADMIN_RPD_TABLE} WHERE file_hash = ?", (file_hash,)).fetchone():
                raise AdminUploadError("Этот файл уже был добавлен в базу ранее.")

            cursor = conn.execute(
                f"INSERT INTO {ADMIN_RPD_TABLE}(filename, title, file_hash, created_at) VALUES (?, ?, ?, ?)",
                (filename, title, file_hash, datetime.now(timezone.utc).isoformat()),
            )
            admin_id = int(cursor.lastrowid)
            rows = [
                {
                    "chunk_index": c.chunk_index,
                    "page": c.page,
                    "text": c.text,
                    "word_start": c.word_start,
                    "word_end": c.word_end,
                }
                for c in chunks
            ]
            conn.executemany(
                f"INSERT INTO {ADMIN_CHUNKS_TABLE}(rpd_id, chunk_index, page, text, word_start, word_end) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(admin_id, r["chunk_index"], r["page"], r["text"], r["word_start"], r["word_end"]) for r in rows],
            )

            # Индексация (самый долгий и самый «капризный» шаг: нужна Ollama). Если она упадёт,
            # транзакция откатится и в базе не останется половины файла.
            added = rag.add_chunks([admin_chunk_item(admin_id, title, r) for r in rows])
            if not added:
                raise AdminUploadError("Все фрагменты этого файла уже есть в базе, новых нет.")
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    return {
        "message": f"Файл «{filename}» добавлен в базу: новых фрагментов {len(added)} из {len(rows)}.",
        "chunks_total": len(rows),
        "chunks_added": len(added),
        "index_chunks": rag.reference.status()["chunks"],
    }
