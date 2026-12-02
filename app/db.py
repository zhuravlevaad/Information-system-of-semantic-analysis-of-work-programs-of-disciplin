from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .config import DATABASE_PATH


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS rpd (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                university_rpd_id TEXT UNIQUE,
                discipline_id TEXT NOT NULL,
                title TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'local',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rpd_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                page INTEGER NOT NULL DEFAULT 1,
                text TEXT NOT NULL,
                word_start INTEGER NOT NULL DEFAULT 0,
                word_end INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY(rpd_id) REFERENCES rpd(id) ON DELETE CASCADE,
                UNIQUE(rpd_id, chunk_index)
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_rpd ON chunks(rpd_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_page ON chunks(page);

            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                originality REAL NOT NULL,
                total_words INTEGER NOT NULL,
                matched_words INTEGER NOT NULL,
                mcp_used INTEGER NOT NULL DEFAULT 0,
                result_json TEXT NOT NULL,
                original_pdf_path TEXT NOT NULL,
                annotated_pdf_path TEXT,
                created_at TEXT NOT NULL
            );
            """
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def upsert_rpd(
    university_rpd_id: str | None,
    discipline_id: str,
    title: str,
    source: str = "local",
) -> int:
    with get_conn() as conn:
        if university_rpd_id:
            row = conn.execute(
                "SELECT id FROM rpd WHERE university_rpd_id = ?",
                (university_rpd_id,),
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE rpd SET discipline_id=?, title=?, source=? WHERE id=?",
                    (discipline_id, title, source, row["id"]),
                )
                return int(row["id"])
        cur = conn.execute(
            "INSERT INTO rpd(university_rpd_id, discipline_id, title, source, created_at) VALUES (?, ?, ?, ?, ?)",
            (university_rpd_id, discipline_id, title, source, _now()),
        )
        return int(cur.lastrowid)


def replace_chunks(rpd_id: int, chunks: list[dict[str, Any]]) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM chunks WHERE rpd_id=?", (rpd_id,))
        for chunk in chunks:
            conn.execute(
                """
                INSERT INTO chunks(rpd_id, chunk_index, page, text, word_start, word_end)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    rpd_id,
                    chunk["chunk_index"],
                    chunk.get("page", 1),
                    chunk["text"],
                    chunk.get("word_start", 0),
                    chunk.get("word_end", 0),
                ),
            )


def get_chunk_rows() -> list[sqlite3.Row]:
    with get_conn() as conn:
        return conn.execute(
            """
            SELECT c.id, c.rpd_id, c.chunk_index, c.page, c.text,
                   c.word_start, c.word_end,
                   r.university_rpd_id, r.discipline_id, r.title
            FROM chunks c
            JOIN rpd r ON r.id = c.rpd_id
            ORDER BY c.id
            """
        ).fetchall()


def get_rpd(rpd_id: int) -> sqlite3.Row | None:
    with get_conn() as conn:
        return conn.execute("SELECT * FROM rpd WHERE id=?", (rpd_id,)).fetchone()


def list_rpds(limit: int = 50) -> list[sqlite3.Row]:
    with get_conn() as conn:
        return conn.execute(
            "SELECT * FROM rpd ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()


def list_disciplines() -> list[sqlite3.Row]:
    with get_conn() as conn:
        return conn.execute(
            """
            SELECT discipline_id, COUNT(*) AS rpd_count
            FROM rpd
            GROUP BY discipline_id
            ORDER BY discipline_id
            """
        ).fetchall()


def counts() -> dict[str, int]:
    with get_conn() as conn:
        rpd_count = conn.execute("SELECT COUNT(*) AS n FROM rpd").fetchone()["n"]
        chunk_count = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
        analysis_count = conn.execute("SELECT COUNT(*) AS n FROM analyses").fetchone()["n"]
        return {
            "rpd_count": int(rpd_count),
            "chunk_count": int(chunk_count),
            "analysis_count": int(analysis_count),
        }


def save_analysis(
    filename: str,
    originality: float,
    total_words: int,
    matched_words: int,
    result: dict[str, Any],
    original_pdf_path: Path,
    annotated_pdf_path: Path | None,
    mcp_used: bool,
) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO analyses(
                filename, originality, total_words, matched_words, mcp_used,
                result_json, original_pdf_path, annotated_pdf_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                originality,
                total_words,
                matched_words,
                1 if mcp_used else 0,
                json.dumps(result, ensure_ascii=False),
                str(original_pdf_path),
                str(annotated_pdf_path) if annotated_pdf_path else None,
                _now(),
            ),
        )
        return int(cur.lastrowid)


def get_analysis(analysis_id: int) -> sqlite3.Row | None:
    with get_conn() as conn:
        return conn.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()


def recent_analyses(limit: int = 5) -> list[sqlite3.Row]:
    with get_conn() as conn:
        return conn.execute(
            "SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
