"""Вторая база приложения: внешняя SQLite с текстами РПД.

Файл открывается только для чтения и никогда не изменяется. Тексты в нём хранятся как HTML из Word,
поэтому здесь они очищаются от разметки, режутся на те же фрагменты, что и PDF-файлы, и отдаются
в RAGService, который строит по ним отдельный векторный индекс (REFERENCE_INDEX_DIR).
"""
from __future__ import annotations

import hashlib
import html
import logging
import re
import sqlite3
from contextlib import contextmanager
from typing import Any, Iterator

from ..config import REFERENCE_DB_PATH, REFERENCE_MIN_WORDS, REFERENCE_SAMPLE_PERCENT
from .ingest import text_to_chunks

logger = logging.getLogger(__name__)

ORIGIN = "reference"
# Таблицы для РПД, добавленных администратором из PDF (создаются при первой загрузке)
ADMIN_RPD_TABLE = "app_admin_rpd"
ADMIN_CHUNKS_TABLE = "app_admin_chunks"
ADMIN_RPD_ID_OFFSET = 1_000_000  # чтобы номера РПД администратора не пересеклись с номерами из университетской базы


def admin_chunk_item(admin_rpd_id: int, title: str, chunk: dict[str, Any]) -> dict[str, Any]:
    """Фрагмент РПД, добавленной администратором, в том же формате, что и фрагменты эталонной базы."""
    return {
        "id": 0,  # настоящий номер присваивается при добавлении в индекс
        "rpd_id": ADMIN_RPD_ID_OFFSET + int(admin_rpd_id),
        "chunk_index": int(chunk["chunk_index"]),
        "page": int(chunk.get("page", 1)),
        "text": chunk["text"],
        "word_start": int(chunk.get("word_start", 0)),
        "word_end": int(chunk.get("word_end", 0)),
        "university_rpd_id": f"admin-{admin_rpd_id}",
        "discipline_id": "—",
        "title": f"{title} (добавлено администратором)",
    }
# (таблица, колонки с текстом, таблица-родитель)
# родитель None — в таблице есть своя колонка master_id (номер РПД);
# родитель "form_4" — номер РПД берётся из form_4.master_id через колонку form_4_id.
# Числовые и служебные колонки (часы, год, номера, типы контроля) сюда намеренно не входят.
SOURCES: list[tuple[str, tuple[str, ...], str | None]] = [
    ("form_4", ("tema", "dec"), None),
    ("sub_form_4_b", ("dec", "lesson_form"), "form_4"),
    ("form_5", ("questions", "work_home_type"), "form_4"),
    ("sub_form_4_nms", ("forma_seminar",), "form_4"),
    ("sub_form_5_a", ("dec",), None),
    ("sub_form_5_b", ("note",), None),
    ("form_6", ("questions_practice", "questions_example", "course_work_subjects"), None),
    ("gia_form_3", ("exam_questions",), None),
    ("gia_form_6", ("exam_questions",), None),
    ("gia_form_9", ("praktiko",), None),
    ("sub_sub_form_3_nir", ("tema", "dec"), None),
    ("nic_plan", ("tema", "seminar_type"), None),
    ("nic_report", ("vkr_guidelines", "seminar_content", "seminar_formats", "attestation_report"), None),
    ("form_nir_1", ("method",), None),
    ("nir_content", ("form_nir", "content_nir", "report_nir"), None),
    ("practic_ntfm", ("practic_type", "practic_form", "practic_method"), None),
    ("practic_report_form", ("report_form",), None),
    ("practic_objective_task", ("objective", "task"), None),
    ("practic_content", ("content_type", "content_discription"), None),
    ("practic_content_stage", ("content_stage",), None),
    ("candidate_exam_form_6", ("otlichno", "khorosho", "udovletvoritelno", "neudovletvoritelno"), None),
    ("candidate_exam_form_7", ("questions_exam", "questions_research"), None),
]

_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b.*?</\1\s*>", re.S | re.I)
_BLOCK_RE = re.compile(r"</?(?:p|div|br|li|ul|ol|tr|td|th|table|section|h[1-6])\b[^>]*>", re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


def html_to_text(raw: str) -> str:
    """HTML из Word -> обычный текст: без тегов, комментариев и сущностей (&nbsp;, &laquo; ...)."""
    text = _COMMENT_RE.sub(" ", raw)
    text = _SCRIPT_STYLE_RE.sub(" ", text)
    text = _BLOCK_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text).replace("\xa0", " ").replace("\u200b", "")
    return _SPACE_RE.sub(" ", text).strip()


def reference_available() -> bool:
    return REFERENCE_DB_PATH.is_file()


@contextmanager
def _open_readonly() -> Iterator[sqlite3.Connection]:
    # mode=ro: SQLite физически не даст ничего записать в этот файл.
    conn = sqlite3.connect(f"{REFERENCE_DB_PATH.resolve().as_uri()}?mode=ro", uri=True)
    try:
        yield conn
    finally:
        conn.close()


def _existing_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}


def _in_sample(text_hash: str, percent: int) -> bool:
    return percent >= 100 or int(text_hash[:8], 16) % 100 < percent


def iter_reference_chunks(sample_percent: int | None = None) -> Iterator[dict[str, Any]]:
    """Отдаёт фрагменты эталонной базы в том же формате, что и таблица chunks внутренней базы.

    Одинаковые тексты (один и тот же раздел в РПД разных лет) берутся один раз.
    """
    if not reference_available():
        return
    percent = REFERENCE_SAMPLE_PERCENT if sample_percent is None else max(1, min(100, int(sample_percent)))

    seen_texts: set[str] = set()
    seen_chunks: set[str] = set()
    next_id = 1

    with _open_readonly() as conn:
        for table, columns, parent in SOURCES:
            table_columns = _existing_columns(conn, table)
            if not table_columns:
                logger.warning("В эталонной базе нет таблицы %s — пропущена", table)
                continue
            for column in columns:
                if column not in table_columns:
                    logger.warning("В таблице %s нет колонки %s — пропущена", table, column)
                    continue
                if parent is None:
                    sql = (
                        f'SELECT master_id, "{column}" FROM "{table}" '
                        f'WHERE "{column}" IS NOT NULL AND length("{column}") > 30 ORDER BY id'
                    )
                else:
                    sql = (
                        f'SELECT p.master_id, t."{column}" FROM "{table}" t '
                        f'JOIN "{parent}" p ON p.id = t.form_4_id '
                        f'WHERE t."{column}" IS NOT NULL AND length(t."{column}") > 30 ORDER BY t.id'
                    )
                for master_id, raw in conn.execute(sql):
                    text = html_to_text(str(raw))
                    if len(text.split()) < REFERENCE_MIN_WORDS:
                        continue
                    text_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()
                    if text_hash in seen_texts:
                        continue
                    seen_texts.add(text_hash)
                    if not _in_sample(text_hash, percent):
                        continue

                    for chunk in text_to_chunks(text):
                        chunk_hash = hashlib.sha1(chunk["text"].encode("utf-8")).hexdigest()
                        if chunk_hash in seen_chunks:
                            continue
                        seen_chunks.add(chunk_hash)
                        yield {
                            "id": next_id,
                            "rpd_id": int(master_id),
                            "chunk_index": chunk["chunk_index"],
                            "page": 1,  # у данных из БД нет страниц; место в источнике — в title
                            "text": chunk["text"],
                            "word_start": chunk["word_start"],
                            "word_end": chunk["word_end"],
                            "university_rpd_id": f"ref-{master_id}",
                            "discipline_id": "—",
                            "title": f"РПД №{master_id} · {table}.{column}",
                        }
                        next_id += 1
                # РПД, добавленные администратором из PDF: берутся всегда, независимо от REFERENCE_SAMPLE_PERCENT
        if _existing_columns(conn, ADMIN_CHUNKS_TABLE) and _existing_columns(conn, ADMIN_RPD_TABLE):
            admin_sql = (
                f"SELECT r.id, r.title, c.chunk_index, c.page, c.text, c.word_start, c.word_end "
                f"FROM {ADMIN_CHUNKS_TABLE} c JOIN {ADMIN_RPD_TABLE} r ON r.id = c.rpd_id ORDER BY c.id"
            )
            for admin_id, title, chunk_index, page, text, word_start, word_end in conn.execute(admin_sql):
                chunk_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()
                if chunk_hash in seen_chunks:
                    continue
                seen_chunks.add(chunk_hash)
                item = admin_chunk_item(
                    admin_id,
                    title,
                    {
                        "chunk_index": chunk_index,
                        "page": page,
                        "text": text,
                        "word_start": word_start,
                        "word_end": word_end,
                    },
                )
                item["id"] = next_id
                yield item
                next_id += 1

def get_reference_chunks(sample_percent: int | None = None) -> list[dict[str, Any]]:
    """Загрузчик фрагментов для RAGService (аналог db.get_chunk_rows для внутренней базы)."""
    return list(iter_reference_chunks(sample_percent))


def reference_info() -> dict[str, Any]:
    """Короткая справка для интерфейса: есть ли файл базы и сколько в нём таблиц."""
    if not reference_available():
        return {"available": False, "path": str(REFERENCE_DB_PATH), "tables": 0}
    with _open_readonly() as conn:
        tables = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
    return {"available": True, "path": str(REFERENCE_DB_PATH), "tables": int(tables)}
