from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import Any, TYPE_CHECKING

from ..config import (
    CHUNK_OVERLAP_WORDS,
    CHUNK_SIZE_WORDS,
    EXCLUDED_SECTION_PATTERNS,
    LLM_MAX_EXPLANATIONS,
    SEMANTIC_THRESHOLD,
    TOP_K,
)
from .pdf_service import TargetChunk, chunk_pdf
from .section_filter import ensure_is_rpd, select_checked_chunks

if TYPE_CHECKING:
    from .rag_service import RAGService

logger = logging.getLogger(__name__)


def _is_excluded(text: str) -> bool:
    lowered = text.lower()
    return any(pattern in lowered for pattern in EXCLUDED_SECTION_PATTERNS)


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged: list[tuple[int, int]] = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _covered_words(items: list[tuple[int, int, int]]) -> int:
    """Число уникальных слов в объединении интервалов (страница, начало, конец)."""
    by_page: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for page, start, end in items:
        by_page[int(page)].append((int(start), int(end)))
    return sum(
        end - start
        for ranges in by_page.values()
        for start, end in _merge_intervals(ranges)
    )


async def _search_all(
    chunks: list[TargetChunk], rag: "RAGService", mcp_searcher: Any | None
) -> tuple[list[list[dict[str, Any]]], bool]:
    queries = [chunk.text for chunk in chunks]
    if mcp_searcher is not None:
        try:
            return await mcp_searcher.search_many(queries, TOP_K), True
        except Exception:
            logger.exception("MCP-сервер недоступен, используется локальный индекс")
    results = [await asyncio.to_thread(rag.search, query, TOP_K) for query in queries]
    return results, False


def _default_explanation(similarity: float) -> str:
    return (
        f"Семантическая близость {similarity:.2f} выше порога {SEMANTIC_THRESHOLD:.2f}. "
        "Фрагмент рекомендуется проверить вручную."
    )


async def analyze_pdf(pdf_path, rag, llm_service=None, mcp_searcher=None) -> dict[str, Any]:
    chunks: list[TargetChunk] = chunk_pdf(
        pdf_path,
        max_words=CHUNK_SIZE_WORDS,
        overlap=CHUNK_OVERLAP_WORDS,
    )
    if not chunks:
        raise ValueError("В PDF не найден текстовый слой. Для сканированного PDF нужен OCR.")

    # Этап 1: это вообще РПД? Если нет, выбрасывается NotRpdError, файл не проверяется
    ensure_is_rpd(chunks)

    # Этап 2: отсеиваем шаблонные разделы (титульный лист, оглавление, часы, литература...), затем слова из .env
    checked = [c for c in select_checked_chunks(chunks) if not _is_excluded(c.text)]
    logger.info("Проверяется %d из %d фрагментов (остальные относятся к шаблонным разделам)", len(checked), len(chunks))
    # Знаменатель: уникальные слова проверяемых фрагментов. Перекрытие не считается дважды,
    # исключённые разделы не завышают оригинальность.
    total_words = _covered_words([(c.page, c.word_start, c.word_end) for c in checked])
    if total_words == 0:
        raise ValueError("Весь текст документа относится к исключённым разделам.")

    retrieved_all, mcp_used = await _search_all(checked, rag, mcp_searcher)

    candidates: list[tuple[TargetChunk, list[dict[str, Any]]]] = []
    for chunk, retrieved in zip(checked, retrieved_all):
        strong = [item for item in retrieved if item["similarity"] >= SEMANTIC_THRESHOLD]
        strong.sort(key=lambda item: item["similarity"], reverse=True)
        if strong:
            candidates.append((chunk, strong))

    # LLM объясняет только самые сильные совпадения: на слабом ноутбуке каждый вызов дорог.
    explain_ids: set[int] = set()
    if llm_service is not None and LLM_MAX_EXPLANATIONS > 0:
        ranked = sorted(
            range(len(candidates)),
            key=lambda i: candidates[i][1][0]["similarity"],
            reverse=True,
        )
        explain_ids = set(ranked[:LLM_MAX_EXPLANATIONS])

    matches: list[dict[str, Any]] = []
    for i, (chunk, strong) in enumerate(candidates):
        best = strong[0]
        explanation = _default_explanation(best["similarity"])
        if i in explain_ids:
            try:
                explanation = await llm_service.explain_match(
                    chunk.text,
                    [item["text"] for item in strong[:2]],
                    best["similarity"],
                )
            except Exception:
                logger.exception("Ошибка LLM при объяснении совпадения")

        matches.append(
            {
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
                "word_start": chunk.word_start,
                "word_end": chunk.word_end,
                "text": chunk.text,
                "similarity": best["similarity"],
                "source_rpd_id": best.get("university_rpd_id"),
                "source_db_id": best.get("rpd_id"),
                "discipline_id": best.get("discipline_id"),
                "source_title": best.get("title", "Неизвестная РПД"),
                "source_page": best.get("page"),
                "source_origin": best.get("origin", "uploaded"),
                "source_text": best.get("text", ""),
                "explanation": explanation,
            }
        )

    matched_words = _covered_words(
        [(m["page"], m["word_start"], m["word_end"]) for m in matches]
    )
    matched_words = min(matched_words, total_words)
    originality = round(max(0.0, 100.0 * (1 - matched_words / total_words)), 1)

    return {
        "originality": originality,
        "total_words": total_words,
        "matched_words": matched_words,
        "match_count": len(matches),
        "matches": matches,
        "threshold": SEMANTIC_THRESHOLD,
        "mcp_used": mcp_used,
    }