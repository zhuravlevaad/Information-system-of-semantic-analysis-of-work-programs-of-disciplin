from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class PageText:
    page: int
    text: str
    words: list[str]


@dataclass
class TargetChunk:
    chunk_index: int
    page: int
    text: str
    word_start: int
    word_end: int


def normalize_text(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pages(pdf_path: Path) -> list[PageText]:
    doc = pymupdf.open(pdf_path)
    pages: list[PageText] = []
    try:
        for index, page in enumerate(doc, start=1):
            text = normalize_text(page.get_text("text", sort=True))
            words = re.findall(r"\S+", text)
            pages.append(PageText(page=index, text=text, words=words))
    finally:
        doc.close()
    return pages


def chunk_page(page: PageText, max_words: int, overlap: int) -> list[TargetChunk]:
    words = page.words
    if not words:
        return []
    max_words = max(10, max_words)
    overlap = max(0, min(overlap, max_words - 1))
    step = max_words - overlap
    chunks: list[TargetChunk] = []
    start = 0
    chunk_index = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        text = " ".join(words[start:end])
        chunks.append(
            TargetChunk(
                chunk_index=chunk_index,
                page=page.page,
                text=text,
                word_start=start,
                word_end=end,
            )
        )
        chunk_index += 1
        if end >= len(words):
            break
        start += step
    return chunks


def chunk_pdf(pdf_path: Path, max_words: int, overlap: int) -> list[TargetChunk]:
    chunks: list[TargetChunk] = []
    for page in extract_pages(pdf_path):
        chunks.extend(chunk_page(page, max_words, overlap))
    for i, chunk in enumerate(chunks):
        chunk.chunk_index = i
    return chunks


def total_word_count(pdf_path: Path) -> int:
    return sum(len(page.words) for page in extract_pages(pdf_path))


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if len(part.strip()) >= 25]


def annotate_pdf(source_pdf: Path, output_pdf: Path, chunks_to_highlight: list[dict]) -> int:
    doc = pymupdf.open(source_pdf)
    count = 0
    try:
        for item in chunks_to_highlight:
            page_number = int(item["page"])
            if page_number < 1 or page_number > len(doc):
                continue
            page = doc[page_number - 1]
            for sentence in _sentences(item["text"]):
                quads = page.search_for(sentence, quads=True)
                if not quads:
                    # Shorten long sentences if line breaks prevent a direct match.
                    for candidate in _fallback_phrases(sentence):
                        quads = page.search_for(candidate, quads=True)
                        if quads:
                            break
                if quads:
                    page.add_highlight_annot(quads)
                    count += len(quads)
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        doc.save(output_pdf, garbage=4, deflate=True)
    finally:
        doc.close()
    return count


def _fallback_phrases(sentence: str) -> list[str]:
    words = sentence.split()
    candidates: list[str] = []
    for size in (min(12, len(words)), min(8, len(words)), min(6, len(words))):
        if size >= 4:
            candidates.append(" ".join(words[:size]))
    return candidates
