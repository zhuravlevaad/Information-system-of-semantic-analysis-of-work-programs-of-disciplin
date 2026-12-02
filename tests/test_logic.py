from pathlib import Path

from app.services.pdf_service import PageText, chunk_page, normalize_text
from app.services.plagiarism import _merge_intervals


def test_normalize_text():
    assert normalize_text("A\nB\t C") == "A B C"


def test_chunk_page_has_overlap():
    page = PageText(page=1, text="", words=[str(i) for i in range(100)])
    chunks = chunk_page(page, max_words=30, overlap=10)
    assert chunks[0].word_start == 0
    assert chunks[0].word_end == 30
    assert chunks[1].word_start == 20


def test_merge_intervals():
    assert _merge_intervals([(0, 10), (7, 20), (30, 40)]) == [(0, 20), (30, 40)]
