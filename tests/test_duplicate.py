import asyncio

import pymupdf

from app.config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS
from app.services.pdf_service import chunk_pdf
from app.services.plagiarism import analyze_pdf


class FakeRAG:
    """Находит только дословные совпадения фрагментов (similarity = 1.0)."""

    def __init__(self, base_texts):
        self.base = set(base_texts)

    def search(self, query, top_k):
        similarity = 1.0 if query in self.base else 0.0
        return [
            {
                "similarity": similarity,
                "text": query,
                "rpd_id": 1,
                "university_rpd_id": "upload:test",
                "discipline_id": "upload",
                "title": "test",
                "page": 1,
            }
        ]


def _make_pdf(path):
    text = " ".join(f"word{i}" for i in range(400))
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(40, 40, 550, 800), text, fontsize=9, fontname="helv")
    doc.save(path)
    doc.close()


def test_identical_document_has_zero_originality(tmp_path):
    pdf = tmp_path / "a.pdf"
    _make_pdf(pdf)

    # Первая загрузка: база не содержит этот документ
    first = asyncio.run(analyze_pdf(pdf, FakeRAG([])))
    assert first["originality"] == 100.0

    # Повторная загрузка: документ уже в базе (тем же чанкером, что и в приложении)
    base = [c.text for c in chunk_pdf(pdf, CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS)]
    second = asyncio.run(analyze_pdf(pdf, FakeRAG(base)))
    assert second["originality"] == 0.0
    assert second["matched_words"] == second["total_words"]
    assert second["total_words"] == 400  # перекрытие не считается дважды