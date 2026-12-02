import sqlite3

import numpy as np

from app.services import reference_db
from app.services.rag_service import CombinedRAG, RAGService


def _make_reference(path):
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE form_4 (id INTEGER PRIMARY KEY, tema TEXT, dec TEXT, master_id INTEGER NOT NULL);
        CREATE TABLE form_5 (id INTEGER PRIMARY KEY, questions TEXT, work_home_type TEXT, form_4_id INTEGER NOT NULL);
        """
    )
    html = (
        '<p class="MsoNormal" style="x"><span>Понятие&nbsp;субъективных обязанностей. Виды имущественных '
        "обязанностей участников. Виды неимущественных обязанностей. Состав правонарушения.</span></p><!-- [if x] -->"
    )
    conn.execute("INSERT INTO form_4(id, tema, dec, master_id) VALUES (1, 'коротко', ?, 10)", (html,))
    conn.execute("INSERT INTO form_4(id, tema, dec, master_id) VALUES (2, 'коротко', ?, 11)", (html,))  # дубль
    conn.execute("INSERT INTO form_5(id, questions, work_home_type, form_4_id) VALUES (1, ?, NULL, 1)", (html + " ещё вопрос по теме занятия",))
    conn.commit()
    conn.close()


def test_html_to_text():
    raw = '<p style="a">Один&nbsp;два <b>три</b></p><!-- x --><style>p{}</style><p>&laquo;четыре&raquo;</p>'
    assert reference_db.html_to_text(raw) == "Один два три «четыре»"


def test_reference_chunks_are_cleaned_deduplicated_and_readonly(tmp_path, monkeypatch):
    db_path = tmp_path / "ref.sqlite"
    _make_reference(db_path)
    monkeypatch.setattr(reference_db, "REFERENCE_DB_PATH", db_path)

    chunks = reference_db.get_reference_chunks()
    texts = [c["text"] for c in chunks]

    assert chunks, "из эталонной базы должны получиться фрагменты"
    assert all("<" not in t and "&nbsp;" not in t for t in texts)
    assert len(texts) == len(set(texts))          # одинаковый текст из разных записей берётся один раз
    assert {c["rpd_id"] for c in chunks} == {10}  # из form_5 номер РПД берётся через form_4
    assert reference_db.get_reference_chunks(sample_percent=100) == chunks  # результат воспроизводим

    with reference_db._open_readonly() as conn:
        try:
            conn.execute("DELETE FROM form_4")
            raise AssertionError("запись в эталонную базу должна быть запрещена")
        except sqlite3.OperationalError:
            pass


def test_combined_search_merges_both_bases(tmp_path, monkeypatch):
    # Подменяем кодирование простыми векторами: так тест не требует Ollama.
    vectors = {"alpha": [1.0, 0.0], "beta": [0.0, 1.0], "query": [0.8, 0.6]}

    def fake_encode(texts):
        return np.asarray([vectors[t] for t in texts], dtype="float32")

    monkeypatch.setattr("app.services.rag_service.encode_texts", fake_encode)

    def make(name, text, rpd_id):
        service = RAGService(name=name, index_dir=tmp_path / name, chunk_loader=lambda: [{"id": 1, "rpd_id": rpd_id, "text": text}])
        service.rebuild()
        return service

    combined = CombinedRAG(make("uploaded", "alpha", 1), make("reference", "beta", 2))
    found = combined.search("query", top_k=5)

    assert [(item["origin"], item["text"]) for item in found] == [("uploaded", "alpha"), ("reference", "beta")]
    assert found[0]["similarity"] > found[1]["similarity"]
