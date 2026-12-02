"""Проверка файла без запуска сайта.

Запуск из папки проекта:   python scripts/check_rpd.py путь/к/файлу.pdf

Показывает: подключена ли проверка «это РПД» в коде, сколько обязательных заголовков найдено в файле,
какие не найдены и сколько фрагментов останется после отсева шаблонных разделов.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS  # noqa: E402
from app.services import admin_ingest, plagiarism, section_filter as sf  # noqa: E402
from app.services.pdf_service import chunk_pdf  # noqa: E402


def main() -> int:
    if len(sys.argv) != 2:
        print("Использование: python scripts/check_rpd.py путь/к/файлу.pdf")
        return 2
    pdf_path = Path(sys.argv[1])
    if not pdf_path.exists():
        print(f"Файл не найден: {pdf_path}")
        return 2

    print("=== 1. Подключена ли проверка в коде ===")
    for label, func in (("проверка пользователя (plagiarism.py)", plagiarism.analyze_pdf),
                        ("загрузка администратора (admin_ingest.py)", admin_ingest.add_pdf_to_reference)):
        ok = "ensure_is_rpd" in inspect.getsource(func)
        print(f"  {'OK    ' if ok else 'ОШИБКА'} {label}: {'подключена' if ok else 'ensure_is_rpd(chunks) в функции НЕ вызывается'}")

    chunks = chunk_pdf(pdf_path, CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS)
    print(f"\n=== 2. Файл: {pdf_path.name}, фрагментов: {len(chunks)} ===")
    if not chunks:
        print("  В PDF нет текстового слоя (сканированный документ).")
        return 1

    share, missing = sf.rpd_structure_share(chunks)
    found = len(sf.RPD_REQUIRED_HEADINGS) - len(missing)
    verdict = "РПД" if share >= sf.RPD_MIN_SHARE else "НЕ РПД (файл будет отклонён)"
    print(f"  Найдено заголовков: {found} из {len(sf.RPD_REQUIRED_HEADINGS)} ({share:.0%}), порог {sf.RPD_MIN_SHARE:.0%}")
    print(f"  Вывод: {verdict}")
    for title in missing:
        print(f"    не найден: {sf._readable(title)}")

    if share >= sf.RPD_MIN_SHARE:
        kept = sf.select_checked_chunks(chunks)
        print(f"\n=== 3. После отсева шаблонных разделов проверяется {len(kept)} из {len(chunks)} фрагментов ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
