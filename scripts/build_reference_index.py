from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import CHUNK_SIZE_WORDS, REFERENCE_DB_PATH, REFERENCE_INDEX_DIR, REFERENCE_SAMPLE_PERCENT  # noqa: E402
from app.services.embeddings import check_embeddings  # noqa: E402
from app.services.rag_service import RAGService  # noqa: E402
from app.services.reference_db import ORIGIN, get_reference_chunks, reference_available  # noqa: E402


def _fmt(seconds: float) -> str:
    if seconds < 5400:
        return f"{seconds / 60:.0f} мин"
    return f"{seconds / 3600:.1f} ч"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Строит (или достраивает) векторный индекс эталонной SQLite-базы РПД. Саму базу не изменяет."
    )
    parser.add_argument("--percent", type=int, help=f"доля текстов, % (по умолчанию из .env: {REFERENCE_SAMPLE_PERCENT})")
    parser.add_argument("--check", action="store_true", help="только посчитать, сколько получится фрагментов (Ollama не нужна)")
    parser.add_argument("--full", action="store_true", help="пересчитать все векторы заново")
    args = parser.parse_args()

    if not reference_available():
        print(f"Эталонная база не найдена: {REFERENCE_DB_PATH}")
        print("Распакуйте rpd_selected_sqlite.gz в этот путь (или поменяйте REFERENCE_DB_PATH в .env).")
        return 1

    percent = args.percent if args.percent else REFERENCE_SAMPLE_PERCENT
    print(f"База: {REFERENCE_DB_PATH}\nДоля текстов: {percent}%\nЧитаю и очищаю тексты (1–3 минуты)…")
    started = time.monotonic()
    chunks = get_reference_chunks(percent)
    words = sum(len(c["text"].split()) for c in chunks)
    docs = len({c["rpd_id"] for c in chunks})
    print(f"Готово за {time.monotonic() - started:.0f} с: фрагментов {len(chunks)} (≈{CHUNK_SIZE_WORDS} слов), "
          f"слов {words}, записей РПД (master_id) {docs}.")

    if args.check:
        print("Оценка времени индексации: при 5 фрагм./с — " + _fmt(len(chunks) / 5) + ", при 15 фрагм./с — " + _fmt(len(chunks) / 15) + ".")
        print("Если долго — запустите с --percent 10 (или 30), потом позже повторите без ключа: уже посчитанное сохраняется.")
        return 0

    check = asyncio.run(check_embeddings())
    if not check.get("ok"):
        print("\nOllama не готова:", check.get("error"))
        print("Запустите Ollama (ollama serve), скачайте модель и повторите.")
        return 1

    service = RAGService(
        name=ORIGIN,
        index_dir=REFERENCE_INDEX_DIR,
        chunk_loader=lambda: chunks,
        rebuild_hint="python scripts/build_reference_index.py",
    )

    print("\nСтрою индекс. Окно закрывать нельзя; если прервётесь — просто запустите команду ещё раз,")
    print("посчитанное сохраняется каждые 5 минут и повторно не считается.")
    started = time.monotonic()
    last_print = [0.0]

    def progress(done: int, total: int) -> None:
        now = time.monotonic()
        if done < total and now - last_print[0] < 15:
            return
        last_print[0] = now
        speed = done / max(now - started, 1e-6)
        left = (total - done) / speed if speed > 0 else 0
        print(f"  посчитано {done} из {total}  ({speed:.1f} фрагм./с, осталось ~{_fmt(left)})", flush=True)

    result = service.rebuild(full=args.full, progress=progress)
    print(f"\nИндекс эталонной базы готов: {result['chunks']} фрагментов (новых посчитано: {result['embedded_now']}).")
    print("Запускайте приложение: python run_all.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
