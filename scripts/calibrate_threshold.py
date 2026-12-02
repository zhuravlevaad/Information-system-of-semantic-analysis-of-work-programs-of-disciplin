from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import SEMANTIC_THRESHOLD  # noqa: E402
from app.services.rag_service import RAGService  # noqa: E402

rag = RAGService()
rag.reload(force=True)
if rag.vectors is None or len(rag.metadata) < 2:
    raise SystemExit("Индекс пуст или устарел. Сначала: python scripts/ingest_uploads.py")

vectors, meta = rag.vectors, rag.metadata
rpd_ids = np.array([m["rpd_id"] for m in meta])
if len(set(rpd_ids.tolist())) < 2:
    raise SystemExit("Нужно минимум два разных РПД в базе.")

sims = vectors @ vectors.T
sims = np.where(rpd_ids[:, None] != rpd_ids[None, :], sims, -1.0)  # только пары из РАЗНЫХ документов
best = sims.max(axis=1)

print(f"Фрагментов: {len(meta)}. Текущий порог: {SEMANTIC_THRESHOLD}")
print("Лучшее сходство фрагмента с ДРУГИМ документом (так выглядят «чужие» тексты):")
for p in (50, 75, 90, 95, 99, 100):
    print(f"  p{p:>3}: {np.percentile(best, p):.3f}")

print("\nТоп-10 самых похожих пар из разных документов:")
for i in np.argsort(-best)[:10]:
    j = int(sims[i].argmax())
    print(f"  {best[i]:.3f}  «{meta[i]['title']}» стр.{meta[i]['page']}  ↔  «{meta[j]['title']}» стр.{meta[j]['page']}")
    print(f"         {meta[i]['text'][:90]}…")

print("\nПорог стоит ставить выше p95–p99 для разных документов, но заметно ниже 1.0")
print("(копия того же текста даёт ~1.0, лёгкий перефраз обычно заметно выше «чужих» значений).")