from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import EMBED_MODEL, EMBED_PREFIX, RAG_INDEX_DIR, REFERENCE_INDEX_DIR, TOP_K
from ..db import get_chunk_rows
from .embeddings import encode_texts
from .reference_db import ORIGIN as REFERENCE_ORIGIN, get_reference_chunks

logger = logging.getLogger(__name__)

UPLOADED_ORIGIN = "uploaded"

ENCODE_SLICE = 64          # сколько фрагментов отправлять в Ollama за один шаг
CHECKPOINT_SECONDS = 300   # как часто сохранять промежуточный результат


def _text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class RAGService:
    """Индекс фрагментов РПД: metadata.json + vectors.npy (numpy, косинусная близость).

    Один экземпляр = одна база. По умолчанию это внутренняя база с загруженными РПД (таблица chunks в app.db).
    Для эталонной SQLite-базы создаётся второй экземпляр со своей папкой индекса и своим загрузчиком фрагментов.

    Состояние хранится одним кортежем (metadata, vectors, mode), чтобы поток поиска
    никогда не увидел «половину» обновлённого индекса.
    mode: "numpy" — индекс готов, "empty" — база пуста, "stale" — индекс построен
    другой моделью эмбеддингов и требует переиндексации.
    """

    def __init__(
        self,
        name: str = UPLOADED_ORIGIN,
        index_dir: Path = RAG_INDEX_DIR,
        chunk_loader: Callable[[], list[Any]] = get_chunk_rows,
        rebuild_hint: str = "python scripts/build_index.py",
    ) -> None:
        self.name = name
        self.index_dir = index_dir
        self._chunk_loader = chunk_loader
        self._rebuild_hint = rebuild_hint
        self._meta_path = index_dir / "metadata.json"
        self._vectors_path = index_dir / "vectors.npy"
        self._info_path = index_dir / "index_info.json"
        self._legacy_faiss_path = index_dir / "index.faiss"

        self._state: tuple[list[dict[str, Any]], np.ndarray | None, str] = ([], None, "empty")
        self._stamp: tuple | None = None
        self._lock = threading.Lock()
        self.reload(force=True)

    # ---- состояние ---------------------------------------------------------

    @property
    def metadata(self) -> list[dict[str, Any]]:
        return self._state[0]

    @property
    def vectors(self) -> np.ndarray | None:
        return self._state[1]

    @property
    def mode(self) -> str:
        return self._state[2]

    def status(self) -> dict[str, Any]:
        return {"chunks": len(self.metadata), "mode": self.mode}

    # ---- чтение индекса с диска -------------------------------------------

    def _file_stamp(self) -> tuple:
        stamp = []
        for path in (self._meta_path, self._vectors_path, self._info_path):
            try:
                stamp.append(path.stat().st_mtime_ns)
            except OSError:
                stamp.append(None)
        return tuple(stamp)

    def _read_files(self) -> tuple[list[dict[str, Any]], np.ndarray | None, str] | None:
        """None — файлы прямо сейчас перезаписываются другим процессом, оставляем прошлое состояние."""
        if not self._meta_path.exists():
            return [], None, "empty"
        try:
            info = json.loads(self._info_path.read_text(encoding="utf-8")) if self._info_path.exists() else {}
            if info.get("model") != EMBED_MODEL or info.get("prefix") != EMBED_PREFIX:
                return [], None, "stale"
            metadata = json.loads(self._meta_path.read_text(encoding="utf-8"))
            vectors = np.load(self._vectors_path)
        except (OSError, ValueError, EOFError):
            return None
        if vectors.ndim != 2 or len(metadata) != len(vectors):
            return None
        return metadata, vectors.astype("float32", copy=False), "numpy"

    def reload(self, force: bool = False) -> None:
        """Перечитывает индекс, только если файлы изменились (MCP-сервер вызывает это на каждый запрос)."""
        stamp = self._file_stamp()
        if not force and stamp == self._stamp:
            return
        loaded = self._read_files()
        if loaded is None:
            return
        self._state = loaded
        self._stamp = stamp
        if loaded[2] == "stale":
            logger.warning(
                "RAG-индекс «%s» построен другой моделью эмбеддингов. Нужна переиндексация: %s",
                self.name,
                self._rebuild_hint,
            )

    # ---- построение индекса ------------------------------------------------

    def _write(self, metadata: list[dict[str, Any]], vectors: np.ndarray) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        tmp_vectors = self.index_dir / "vectors.tmp.npy"
        tmp_meta = self.index_dir / "metadata.json.tmp"
        tmp_info = self.index_dir / "index_info.json.tmp"
        np.save(tmp_vectors, vectors)
        tmp_meta.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
        tmp_info.write_text(
            json.dumps(
                {"model": EMBED_MODEL, "prefix": EMBED_PREFIX, "dim": int(vectors.shape[1])},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        os.replace(tmp_vectors, self._vectors_path)
        os.replace(tmp_meta, self._meta_path)
        os.replace(tmp_info, self._info_path)
        self._legacy_faiss_path.unlink(missing_ok=True)

    def _clear_files(self) -> None:
        for path in (self._meta_path, self._vectors_path, self._info_path, self._legacy_faiss_path):
            path.unlink(missing_ok=True)

    def _save_partial(self, metadata: list[dict[str, Any]], cache: dict[str, np.ndarray]) -> None:
        """Промежуточное сохранение: в индекс попадают только фрагменты, у которых уже есть вектор."""
        ready = [item for item in metadata if item["text_hash"] in cache]
        if not ready:
            return
        vectors = np.vstack([cache[item["text_hash"]] for item in ready]).astype("float32")
        self._write(ready, vectors)
        self._state = (ready, vectors, "numpy")
        self._stamp = self._file_stamp()

    def rebuild(
        self,
        full: bool = False,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Синхронизирует индекс с источником фрагментов (таблица chunks или эталонная SQLite).

        По умолчанию считаются векторы только для текстов, которых ещё нет в индексе.
        full=True — пересчитать всё заново.
        progress(done, total) — необязательная функция для показа прогресса.
        """
        with self._lock:
            rows = self._chunk_loader()
            metadata: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["text_hash"] = _text_hash(str(item["text"]))
                metadata.append(item)

            if not metadata:
                self._clear_files()
                self._state = ([], None, "empty")
                self._stamp = self._file_stamp()
                return {"chunks": 0, "mode": "empty", "embedded_now": 0}

            cache: dict[str, np.ndarray] = {}
            if not full:
                self.reload(force=True)
                old_meta, old_vectors, old_mode = self._state
                if old_mode == "numpy" and old_vectors is not None:
                    for meta, vector in zip(old_meta, old_vectors):
                        text_hash = meta.get("text_hash")
                        if text_hash:
                            cache[text_hash] = vector

            text_by_hash: dict[str, str] = {}
            for item in metadata:
                text_by_hash.setdefault(item["text_hash"], str(item["text"]))
            missing = [h for h in text_by_hash if h not in cache]
            total = len(missing)

            done = 0
            last_save = time.monotonic()
            for start in range(0, total, ENCODE_SLICE):
                part = missing[start : start + ENCODE_SLICE]
                new_vectors = encode_texts([text_by_hash[h] for h in part])
                for text_hash, vector in zip(part, new_vectors):
                    cache[text_hash] = vector
                done += len(part)
                if progress is not None:
                    progress(done, total)
                if done < total and time.monotonic() - last_save >= CHECKPOINT_SECONDS:
                    self._save_partial(metadata, cache)
                    last_save = time.monotonic()

            vectors = np.vstack([cache[item["text_hash"]] for item in metadata]).astype("float32")
            self._write(metadata, vectors)
            self._state = (metadata, vectors, "numpy")
            self._stamp = self._file_stamp()
            return {"chunks": len(metadata), "mode": "numpy", "embedded_now": total}

    def add_chunks(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Добавляет новые фрагменты в УЖЕ построенный индекс (эмбеддятся только они).

        Фрагменты, текст которых уже есть в индексе, пропускаются. Возвращает список реально добавленных.
        Если индекс не построен или устарел, выбрасывает RuntimeError: иначе в нём оказались бы
        только новые фрагменты, а вся остальная база пропала бы из поиска.
        """
        with self._lock:
            self.reload(force=True)
            metadata, vectors, mode = self._state
            if mode != "numpy" or vectors is None:
                raise RuntimeError(
                    f"Индекс «{self.name}» не готов (режим: {mode}). Сначала постройте его: {self._rebuild_hint}"
                )

            known = {m.get("text_hash") for m in metadata}
            fresh: list[dict[str, Any]] = []
            for raw in items:
                text_hash = _text_hash(str(raw["text"]))
                if text_hash in known:
                    continue
                known.add(text_hash)
                item = dict(raw)
                item["text_hash"] = text_hash
                fresh.append(item)
            if not fresh:
                return []

            parts = [
                encode_texts([str(item["text"]) for item in fresh[start : start + ENCODE_SLICE]])
                for start in range(0, len(fresh), ENCODE_SLICE)
            ]
            new_vectors = np.vstack(parts).astype("float32")
            if new_vectors.shape[1] != vectors.shape[1]:
                raise RuntimeError("Размерность новых эмбеддингов не совпадает с индексом. Нужна полная переиндексация.")

            next_id = max((int(m.get("id", 0)) for m in metadata), default=0) + 1
            for offset, item in enumerate(fresh):
                item["id"] = next_id + offset

            all_meta = metadata + fresh
            all_vectors = np.vstack([vectors, new_vectors]).astype("float32")
            self._write(all_meta, all_vectors)
            self._state = (all_meta, all_vectors, "numpy")
            self._stamp = self._file_stamp()
            return fresh
    # ---- поиск -------------------------------------------------------------

    def search_vector(self, query_vector: np.ndarray, top_k: int = TOP_K) -> list[dict[str, Any]]:
        """Поиск по уже посчитанному вектору запроса (shape (1, dim)). Так запрос кодируется один раз на обе базы."""
        self.reload()
        metadata, vectors, mode = self._state

        if mode == "stale":
            # Громкая ошибка вместо тихих «100% оригинальности» по пустому индексу.
            raise RuntimeError(
                f"RAG-индекс «{self.name}» построен другой моделью эмбеддингов и ещё не обновлён. "
                f"Выполните переиндексацию: {self._rebuild_hint}"
            )
        if not metadata or vectors is None:
            return []
        if query_vector.size == 0:
            return []
        if query_vector.shape[1] != vectors.shape[1]:
            raise RuntimeError(
                f"Размерность эмбеддинга запроса не совпадает с индексом «{self.name}». "
                f"Выполните полную переиндексацию: {self._rebuild_hint}"
            )

        scores = vectors @ query_vector[0]
        k = min(max(1, top_k), len(metadata))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]

        results: list[dict[str, Any]] = []
        for idx in top:
            item = dict(metadata[int(idx)])
            item["similarity"] = round(max(0.0, min(1.0, float(scores[idx]))), 4)
            item["origin"] = self.name
            results.append(item)
        return results

    def search(self, query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        self.reload()
        if self.mode == "empty":
            return []
        return self.search_vector(encode_texts([query]), top_k)


class ReferenceOnlyRAG:
    """Поиск ТОЛЬКО по эталонной SQLite-базе. Загруженные пользователем РПД в поиске не участвуют."""

    def __init__(self, reference: RAGService) -> None:
        self.reference = reference

    @property
    def services(self) -> list[RAGService]:
        return [self.reference]

    def reload(self, force: bool = False) -> None:
        self.reference.reload(force)

    def rebuild(
        self,
        full: bool = False,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Ничего не перестраивает: индекс эталонной базы строится вручную (scripts/build_reference_index.py)."""
        self.reference.reload(force=True)
        return {**self.reference.status(), "embedded_now": 0}

    def add_chunks(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Добавляет фрагменты в индекс эталонной базы (используется страницей администратора)."""
        return self.reference.add_chunks(items)

    def search(self, query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        self.reload()
        if self.reference.mode == "empty":
            return []
        query_vector = encode_texts([query])
        return self.reference.search_vector(query_vector, max(1, top_k))

    def status(self) -> dict[str, Any]:
        return {**self.reference.status(), "reference": self.reference.status()}


def create_rag() -> ReferenceOnlyRAG:
    """Собирает поиск по эталонной базе. Вызывается в web-приложении и в MCP-сервере."""
    return ReferenceOnlyRAG(
        reference=RAGService(
            name=REFERENCE_ORIGIN,
            index_dir=REFERENCE_INDEX_DIR,
            chunk_loader=get_reference_chunks,
            rebuild_hint="python scripts/build_reference_index.py",
        ),
    )
