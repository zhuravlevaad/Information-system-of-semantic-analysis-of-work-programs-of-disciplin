from __future__ import annotations

import httpx
import numpy as np

from ..config import (
    EMBED_BATCH_SIZE,
    EMBED_MODEL,
    EMBED_PREFIX,
    EMBED_TIMEOUT_SECONDS,
    OLLAMA_BASE_URL,
)


class EmbeddingError(RuntimeError):
    """Не удалось получить эмбеддинги от Ollama."""


def _embed_url() -> str:
    return f"{OLLAMA_BASE_URL.rstrip('/')}/api/embed"


def _prepare(text: str) -> str:
    text = " ".join(text.split())
    return f"{EMBED_PREFIX} {text}" if EMBED_PREFIX else text


def model_installed(wanted: str, installed_names: set[str]) -> bool:
    """'qwen2.5:3b' ищется как есть, 'nomic-embed-text-v2-moe' — ещё и как ':latest'."""
    if wanted in installed_names:
        return True
    return ":" not in wanted and f"{wanted}:latest" in installed_names


def describe_http_error(response: httpx.Response) -> str:
    """Короткое описание ответа с ошибкой: код и начало тела (видно, кто отвечает — Ollama или прокси)."""
    body = " ".join((response.text or "").split())[:200]
    text = f"HTTP {response.status_code}: {body or 'пустой ответ'}"
    if response.status_code in (502, 503, 504):
        text += (
            " | Проверьте, что Ollama запущена (ollama serve) и что порт "
            f"{OLLAMA_BASE_URL} не перехватывает прокси/VPN."
        )
    return text


def encode_texts(texts: list[str]) -> np.ndarray:
    """Возвращает L2-нормализованные векторы (n, dim). Работает через Ollama /api/embed."""
    if not texts:
        return np.empty((0, 0), dtype="float32")

    vectors: list[list[float]] = []
    try:
        # trust_env=False: Ollama локальная, системный прокси/VPN к ней применяться не должен.
        with httpx.Client(timeout=EMBED_TIMEOUT_SECONDS, trust_env=False) as client:
            for start in range(0, len(texts), EMBED_BATCH_SIZE):
                batch = [_prepare(t) for t in texts[start : start + EMBED_BATCH_SIZE]]
                response = client.post(
                    _embed_url(),
                    json={
                        "model": EMBED_MODEL,
                        "input": batch,
                        "truncate": True,
                        "keep_alive": "10m",
                    },
                )
                if response.status_code == 404:
                    raise EmbeddingError(
                        f"Модель эмбеддингов {EMBED_MODEL} не найдена в Ollama. "
                        f"Выполните: ollama pull {EMBED_MODEL}"
                    )
                if response.status_code >= 400:
                    raise EmbeddingError(
                        f"Ollama ответила ошибкой на запрос эмбеддингов. {describe_http_error(response)}"
                    )
                embeddings = response.json().get("embeddings")
                if not embeddings or len(embeddings) != len(batch):
                    raise EmbeddingError("Ollama вернула неожиданный ответ на запрос эмбеддингов.")
                vectors.extend(embeddings)
    except EmbeddingError:
        raise
    except httpx.HTTPError as exc:
        raise EmbeddingError(
            f"Ollama недоступна ({type(exc).__name__}). "
            f"Запущена ли Ollama по адресу {OLLAMA_BASE_URL}?"
        ) from exc

    array = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return array / norms


async def check_embeddings() -> dict:
    """Проверка для /api/ollama-status: Ollama запущена, модель скачана, эмбеддинг считается."""
    base = OLLAMA_BASE_URL.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=EMBED_TIMEOUT_SECONDS, trust_env=False) as client:
            tags = await client.get(f"{base}/api/tags")
            if tags.status_code >= 400:
                return {"ok": False, "error": f"Запрос /api/tags: {describe_http_error(tags)}"}
            names = {m.get("name") for m in tags.json().get("models", []) if m.get("name")}
            if not model_installed(EMBED_MODEL, names):
                return {
                    "ok": False,
                    "error": f"Модель {EMBED_MODEL} не скачана. Выполните: ollama pull {EMBED_MODEL}",
                    "installed": sorted(names),
                }
            response = await client.post(
                f"{base}/api/embed",
                json={"model": EMBED_MODEL, "input": [_prepare("проверка связи")]},
            )
            if response.status_code >= 400:
                return {"ok": False, "error": f"Запрос /api/embed: {describe_http_error(response)}"}
            dim = len(response.json()["embeddings"][0])
        return {"ok": True, "model": EMBED_MODEL, "dim": dim}
    except Exception as exc:
        return {"ok": False, "error": f"Ollama недоступна: {type(exc).__name__}: {exc}"}