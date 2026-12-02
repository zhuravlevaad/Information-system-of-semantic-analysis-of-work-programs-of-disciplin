from __future__ import annotations

import logging

import httpx

from ..config import (
    BASE_DIR,
    LLM_ENABLED,
    LLM_NUM_CTX,
    LLM_TIMEOUT_SECONDS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)
from .embeddings import describe_http_error, model_installed

logger = logging.getLogger(__name__)


def _clip(text: str, max_words: int) -> str:
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words]) + " …"


class LLMService:
    def __init__(self) -> None:
        self.enabled = bool(LLM_ENABLED and OLLAMA_MODEL and OLLAMA_MODEL != "YOUR_MODEL_NAME")
        self.prompt_template = (
            BASE_DIR / "app" / "prompts" / "rag_prompt.txt"
        ).read_text(encoding="utf-8")
        self.last_status = "disabled" if not self.enabled else "ready"
        self.base_url = OLLAMA_BASE_URL.rstrip("/")

    @staticmethod
    def _fallback(similarity: float, reason: str) -> str:
        return (
            f"Векторная близость {similarity:.2f} выше порога. "
            f"{reason} Фрагмент рекомендуется проверить вручную."
        ).replace("  ", " ")

    async def check(self) -> dict:
        """Проверка: запущена ли Ollama и скачана ли модель объяснений."""
        if not self.enabled:
            return {"ok": False, "error": "LLM выключена: проверьте LLM_ENABLED и OLLAMA_MODEL в .env"}
        try:
            async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
                response = await client.get(f"{self.base_url}/api/tags")
            if response.status_code >= 400:
                return {"ok": False, "error": f"Запрос /api/tags: {describe_http_error(response)}"}
            names = {m.get("name") for m in response.json().get("models", []) if m.get("name")}
            if not model_installed(OLLAMA_MODEL, names):
                return {
                    "ok": False,
                    "error": f"Модель {OLLAMA_MODEL} не скачана. Выполните: ollama pull {OLLAMA_MODEL}",
                    "installed": sorted(names),
                }
            return {"ok": True, "model": OLLAMA_MODEL}
        except Exception as exc:
            return {"ok": False, "error": f"Ollama недоступна: {type(exc).__name__}. Запущена ли Ollama?"}

    async def warmup(self) -> None:
        """Загружает модель в память заранее, чтобы первое объяснение не упало по таймауту."""
        if not self.enabled:
            return
        try:
            async with httpx.AsyncClient(timeout=LLM_TIMEOUT_SECONDS, trust_env=False) as client:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": OLLAMA_MODEL, "prompt": "", "keep_alive": "30m"},
                )
            if response.status_code >= 400:
                self.last_status = f"warmup failed: HTTP {response.status_code}"
                logger.warning("Прогрев LLM не удался. %s", describe_http_error(response))
                return
            self.last_status = "ready"
        except Exception as exc:
            self.last_status = f"warmup failed: {type(exc).__name__}"
            logger.warning("Прогрев LLM не удался: %s", exc)

    async def explain_match(
        self, target_text: str, source_texts: list[str], similarity: float
    ) -> str:
        if not self.enabled:
            self.last_status = "disabled"
            return self._fallback(similarity, "")

        context = "\n\n".join(
            f"[Источник {index + 1}]\n{_clip(text, 120)}"
            for index, text in enumerate(source_texts)
        )
        prompt = self.prompt_template.format(
            target_text=_clip(target_text, 120),
            retrieved_context=context,
            similarity=f"{similarity:.2f}",
        )
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": 0.1,
                "num_ctx": LLM_NUM_CTX,
                "num_predict": 200,  # ответ короткий: 2–3 предложения
            },
        }
        try:
            async with httpx.AsyncClient(timeout=LLM_TIMEOUT_SECONDS, trust_env=False) as client:
                response = await client.post(f"{self.base_url}/api/generate", json=payload)
            if response.status_code >= 400:
                self.last_status = f"fallback: HTTP {response.status_code}"
                logger.error("Ollama не смогла объяснить совпадение. %s", describe_http_error(response))
            else:
                text = str(response.json().get("response", "")).strip()
                if text:
                    self.last_status = "ok"
                    return text
                self.last_status = "fallback: empty response"
                logger.warning("LLM вернула пустой ответ")
        except Exception as exc:
            self.last_status = f"fallback: {type(exc).__name__}"
            logger.exception("Не удалось получить объяснение от LLM")

        return self._fallback(similarity, "LLM недоступна, показано автоматическое объяснение.")