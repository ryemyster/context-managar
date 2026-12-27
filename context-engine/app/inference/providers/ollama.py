"""Ollama implementation of the provider contract."""

import httpx

from ... import config as app_config, model_usage
from ...logger import log
from ._http import raise_with_detail as _raise_with_detail
from ..models import (
    ChatRequest,
    EmbeddingBatchRequest,
    EmbeddingRequest,
    GenerationRequest,
)


def _report_usage(body: dict) -> None:
    def ms(key: str) -> float | None:   # Ollama reports nanoseconds
        return body[key] / 1e6 if isinstance(body.get(key), (int, float)) else None

    model_usage.report(model_usage.Usage(
        tokens_in=body.get("prompt_eval_count"),
        tokens_out=body.get("eval_count"),
        output_ms=ms("eval_duration"),
        load_ms=ms("load_duration"),
    ))


class OllamaProvider:
    name = "ollama"

    def __init__(self, endpoint: str, api_key: str = ""):
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self._client: httpx.AsyncClient | None = None

    def get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            self._client = httpx.AsyncClient(base_url=self.endpoint, headers=headers)
        return self._client

    async def generate(self, request: GenerationRequest) -> str:
        payload = {
            "model": request.model,
            "prompt": request.prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }
        if request.response_schema:
            payload["format"] = request.response_schema
        if request.context_window:
            payload["options"]["num_ctx"] = request.context_window
        payload.update(request.extra)
        response = await self.get_client().post(
            "/api/generate",
            json=payload,
            timeout=request.timeout,
        )
        _raise_with_detail(response)
        body = response.json()
        _report_usage(body)
        return body.get("response", "").strip()

    async def chat(self, request: ChatRequest) -> dict:
        payload = {
            "model": request.model,
            "messages": request.messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens,
            },
        }
        if request.tools:
            payload["tools"] = request.tools
        if request.response_schema:
            payload["format"] = request.response_schema
        if request.context_window:
            payload["options"]["num_ctx"] = request.context_window
        payload.update(request.extra)
        response = await self.get_client().post(
            "/api/chat",
            json=payload,
            timeout=request.timeout,
        )
        _raise_with_detail(response)
        body = response.json()
        _report_usage(body)
        return body.get("message", {})

    async def embed(self, request: EmbeddingRequest) -> list[float] | None:
        response = await self.get_client().post(
            "/api/embeddings",
            json={
                "model": request.model,
                "prompt": request.text,
                "keep_alive": app_config.OLLAMA_EMBED_KEEP_ALIVE,
            },
            timeout=request.timeout,
        )
        _raise_with_detail(response)
        return response.json().get("embedding")

    async def embed_batch(self, request: EmbeddingBatchRequest) -> list[list[float]]:
        # /api/embed returns unit-length vectors, /api/embeddings does not. The
        # vector table is searched by cosine distance, which ignores length.
        response = await self.get_client().post(
            "/api/embed",
            json={
                "model": request.model,
                "input": request.texts,
                "keep_alive": app_config.OLLAMA_EMBED_KEEP_ALIVE,
            },
            timeout=request.timeout,
        )
        _raise_with_detail(response)
        return response.json().get("embeddings") or []

    async def list_models(self) -> list[str]:
        try:
            response = await self.get_client().get("/api/tags", timeout=5.0)
            if response.status_code == 200:
                return [model["name"] for model in response.json().get("models", [])]
        except Exception as exc:
            log.debug("ollama list_models failed: %s", exc)
        return []

    async def loaded_models(self) -> list[str]:
        try:
            response = await self.get_client().get("/api/ps", timeout=5.0)
            if response.status_code == 200:
                return [
                    model["name"]
                    for model in response.json().get("models", [])
                ]
        except Exception as exc:
            log.debug("ollama loaded_models failed: %s", exc)
        return []

    async def loaded_model_sizes(self) -> dict[str, int]:
        """Memory each loaded model takes, in bytes, from /api/ps."""
        try:
            response = await self.get_client().get("/api/ps", timeout=5.0)
            if response.status_code == 200:
                return {model["name"]: int(model.get("size") or 0) for model in response.json().get("models", [])}
        except Exception as exc:
            log.debug("ollama loaded_model_sizes failed: %s", exc)
        return {}

    async def loaded_context(self, model: str) -> int | None:
        """Context length Ollama loaded the model with, from /api/ps.

        Ollama silently loads a smaller context than num_ctx asks for when the
        larger one does not fit in free memory (4096 on a 16 GB Mac running a
        9b model), so the requested size cannot be trusted for prompt budgets.
        """
        try:
            response = await self.get_client().get("/api/ps", timeout=5.0)
            if response.status_code != 200:
                return None
            for entry in response.json().get("models", []):
                name = entry.get("name") or entry.get("model") or ""
                if name in (model, f"{model}:latest") and entry.get("context_length"):
                    return int(entry["context_length"])
        except Exception as exc:
            log.debug("ollama loaded_context failed: %s", exc)
        return None
