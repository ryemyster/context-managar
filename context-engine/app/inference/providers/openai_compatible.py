"""Provider for cloud endpoints implementing the OpenAI API specification."""

import httpx

from ... import model_usage
from ...logger import log
from ._http import raise_with_detail
from ..models import (
    ChatRequest,
    EmbeddingBatchRequest,
    EmbeddingRequest,
    GenerationRequest,
)


class OpenAICompatibleProvider:
    name = "openai_compatible"

    def __init__(self, endpoint: str, api_key: str = "", reasoning_effort: str = ""):
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        # Thinking models otherwise spend the whole max_tokens budget reasoning
        # and return empty content; "none" turns that off on servers that
        # accept it (verified on Ollama's /v1). Unset by default because some
        # servers reject the field for models that do not reason.
        self.reasoning_effort = reasoning_effort
        self._client: httpx.AsyncClient | None = None

    def get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
            self._client = httpx.AsyncClient(base_url=self.endpoint, headers=headers)
        return self._client

    @staticmethod
    def _message(payload: dict) -> dict:
        choices = payload.get("choices") or []
        if not choices:
            return {}
        message = dict(choices[0].get("message") or {})
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    import json

                    function["arguments"] = json.loads(arguments)
                except Exception:
                    pass
        return message

    async def generate(self, request: GenerationRequest) -> str:
        message = await self.chat(
            ChatRequest(
                messages=[{"role": "user", "content": request.prompt}],
                model=request.model,
                timeout=request.timeout,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                response_schema=request.response_schema,
                extra=request.extra,
            )
        )
        return str(message.get("content") or "").strip()

    async def chat(self, request: ChatRequest) -> dict:
        payload = {
            "model": request.model,
            "messages": request.messages,
            "stream": False,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.tools:
            payload["tools"] = request.tools
        if request.response_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "context_engine_response",
                    # Tool arguments are dynamic objects whose properties come
                    # from the enabled tool definitions. Service-side validation
                    # preserves safety without falsely claiming a strict schema.
                    "strict": False,
                    "schema": request.response_schema,
                },
            }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        payload.update(request.extra)
        response = await self.get_client().post(
            "/chat/completions",
            json=payload,
            timeout=request.timeout,
        )
        raise_with_detail(response)
        body = response.json()
        counts = body.get("usage") or {}
        model_usage.report(model_usage.Usage(
            tokens_in=counts.get("prompt_tokens"), tokens_out=counts.get("completion_tokens"),
        ))
        return self._message(body)

    async def embed(self, request: EmbeddingRequest) -> list[float] | None:
        response = await self.get_client().post(
            "/embeddings",
            json={"model": request.model, "input": request.text},
            timeout=request.timeout,
        )
        raise_with_detail(response)
        data = response.json().get("data") or []
        return data[0].get("embedding") if data else None

    async def embed_batch(self, request: EmbeddingBatchRequest) -> list[list[float]]:
        response = await self.get_client().post(
            "/embeddings",
            json={"model": request.model, "input": request.texts},
            timeout=request.timeout,
        )
        raise_with_detail(response)
        data = sorted(response.json().get("data") or [], key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in data]

    async def list_models(self) -> list[str]:
        try:
            response = await self.get_client().get("/models", timeout=5.0)
            if response.status_code == 200:
                return [model["id"] for model in response.json().get("data", [])]
        except Exception as exc:
            log.debug("openai-compatible list_models failed: %s", exc)
        return []

    async def loaded_models(self) -> list[str]:
        return []

    async def loaded_context(self, model: str) -> int | None:
        return None
