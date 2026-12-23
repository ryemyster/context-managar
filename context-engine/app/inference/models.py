"""Provider-neutral inference request models."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    model: str
    timeout: float
    temperature: float = 0.1
    max_tokens: int = 400
    context_window: int | None = None
    response_schema: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatRequest:
    messages: list[dict[str, Any]]
    model: str
    timeout: float
    tools: list[dict[str, Any]] = field(default_factory=list)
    response_schema: dict[str, Any] | None = None
    temperature: float = 0.1
    max_tokens: int = 400
    context_window: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EmbeddingRequest:
    text: str
    model: str
    timeout: float = 90.0


@dataclass(frozen=True)
class EmbeddingBatchRequest:
    texts: list[str]
    model: str
    timeout: float = 90.0
