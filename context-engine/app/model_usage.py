"""Token counts a provider reported for its last call, read when that call is recorded."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class Usage:
    tokens_in: int | None = None       # whole prompt, including any part the server had cached
    tokens_out: int | None = None
    output_ms: float | None = None     # time spent writing the answer
    load_ms: float | None = None       # time spent loading the model


_last: ContextVar[Usage | None] = ContextVar("inference_usage", default=None)


def report(usage: Usage) -> None:
    _last.set(usage)


def take() -> Usage:
    """The usage reported since the last take(); empty when the provider gave none."""
    usage = _last.get() or Usage()
    _last.set(None)
    return usage
