"""Stable inference boundary for Context Engine."""

from .service import context_overflow, inference, shrunk_budget

__all__ = ["context_overflow", "inference", "shrunk_budget"]
