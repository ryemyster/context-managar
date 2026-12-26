import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "context-engine"))

from app.metrics_sink import sink


@pytest.fixture(autouse=True)
def _disable_metrics_persistence():
    """Keep tests offline: never write metric samples to the real metrics DB."""
    sink.enable(False)
    yield
    sink.enable(False)


@pytest.fixture(autouse=True)
def _no_live_context_probe(request, monkeypatch):
    """Keep tests offline: the loaded-context probe would call Ollama's /api/ps.

    Tests named for loaded_context exercise the real method with a mocked client.
    """
    if "loaded_context" in request.node.name:
        yield
        return
    from app.inference.providers.ollama import OllamaProvider

    async def _unknown(self, model):
        return None

    monkeypatch.setattr(OllamaProvider, "loaded_context", _unknown)
    yield


@pytest.fixture(autouse=True)
def _own_keyword_index(tmp_path, monkeypatch):
    """No test may write to the real word index."""
    from app import config

    monkeypatch.setattr(config, "KEYWORD_INDEX_PATH", tmp_path / "keyword-index" / "words.sqlite3")
