"""
context-engine — local AI context and retrieval layer for Claude Code.

Claude Code is the engineer. This is the scout.
Spend local tokens on recall. Spend Claude tokens on judgment.

Hard rules enforced here:
- Never write to /repo
- Validate all paths (path traversal guard in repo_reader.py)
- Single worker, and one generation at a time (INFERENCE_GENERATION_CONCURRENCY)
- Graceful degradation on all external services (Ollama, Supabase)
"""

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI

from . import artifact_store, auto_index, config
from .inference import inference
from .logger import log
from .middleware import AuthMiddleware, RequestLogMiddleware
from .routes.agents import router as agents_router
from .routes.health import router as health_router
from .routes.repo import router as repo_router
from .routes.vector import router as vector_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("context-engine starting")
    log.info("  repo_root=%s", config.REPO_ROOT)
    log.info(
        "  generation_provider=%s endpoint=%s model=%s",
        inference.settings.generation.name,
        inference.settings.generation.endpoint,
        inference.settings.fast_model,
    )
    log.info("  reason_model=%s", inference.settings.reasoning_model)
    log.info("  agent_model=%s", inference.settings.agent_model)
    log.info(
        "  embedding_provider=%s endpoint=%s model=%s",
        inference.settings.embedding.name,
        inference.settings.embedding.endpoint,
        inference.settings.embedding_model,
    )
    log.info("  supabase=%s", config.SUPABASE_URL or "not configured")
    log.info("  log_level=%s", config.LOG_LEVEL)
    interrupted = await asyncio.to_thread(artifact_store.close_interrupted_runs)
    if interrupted:
        log.warning("closed %d run(s) left unfinished by the last shutdown", interrupted)
    indexing = asyncio.create_task(auto_index.run_forever())
    log.info("context-engine ready on :8088")
    yield
    indexing.cancel()
    log.info("context-engine shutting down")


app = FastAPI(
    title="context-engine",
    version="1.0.0",
    description="Local AI context layer for Claude Code. Scout, not engineer.",
    lifespan=lifespan,
)

# Apply middlewares
app.add_middleware(RequestLogMiddleware)
app.add_middleware(AuthMiddleware)

app.include_router(health_router)
app.include_router(repo_router)
app.include_router(vector_router)
app.include_router(agents_router)
