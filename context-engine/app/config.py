"""
config.py — all environment variables and constants for context-engine.
Single source of truth. All other modules import from here.
"""

import os
from pathlib import Path


def _clean_env_path(value: str) -> str:
    """Trim whitespace and one matching quote pair from a path env var."""
    cleaned = value.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _resolve_outside_repo(raw_value: str, repo_root: Path, name: str) -> Path:
    path = Path(_clean_env_path(raw_value)).expanduser().resolve()
    resolved_repo = repo_root.resolve()
    if path == resolved_repo or path.is_relative_to(resolved_repo):
        raise RuntimeError(
            f"{name} must be outside REPO_ROOT; generated artifacts would "
            f"pollute repository scans: {name}={path} REPO_ROOT={resolved_repo}"
        )
    return path


def resolve_output_dir(raw_value: str, repo_root: Path) -> Path:
    """
    Resolve OUTPUT_DIR and reject paths inside REPO_ROOT.

    Artifacts are generated retrieval outputs. If they land inside the repo tree,
    future scans and indexes can ingest generated artifacts as source context.
    """
    return _resolve_outside_repo(raw_value, repo_root, "OUTPUT_DIR")


def default_metrics_db_path(output_dir: Path) -> Path:
    """
    Metrics live beside the artifacts dir, not inside it: artifact eviction
    deletes top-level files there, and metrics history is not expendable.
    """
    parent = output_dir.parent
    base = output_dir if parent == Path(output_dir.anchor) else parent
    return base / "metrics" / "metrics.sqlite3"

# ── Ollama ─────────────────────────────────────────────────────────────────────
OLLAMA_HOST         = os.getenv("OLLAMA_HOST",         "http://founderos-ollama:11434")
OLLAMA_MODEL        = os.getenv("OLLAMA_MODEL",        "qwen2.5-coder:3b")
OLLAMA_REASON_MODEL = os.getenv("OLLAMA_REASON_MODEL", "qwen3.5:9b")
OLLAMA_ARCH_MODEL   = os.getenv("OLLAMA_ARCH_MODEL",   "qwen3:4b")
OLLAMA_AGENT_MODEL  = os.getenv("OLLAMA_AGENT_MODEL",  OLLAMA_ARCH_MODEL)
OLLAMA_AGENT_SELECT_MODEL = os.getenv("OLLAMA_AGENT_SELECT_MODEL", OLLAMA_MODEL)
OLLAMA_AGENT_VERIFY_MODEL = os.getenv("OLLAMA_AGENT_VERIFY_MODEL", OLLAMA_MODEL)
OLLAMA_EMBED_MODEL  = os.getenv("OLLAMA_EMBED_MODEL",  "nomic-embed-text")

# Inference timeouts (seconds) — defaults are benchmark max × 1.1 for the original
# model set (Apple Silicon M-series, local Ollama). Re-measure with
# scripts/bench-inference.py and override in .env after changing models.
OLLAMA_TIMEOUT        = float(os.getenv("OLLAMA_TIMEOUT",        "150.0"))  # fast role per call; qwen2.5-coder:3b max observed 122.8s × 1.1 → 150s
OLLAMA_REASON_TIMEOUT = float(os.getenv("OLLAMA_REASON_TIMEOUT", "600.0"))  # reasoning role per call; qwen3.5:9b max observed 519.3s × 1.1 → 600s
OLLAMA_EMBED_TIMEOUT  = float(os.getenv("OLLAMA_EMBED_TIMEOUT",  "90.0"))   # per embedding request (/index, /vector-search, /context)
OLLAMA_NUM_CTX        = int(os.getenv("OLLAMA_NUM_CTX", "32768"))
OLLAMA_NUM_PREDICT    = 400     # max output tokens for code model
OLLAMA_JSON_NUM_PREDICT = int(os.getenv("OLLAMA_JSON_NUM_PREDICT", "1200"))  # schema-constrained JSON replies (/summarize /scan /context); 800 cut a 4b model's JSON mid-object
OLLAMA_REASON_PREDICT = 1024    # reasoning model needs room for chain-of-thought

# Ollama runs one generation at a time per model, so parallel calls only wait
# inside each other's timeouts. Calls queue here instead and their timeout starts
# when they get a slot. Raise both for a provider that really runs in parallel.
INFERENCE_GENERATION_CONCURRENCY = max(1, int(os.getenv("INFERENCE_GENERATION_CONCURRENCY", "1")))
AGENT_RUN_CONCURRENCY            = max(1, int(os.getenv("AGENT_RUN_CONCURRENCY", "1")))
# How long Ollama keeps the embedding model loaded after a request.
OLLAMA_EMBED_KEEP_ALIVE = os.getenv("OLLAMA_EMBED_KEEP_ALIVE", "5m")

# Agentic loop settings — tuned for qwen3:4b agent model (select/verify stay on 3b fast path)
OLLAMA_AGENT_TIMEOUT        = float(os.getenv("OLLAMA_AGENT_TIMEOUT",        "3000.0")) # 50 min total: covers ~4 deep qwen3:4b turns with tool calls
OLLAMA_AGENT_CALL_TIMEOUT   = float(os.getenv("OLLAMA_AGENT_CALL_TIMEOUT",   "650.0"))  # per-call limit; qwen3:4b max observed 562.6s × 1.1 → 650s
OLLAMA_AGENT_SELECT_TIMEOUT = float(os.getenv("OLLAMA_AGENT_SELECT_TIMEOUT", "45.0"))   # schema-constrained next-action selection (3b, always fast)
OLLAMA_AGENT_MEMORY_TIMEOUT = float(os.getenv("OLLAMA_AGENT_MEMORY_TIMEOUT", "10.0"))   # memory is useful but must not block the agent
OLLAMA_AGENT_VERIFY_TIMEOUT = float(os.getenv("OLLAMA_AGENT_VERIFY_TIMEOUT", "60.0"))   # verification degrades gracefully when reasoning is slow
OLLAMA_AGENT_NUM_PREDICT    = int(os.getenv("OLLAMA_AGENT_NUM_PREDICT",      "400"))    # bound each tool-selection/final-answer response
OLLAMA_AGENT_VERIFY_NUM_PREDICT = int(os.getenv("OLLAMA_AGENT_VERIFY_NUM_PREDICT", "400"))  # verifier JSON output; 200 cut off a 9b model's rationale
AGENT_MAX_ITERATIONS        = int(os.getenv("AGENT_MAX_ITERATIONS",          "10"))     # max think→act cycles before forced stop
AGENT_MAX_REPAIR_ITERATIONS = int(os.getenv("AGENT_MAX_REPAIR_ITERATIONS",   "3"))      # max tool cycles in the single repair pass after a failed verification
# Runs that end this way return their answer marked "not verified", and it never enters agent memory.
UNVERIFIED_STOP_REASONS = frozenset({"verification_failed", "verification_unavailable"})
AGENT_TOOL_RESULT_MAX_CHARS = int(os.getenv("AGENT_TOOL_RESULT_MAX_CHARS",   "3000"))   # truncate tool results to protect context window
AGENT_SEARCH_FIRST_CHARS    = int(os.getenv("AGENT_SEARCH_FIRST_CHARS",      "1500"))   # search results given to the agent before its first step; 0 turns this off
AGENT_FIRST_READS_CHARS     = int(os.getenv("AGENT_FIRST_READS_CHARS",       "7000"))   # source text of the named files and functions, read before the first step and kept in view; 0 turns this off
AGENT_EVIDENCE_MAX_CHARS    = int(os.getenv("AGENT_EVIDENCE_MAX_CHARS",      "20000"))  # conversation and tool evidence shown to every agent step, newest first; cut further when the loaded context is smaller

# ── Paths ──────────────────────────────────────────────────────────────────────
REPO_ROOT  = Path(_clean_env_path(os.getenv("REPO_ROOT", "/repo"))).expanduser().resolve()
OUTPUT_DIR = resolve_output_dir(os.getenv("OUTPUT_DIR", "/output"), REPO_ROOT)

# Max size of the artifacts dir before oldest files are evicted (0 = no limit)
ARTIFACTS_MAX_MB = int(os.getenv("ARTIFACTS_MAX_MB", "50"))

# ── Scan limits ────────────────────────────────────────────────────────────────
MAX_FILE_BYTES       = int(os.getenv("MAX_FILE_BYTES",       "262144"))  # 256 KB per file
MAX_FILES_PER_SCAN   = int(os.getenv("MAX_FILES_PER_SCAN",   "80"))
MAX_SNIPPETS_PER_QUERY = int(os.getenv("MAX_SNIPPETS_PER_QUERY", "20"))
MAX_TOTAL_CHARS      = 3_500   # ~875 tokens — safe for 2048 ctx with prompt overhead
DIFF_MAX_CHARS       = 8_000   # ~2000 tokens — the most of a diff that one review call reads; larger diffs take several calls
DIFF_REVIEW_BUDGET_S = float(os.getenv("DIFF_REVIEW_BUDGET_S", "600"))  # no new part of a diff is started after this; keep below CONTEXT_ENGINE_MCP_RUN_TIMEOUT

# ── Supabase ───────────────────────────────────────────────────────────────────
SUPABASE_URL              = os.getenv("SUPABASE_URL",              "")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
SUPABASE_VECTOR_TABLE     = os.getenv("SUPABASE_VECTOR_TABLE",     "code_embeddings")
SUPABASE_MATCH_FUNCTION   = os.getenv("SUPABASE_MATCH_FUNCTION",   "match_code_embeddings")
# The engine's own output (agent runs, endpoint artifacts) is indexed here, so it
# does not crowd code and curated notes out of search. Agent memory reads both.
SUPABASE_ARCHIVE_TABLE          = os.getenv("SUPABASE_ARCHIVE_TABLE",          "code_embeddings_archive")
SUPABASE_ARCHIVE_MATCH_FUNCTION = os.getenv("SUPABASE_ARCHIVE_MATCH_FUNCTION", "match_code_embeddings_archive")

# ── Security ───────────────────────────────────────────────────────────────────
# Set CONTEXT_ENGINE_API_KEY to a non-empty string to require X-API-Key on every request.
# Leave empty (default) to allow unauthenticated local access.
# Cloud deployments MUST set this. Local dev can leave it unset.
CONTEXT_ENGINE_API_KEY = os.getenv("CONTEXT_ENGINE_API_KEY", "")

# Optional public URLs for deployment-aware /setup output.
# When unset, /setup derives values from the incoming request and falls back to
# localhost-oriented defaults for local launchd installs.
CONTEXT_ENGINE_PUBLIC_BASE_URL = os.getenv("CONTEXT_ENGINE_PUBLIC_BASE_URL", "").strip()
CONTEXT_ENGINE_PUBLIC_MCP_URL = os.getenv("CONTEXT_ENGINE_PUBLIC_MCP_URL", "").strip()

# ── Logging ────────────────────────────────────────────────────────────────────
LOG_LEVEL  = os.getenv("LOG_LEVEL",  "INFO").upper()
LOG_FORMAT = os.getenv("LOG_FORMAT", "text").lower()   # "text" or "json"

SLOW_REQUEST_MS = int(os.getenv("SLOW_REQUEST_MS", "5000"))

# ── Metrics persistence + stats dashboard ──────────────────────────────────────
# REST and MCP append metric samples to a local SQLite file; the stats dashboard
# (stats_server.py, 127.0.0.1:9333) charts them across restarts.
METRICS_PERSIST        = os.getenv("METRICS_PERSIST", "true").strip().lower() not in {"0", "false", "no", "off"}
METRICS_DB_PATH        = _resolve_outside_repo(
    os.getenv("METRICS_DB_PATH", str(default_metrics_db_path(OUTPUT_DIR))), REPO_ROOT, "METRICS_DB_PATH"
)
# Word search over the indexed chunks, and the list of projects kept up to date.
KEYWORD_INDEX_PATH     = METRICS_DB_PATH.with_name("keyword-index.sqlite3")
AUTO_INDEX_MINUTES     = float(os.getenv("AUTO_INDEX_MINUTES", "15"))   # how often indexed projects are checked for changes; 0 = never

# The dashboard's request list shows the first 200 characters of each question.
METRICS_STORE_TASK_TEXT = os.getenv("METRICS_STORE_TASK_TEXT", "true").strip().lower() not in {"0", "false", "no", "off"}
METRICS_RETENTION_DAYS = int(os.getenv("METRICS_RETENTION_DAYS", "90"))   # 0 = keep forever

STATS_HOST                 = os.getenv("STATS_HOST", "127.0.0.1")
STATS_PORT                 = int(os.getenv("STATS_PORT", "9333"))
STATS_POLL_INTERVAL_S      = float(os.getenv("STATS_POLL_INTERVAL_S", "60"))    # /healthcheck + MCP reachability
STATS_DEEP_POLL_INTERVAL_S = float(os.getenv("STATS_DEEP_POLL_INTERVAL_S", "900"))  # full /health (embeds + vector probe)
STATS_REST_URL             = os.getenv("STATS_REST_URL", "http://127.0.0.1:8088").rstrip("/")
STATS_MCP_URL              = os.getenv("STATS_MCP_URL", "http://127.0.0.1:8089/mcp").rstrip("/")
# Optional: US dollars per million input tokens of the model that calls this engine.
# The dashboard shows savings in dollars only when this is set.
STATS_INPUT_PRICE_PER_M    = float(os.getenv("STATS_INPUT_PRICE_PER_M") or 0)
# Size limit of the Supabase plan, for the dashboard's warning. The free plan allows 500 MB
# for a whole organization; 0 turns the warning off.
SUPABASE_DB_LIMIT_MB       = float(os.getenv("SUPABASE_DB_LIMIT_MB") or 500)
# Password for the dashboard (any user name). Required when STATS_HOST is not this machine.
STATS_PASSWORD             = os.getenv("STATS_PASSWORD", "")
STATS_LOG_DIR              = Path(_clean_env_path(os.getenv("STATS_LOG_DIR", "~/Library/Logs"))).expanduser()

# ── Skip / filter rules ────────────────────────────────────────────────────────
SKIP_DIRS: set[str] = {
    "node_modules", ".next", ".git", "dist", "build",
    "coverage", ".turbo", ".vercel", ".netlify",
    "__pycache__", ".cache", ".pytest_cache",
    "venv", ".venv", ".mypy_cache", ".tsbuildinfo",
    # Installed packages, whatever the virtualenv is named (.mcp-venv, env, ...)
    "site-packages", "dist-packages", ".tox", ".nox", ".ruff_cache",
}

# Files that hold secrets: never listed, searched, indexed or read. Patterns for the lower-case
# file name (repo_reader.is_secret_name). Precise on purpose: credentials.py is code.
NEVER_INDEX_FILES: tuple[str, ...] = (
    ".env", ".env.*", "*.env", ".envrc", ".dev.vars",
    "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore",
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
    "credentials.json", "credentials.y*ml", "credentials.toml", "secrets.json", "secrets.y*ml", "secrets.toml",
    "client_secret*.json", "service-account*.json", "service_account*.json", "application_default_credentials.json",
    ".npmrc", ".netrc", ".pypirc", ".pgpass", ".git-credentials", ".htpasswd",
)
# Except a file that only shows the format, such as .env.example or credentials.sample.json.
EXAMPLE_FILE_WORDS: frozenset[str] = frozenset({"example", "sample", "template"})

CODE_EXTENSIONS: set[str] = {
    ".ts", ".tsx", ".js", ".jsx",
    ".py", ".go", ".rs",
    ".json", ".yaml", ".yml", ".toml",
    ".sql", ".sh", ".md",
    ".css", ".scss",
}

# ── Chunking defaults ──────────────────────────────────────────────────────────
DEFAULT_CHUNK_SIZE    = int(os.getenv("DEFAULT_CHUNK_SIZE", "500"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("DEFAULT_CHUNK_OVERLAP", "50"))
