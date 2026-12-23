#!/usr/bin/env python3
"""Fixed latency + correctness probe for the context engine.

The codebase equivalent of the "Why is the sky blue?" smoke test: the same
small asks every run, so results stay comparable across model and timeout
changes.

Stages
  raw    "Why is the sky blue?" sent straight to Ollama, once per generation model
  sync   /summarize /find /scan /context /diff-summary against one fixed file
  agent  one /agents/run question with a known answer (the provider map in
         context-engine/app/inference/factory.py); --agent-suite adds four
         more: discovery with no file named, a cross-file setting lookup, a
         fact deep in a large file, and a negative question

Usage
  python3 scripts/bench-inference.py                  # all stages
  python3 scripts/bench-inference.py --skip-agent     # raw + sync only
  python3 scripts/bench-inference.py --repeat 3       # repeat raw + sync probes
  python3 scripts/bench-inference.py --skip-raw --skip-sync --agent-suite
  python3 scripts/bench-inference.py --json out.json  # also write raw results

Compare the reported seconds against the Timeouts section of .env.example.
Calls the running service only; endpoints still write their normal artifacts.
Exit code is 0 when every probe passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

TARGET_DIR = "ryemyster/context-manager/context-engine/app/inference"
TARGET_FILE = f"{TARGET_DIR}/factory.py"

SKY_PROMPT = "Why is the sky blue?"

_REPO = "Read-only investigation for ryemyster/context-manager."
# name -> (task, terms that must all appear in a correct answer, case-insensitive).
# Facts come from this repository; update them if the code they cite changes.
AGENT_TASKS = {
    "canonical": (
        f"{_REPO} In context-engine/app/inference/factory.py, which provider names "
        "does create_provider() map to OllamaProvider, which map to "
        "OpenAICompatibleProvider, and what happens for an unknown provider name? "
        "Cite the file and line numbers.",
        ["ollama", "openai_compatible", "vllm", "openrouter", "valueerror"],
    ),
    "discovery": (
        f"{_REPO} Which function in context-engine/app is the path traversal guard "
        "that every file read must go through, and which file defines it?",
        ["safe_resolve", "repo_reader"],
    ),
    "cross-file": (
        f"{_REPO} Which environment variable sets how long the MCP adapter "
        "(context-engine/mcp_server.py) waits for an /agents/run job to finish, and "
        "what is its default value in seconds?",
        ["CONTEXT_ENGINE_MCP_RUN_TIMEOUT", "900"],
    ),
    "large-file": (
        f"{_REPO} In context-engine/app/agent_runner.py, what keys does the dict "
        "returned by _evidence_coverage() contain?",
        ["required_paths", "inspected_paths", "missing_paths", "complete"],
    ),
    "negative": (
        f"{_REPO} Does create_provider() in context-engine/app/inference/factory.py "
        "support a provider named 'anthropic'? What happens if that name is configured?",
        ["valueerror"],
    ),
}

DIFF_FIXTURE = """\
diff --git a/context-engine/app/inference/providers/ollama.py b/context-engine/app/inference/providers/ollama.py
--- a/context-engine/app/inference/providers/ollama.py
+++ b/context-engine/app/inference/providers/ollama.py
@@ -30,6 +30,7 @@ class OllamaProvider:
         payload = {
             "model": request.model,
             "prompt": request.prompt,
             "stream": False,
+            "think": False,
             "options": {
                 "temperature": request.temperature,
                 "num_predict": request.max_tokens,
"""


def http(method: str, url: str, body: dict | None, timeout: float, api_key: str = ""):
    """Return (status, parsed_json_or_text, seconds, error)."""
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode()
            status = resp.status
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace"), time.monotonic() - started, f"HTTP {exc.code}"
    except Exception as exc:  # timeout, connection refused, ...
        return None, None, time.monotonic() - started, f"{type(exc).__name__}: {exc}"
    secs = time.monotonic() - started
    try:
        return status, json.loads(raw), secs, None
    except ValueError:
        return status, raw, secs, None


# ── checks: (passed, note) ─────────────────────────────────────────────────────

def check_summarize(d: dict) -> tuple[bool, str]:
    purpose = str(d.get("purpose", "")).strip()
    if not purpose:
        return False, "empty purpose"
    if purpose.startswith("{"):
        return False, "model JSON did not parse (raw JSON in purpose)"
    if not (d.get("risks") or d.get("architectural_notes")):
        return False, "parsed, but risks and notes are empty"
    return True, "parsed JSON"


def check_contains_target(d) -> tuple[bool, str]:
    found = "factory.py" in json.dumps(d)
    return found, "found factory.py" if found else "factory.py not in response"


def check_ok(_d) -> tuple[bool, str]:
    return True, "200"


def check_diff(d: dict) -> tuple[bool, str]:
    if d.get("model_error"):
        return False, "model_error"
    if not str(d.get("summary", "")).strip():
        return False, "empty summary (model JSON did not parse?)"
    return True, "summary present"


SYNC_PROBES = [
    ("summarize", "/summarize", {"file": TARGET_FILE}, check_summarize),
    ("find", "/find", {"query": "create_provider", "path": TARGET_DIR}, check_contains_target),
    ("scan", "/scan", {"path": TARGET_DIR}, check_ok),
    (
        "context",
        "/context",
        {
            "task": "Explain how inference providers are constructed",
            "paths": [TARGET_DIR],
            "focus": ["create_provider", "provider"],
        },
        check_contains_target,
    ),
    ("diff-summary", "/diff-summary", {"diff": DIFF_FIXTURE}, check_diff),
]


def run_raw(ollama: str, models: list[str], timeout: float, num_ctx: int | None) -> list[dict]:
    rows = []
    for model in models:
        options = {"num_predict": 256, "temperature": 0}
        if num_ctx:
            # Same context as the engine: a different num_ctx makes Ollama
            # reload the model (~30s), and the reload can land smaller.
            options["num_ctx"] = num_ctx
        body = {
            "model": model,
            "prompt": SKY_PROMPT,
            "stream": False,
            "think": False,
            "options": options,
        }
        status, d, secs, err = http("POST", f"{ollama}/api/generate", body, timeout)
        row = {"stage": "raw", "probe": model, "secs": round(secs, 1)}
        if err or not isinstance(d, dict):
            row.update(passed=False, note=err or "bad response")
        else:
            eval_s = (d.get("eval_duration") or 0) / 1e9
            tokens = d.get("eval_count") or 0
            row.update(
                passed=bool(d.get("response", "").strip()),
                load_s=round((d.get("load_duration") or 0) / 1e9, 1),
                tokens=tokens,
                tok_per_s=round(tokens / eval_s, 1) if eval_s else None,
                note=f"load {(d.get('load_duration') or 0) / 1e9:.1f}s, "
                f"{tokens} tok @ {tokens / eval_s if eval_s else 0:.1f} tok/s",
            )
        rows.append(row)
        print_row(row)
    return rows


def run_sync(base: str, timeout: float, api_key: str) -> list[dict]:
    rows = []
    for name, path, body, check in SYNC_PROBES:
        status, d, secs, err = http("POST", f"{base}{path}", body, timeout, api_key)
        row = {"stage": "sync", "probe": name, "secs": round(secs, 1)}
        if err:
            row.update(passed=False, note=err)
        else:
            passed, note = check(d)
            row.update(passed=passed, note=note)
        rows.append(row)
        print_row(row)
    return rows


def run_agent(base: str, name: str, max_iterations: int, timeout: float, api_key: str) -> dict:
    task, expected = AGENT_TASKS[name]
    body = {"task": task, "max_iterations": max_iterations}
    started = time.monotonic()
    status, d, _secs, err = http("POST", f"{base}/agents/run", body, 30, api_key)
    row = {"stage": "agent", "probe": f"{name} (max_iter={max_iterations})"}
    run_id = d.get("run_id") if isinstance(d, dict) else None
    if err or not run_id:
        row.update(secs=0.0, passed=False, note=err or f"no run_id in {str(d)[:120]}")
        print_row(row)
        return row

    result: dict = {}
    while time.monotonic() - started < timeout:
        _s, result, _t, perr = http("GET", f"{base}/agents/run/status/{run_id}", None, 30, api_key)
        if not perr and isinstance(result, dict) and result.get("status") not in ("queued", "running"):
            break
        time.sleep(2)
    secs = time.monotonic() - started

    if not isinstance(result, dict) or result.get("status") in (None, "queued", "running"):
        row.update(secs=round(secs, 1), passed=False, run_id=run_id,
                   note=f"still running after {timeout:.0f}s (bench cap)")
        print_row(row)
        return row

    answer = str(result.get("final_answer", "")).lower()
    hits = [term for term in expected if term.lower() in answer]
    verified = (result.get("verification") or {}).get("passed")
    passed = len(hits) == len(expected) and verified is True
    # Unverified runs return a partial-evidence dump, not the model's conclusion,
    # so term hits there only show the right file was read.
    answer_kind = "answer" if verified is True else "evidence dump"
    row.update(
        secs=round(secs, 1),
        passed=passed,
        run_id=run_id,
        status=result.get("status"),
        stopped_reason=result.get("stopped_reason"),
        iterations=result.get("iterations"),
        verified=verified,
        expected_hits=f"{len(hits)}/{len(expected)}",
        note=(
            f"status={result.get('status')} stopped={result.get('stopped_reason')} "
            f"iters={result.get('iterations')} verified={verified} "
            f"terms in {answer_kind} {len(hits)}/{len(expected)}"
        ),
    )
    print_row(row)
    return row


def warn_if_context_reduced(base: str, api_key: str) -> None:
    _s, health, _t, err = http("GET", f"{base}/health", None, 60, api_key)
    if err or not isinstance(health, dict):
        return
    num_ctx, loaded = health.get("num_ctx"), health.get("loaded_context")
    if num_ctx and loaded and loaded < num_ctx:
        print(f"warning: Ollama loaded a {loaded}-token context; the engine asks for {num_ctx}. "
              "Long agent prompts will be trimmed to fit. Free memory, or set OLLAMA_NUM_CTX "
              "to a size that fits (see .env.example).")


def print_row(row: dict) -> None:
    mark = "PASS" if row.get("passed") else "FAIL"
    print(f"  {row['stage']:<6} {row['probe']:<32} {row.get('secs', 0):>8.1f}s  {mark}  {row.get('note', '')}",
          flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="http://localhost:8088", help="REST base URL")
    parser.add_argument("--ollama", default="", help="Ollama URL (default: ollama_host from /health)")
    parser.add_argument("--api-key", default=os.environ.get("CONTEXT_ENGINE_API_KEY", ""))
    parser.add_argument("--repeat", type=int, default=1, help="repeat raw + sync probes N times")
    parser.add_argument("--max-iterations", type=int, default=10, help="agent max_iterations (MCP default is 10)")
    parser.add_argument("--request-timeout", type=float, default=900, help="bench cap per sync call (s)")
    parser.add_argument("--agent-timeout", type=float, default=3600, help="bench cap for the agent run (s)")
    parser.add_argument("--skip-raw", action="store_true")
    parser.add_argument("--skip-sync", action="store_true")
    parser.add_argument("--skip-agent", action="store_true")
    parser.add_argument("--agent-suite", action="store_true",
                        help="run every agent task, not just the canonical one")
    parser.add_argument("--json", default="", help="write results to this path")
    args = parser.parse_args()

    status, health, _secs, err = http("GET", f"{args.base}/health", None, 60, args.api_key)
    if err or not isinstance(health, dict):
        print(f"context engine not reachable at {args.base}: {err}", file=sys.stderr)
        return 1
    roles = {
        "fast": health.get("code_model"),
        "reasoning": health.get("reason_model"),
        "agent": health.get("agent_model"),
        "embedding": health.get("embed_model"),
    }
    print("models: " + ", ".join(f"{k}={v}" for k, v in roles.items()))
    ollama = (args.ollama or health.get("ollama_host") or "http://localhost:11434").rstrip("/")
    generation_models = list(dict.fromkeys(m for k, m in roles.items() if m and k != "embedding"))

    rows: list[dict] = []
    for i in range(args.repeat):
        if args.repeat > 1:
            print(f"── pass {i + 1}/{args.repeat}")
        if not args.skip_raw:
            rows += run_raw(ollama, generation_models, args.request_timeout, health.get("num_ctx"))
            if i == 0:
                # Checked after the raw probe has loaded the model with the
                # engine's num_ctx: before it, another client's load shows.
                warn_if_context_reduced(args.base, args.api_key)
        if not args.skip_sync:
            rows += run_sync(args.base, args.request_timeout, args.api_key)
    if not args.skip_agent:
        for name in (AGENT_TASKS if args.agent_suite else ["canonical"]):
            rows.append(run_agent(args.base, name, args.max_iterations, args.agent_timeout, args.api_key))

    failed = [r for r in rows if not r.get("passed")]
    print(f"\n{len(rows) - len(failed)}/{len(rows)} probes passed")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"models": roles, "rows": rows, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, fh, indent=2)
        print(f"results written to {args.json}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
