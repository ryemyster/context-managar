# Context Engine MCP Integration

Context Engine's MCP server is a persistent Streamable HTTP service over the
existing REST API.
The Context Engine Agent remains the junior engineer and retains planning,
repository exploration, memory search, verification, repair passes, and evidence
collection.

```text
Claude / Codex / GPT
        |
        v
context-engine MCP tools
        |
        v
existing REST endpoints
        |
        v
existing Context Engine Agent and repository tools
```

## Project Structure

```text
context-engine/
  mcp_server.py                 # shared REST mapping and polling only
  mcp_http_server.py            # Streamable HTTP transport on :8089/mcp
  requirements-mcp.txt          # isolated MCP runtime dependencies
  app/
    main.py                     # REST endpoints and live /setup guide
    agent_runner.py             # existing junior agent loop
    tool_registry.py            # existing internal repository tools
tests/
  test_mcp_server.py            # adapter schemas, routing, polling, and errors
  test_mcp_http_server.py       # persistent transport configuration and tools
config/
  claude-code.mcp.json.example
  codex.config.toml.example
docs/
  mcp-integration.md
```

## Tool Selection

Primary tools:

| Tool | REST workflow | Use |
|---|---|---|
| `investigate_codebase` | `POST /agents/run`, then status polling | Default for repository investigation |
| `load_context` | `POST /context` | Bounded pre-task context |
| `review_diff` | `POST /diff-summary` | Risk review after edits; send the whole diff, it is reviewed in parts |
| `audit_issue` | Issue-auditor start, then status polling | Evidence-based issue audit |
| `store_context_note` | `POST /store-context-note` | Durable curated plans, decisions, and triage notes |
| `manage_notes` | `POST /notes` | List, open, replace, archive or restore saved notes |
| `close_runs` | `POST /agents/run/close` | Keep, forget or mark wrong the runs a session made |

Advanced direct tools:

| Tool | REST endpoint |
|---|---|
| `scan_directory` | `POST /scan` |
| `find_in_code` | `POST /find` |
| `summarize_file` | `POST /summarize` |
| `dependency_analysis` | `POST /dependencies` |
| `route_analysis` | `POST /routes` |
| `draft_file` | `POST /draft` |
| `scaffold_files` | `POST /scaffold` |
| `vector_search` | `POST /vector-search` |

Prefer `investigate_codebase` over manually chaining advanced tools. Advanced
tools are for bounded primitive retrieval when the caller already knows the
single operation it needs.

Pick the tool by the job:

- **Exact name, text or file:** your own search (`rg`, `find`, `ls`), or
  `find_in_code` if you have no shell.
- **Comparing lists, counting, or finding everything missing or unused:** a script.
- **How one function, file or behavior works:** `investigate_codebase`.

Ask one narrow question per `investigate_codebase` call: one function, file or
behavior, with its path when known. Split a multi-part question into separate
calls and send them one at a time, because runs share one local model. Check each
answer against the cited source before relying on it. Treat an answer marked
`[NOT VERIFIED` as a lead, not a fact.

When your work is finished, call `close_runs` with the run ids you made
(`agents-run-...`): **keep** if later sessions need it, **done** if not, **wrong** if
the answer was wrong. Done and wrong runs are deleted from shared memory.

If one of the first two kinds is sent to `investigate_codebase` anyway, the engine
answers two of them by script, without the model: which names in a document are
missing from a folder (give both paths), and where one exact name is used.

Every client receives this rule in the server instructions and in the
`investigate_codebase` description; REST callers get it from `/setup`. The text
lives in `DELEGATION_RULE` in `app/templates/usage_guide.py`.

Discovery endpoints are reference-first by default. `/scan`, `/find`,
`/routes`, `/dependencies`, and `/vector-search` default to `detail="summary"`
and return compact references plus `metadata` (`result_count`,
`payload_bytes`, `estimated_tokens`, `truncated`, `detail_level`). Use
`mode="context_safe"` for the smallest Claude-safe payload, `detail="standard"`
for richer summaries, and `detail="full"` only for legacy inline payloads.
Use the two-call fallback for thin discovery results: call with
`mode="context_safe"` first, then make one re-call without the mode flag when
the result has too few hits, low-content summaries, or insufficient evidence to
narrow the next read. Fetch file content deliberately with `POST /read`.

The Streamable HTTP MCP tools expose the same discovery controls: `detail`,
`mode`, `max_results`, and `max_chars` where applicable.

## Claude Code

Install or restart the service:

```bash
bash scripts/install-mcp.sh
```

Register its URL with a tool timeout (milliseconds) longer than
`CONTEXT_ENGINE_MCP_RUN_TIMEOUT`. Without one, `investigate_codebase` calls were
observed to fail at about 60 seconds while the agent was still working:

```bash
claude mcp add-json --scope user context-engine \
  '{"type":"http","url":"http://127.0.0.1:8089/mcp","timeout":1500000}'
```

Claude Code moves MCP calls that run longer than two minutes to a background
task, so a long timeout does not block the session.

For project-scoped configuration, adapt
[`config/claude-code.mcp.json.example`](../config/claude-code.mcp.json.example)
as `.mcp.json`.

Verify:

```bash
claude mcp get context-engine
```

## Codex

```bash
codex mcp add context-engine --url http://127.0.0.1:8089/mcp
```

Then set `tool_timeout_sec` under `[mcp_servers.context-engine]` in
`~/.codex/config.toml` to a value longer than `CONTEXT_ENGINE_MCP_RUN_TIMEOUT`
(for example `tool_timeout_sec = 1500`).

Alternatively, adapt
[`config/codex.config.toml.example`](../config/codex.config.toml.example) into
`~/.codex/config.toml` or the trusted project's `.codex/config.toml`.

Verify:

```bash
codex mcp get context-engine
```

## Environment

The MCP launchd service accepts the variables below. `scripts/install-mcp.sh`
reads `CONTEXT_ENGINE_MCP_*` from the repository `.env` (a value exported in the
shell overrides it); re-run the installer after changing them. See the Timeouts
section of `.env.example` for how these limits must nest with the agent and
client timeouts.

| Variable | Default | Purpose |
|---|---|---|
| `CONTEXT_ENGINE_URL` | `http://localhost:8088` | Existing REST service |
| `CONTEXT_ENGINE_API_KEY` | empty | Adapter supports sending it as `X-API-Key`; current launchd installer does not persist it |
| `CONTEXT_ENGINE_MCP_HOST` | `127.0.0.1` | MCP bind address |
| `CONTEXT_ENGINE_MCP_PORT` | `8089` | MCP service port |
| `CONTEXT_ENGINE_MCP_REQUEST_TIMEOUT` | `120` | Individual REST request timeout in seconds |
| `CONTEXT_ENGINE_MCP_RUN_TIMEOUT` | `900` | Agent or issue-audit polling deadline, and the limit for `review_diff` |
| `CONTEXT_ENGINE_MCP_POLL_INTERVAL` | `3` | Poll interval in seconds |
| `OUTPUT_DIR` | `~/Library/Application Support/context-store/artifacts` | Artifact store used for MCP summary/reference records |
| `MCP_INLINE_LIMIT` | `1000` | Serialized payload byte limit before `mode="auto"` returns an artifact reference |

`mcp_server.py` reads `CONTEXT_ENGINE_API_KEY` and forwards it correctly.
However, `scripts/install-mcp.sh` currently omits that variable from the
generated launchd plist. The persistent MCP service therefore cannot call an
authenticated REST service until the installer is updated or the plist is
modified explicitly. The default MCP bind address remains loopback-only.

## Client Timeouts

Calls stream: the server answers at once and sends `notifications/progress` every
15 seconds until the result is ready, so clients that watch for progress do not
drop a long investigation. Still set a client `timeout` above
`CONTEXT_ENGINE_MCP_RUN_TIMEOUT` (see `config/claude-code.mcp.json.example`).

If Claude Code times out after 60 seconds, look for a second `context-engine`
entry without a `timeout`. A project-scoped `.mcp.json`, including one in a parent
folder such as `~/.mcp.json`, overrides the user-scoped entry.
`claude mcp get context-engine` shows which one is in use.

## Response Modes

MCP is a control plane. REST endpoints still return their existing payloads, but
large MCP tool responses default to artifact references so they do not expand the
active LLM conversation.

| Mode | Behavior |
|---|---|
| `auto` | Default. Return inline for small responses; write and return an artifact reference when a large-result payload exceeds `MCP_INLINE_LIMIT`. |
| `summary` | Always write the full payload to an MCP artifact record and return `artifact_id`, `artifact_path`, `artifact_type`, `summary`, `token_estimate`, and metadata. |
| `inline` | Preserve the old behavior and return the full REST payload directly. |

For `investigate_codebase`, the reference `summary` starts with the run status
and tool-call count, followed by the agent's answer with its line breaks intact
(up to `MCP_INLINE_LIMIT` characters). Longer answers end with a truncation
marker; the full run is at `artifact_path`.

## Example Calls

```text
investigate_codebase(
  task="In ryemyster/context-manager/context-engine/app/middleware.py, which paths skip the API key check?"
)
```

```text
load_context(
  task="Prepare to add MCP authentication forwarding",
  paths=["ryemyster/context-manager/context-engine"],
  focus=["CONTEXT_ENGINE_API_KEY", "_AuthMiddleware", "mcp_server"]
)
```

```text
review_diff(diff="<raw git diff>")
```

```text
audit_issue(
  task="Determine whether issue 42 is implemented",
  repo="ryemyster/context-manager",
  paths=["context-engine", "tests"],
  focus=["42", "acceptance criteria"]
)
```

## Curl Migration

| Previous REST sequence | MCP replacement |
|---|---|
| Start `/agents/run`, extract `run_id`, poll status | One `investigate_codebase` call |
| `POST /context` | `load_context` |
| `POST /diff-summary` | `review_diff` |
| Start issue auditor and poll status | One `audit_issue` call |

REST clients and endpoint contracts remain supported. Shell scripts are retained
for compatibility, diagnostics, and automation outside MCP hosts.
