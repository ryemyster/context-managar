# Integrating Context Engine With Claude Code

Context Engine is the junior engineer. Claude plans, reviews evidence, makes
architecture decisions, and owns every repository write.

The preferred transport is MCP. REST remains available for scripts,
compatibility, and troubleshooting.

## Prerequisites

```bash
curl -sf http://localhost:8088/healthcheck
```

If the service is not running:

```bash
launchctl load ~/Library/LaunchAgents/life.ascendvent.context-manager.plist
```

## Install

```bash
bash scripts/install-mcp.sh
claude mcp add --scope user --transport http \
  context-engine http://127.0.0.1:8089/mcp
```

Verify:

```bash
claude mcp get context-engine
```

For project configuration, adapt
[`../config/claude-code.mcp.json.example`](../config/claude-code.mcp.json.example)
as `.mcp.json`.

## Primary Workflow

Use `investigate_codebase` for repository questions:

```text
investigate_codebase(
  task="In ryemyster/context-manager/context-engine/app/middleware.py, which paths skip the API key check?"
)
```

The adapter calls `POST /agents/run`, polls
`GET /agents/run/status/{run_id}`, and returns the completed response. Claude
does not need to orchestrate scans, greps, reads, or polling.

Check:

- `tool_calls_made` for the evidence trail
- `plan_state` for the junior's plan
- `verification.passed` and `verification.unsupported_claims`
- `final_answer` for the conclusion

Verify cited source files before implementing or making issue decisions.

## Other Tools

| Tool | Use |
|---|---|
| `load_context` | Bounded context bundle before implementation |
| `review_diff` | Risks and test recommendations after editing |
| `audit_issue` | Evidence-based issue audit |
| `store_context_note` | Durable curated plans, decisions, and triage notes |

Advanced tools are `scan_directory`, `find_in_code`, `summarize_file`,
`dependency_analysis`, `route_analysis`, `draft_file`, `scaffold_files`, and
`vector_search`. Use them only for a single bounded operation. Do not manually
chain them when `investigate_codebase` can own the investigation.

Discovery tools return compact references by default. Treat their output as an
index: inspect `path` and `summary`, then fetch exact source content only when
needed with `/read` or an explicit full-detail tool call. For advanced direct
discovery, use `mode=context_safe` first; if the result is thin, has too few
hits, or lacks enough content to choose the next read, make one re-call without
the mode flag before escalating to broader reading.

## Project Rule

Add this to `CLAUDE.md` or `.claude/rules/context-engine.md`:

```markdown
## Context Engine

Use the `context-engine` MCP server for non-trivial repository work.
Prefer `investigate_codebase` for repository investigation; do not manually
orchestrate advanced retrieval tools when delegation fits.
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
Use `load_context` for bounded pre-task context and `review_diff` after edits.
For advanced direct discovery, use `mode=context_safe` first; if results are
thin, make one re-call without the mode flag before broadening reads.
Context Engine never writes to the repository. It may persist explicit curated
notes through `store_context_note`. Verify its evidence and own all file writes
and decisions. If the service is unavailable, continue without it.
```

## Authentication And Remote REST

The persistent MCP launchd service reads:

```text
CONTEXT_ENGINE_URL=http://localhost:8088
CONTEXT_ENGINE_PUBLIC_BASE_URL=https://context.example.com
CONTEXT_ENGINE_PUBLIC_MCP_URL=https://context.example.com/mcp
CONTEXT_ENGINE_API_KEY=<optional secret>
CONTEXT_ENGINE_MCP_HOST=127.0.0.1
CONTEXT_ENGINE_MCP_PORT=8089
```

Set these before running `scripts/install-mcp.sh` when overriding defaults. The
REST API key is forwarded as `X-API-Key`.

`GET /setup` prefers `CONTEXT_ENGINE_PUBLIC_BASE_URL` and
`CONTEXT_ENGINE_PUBLIC_MCP_URL` when present. Set them for remote or cloud
deployments so generated agent bootstrap commands reference the public endpoint
rather than the local launchd defaults.

The adapter implements this forwarding, but `scripts/install-mcp.sh` currently
does not persist `CONTEXT_ENGINE_API_KEY` in the generated launchd plist. An
authenticated remote REST deployment requires updating that plist or installer
before the persistent MCP service will work.

## REST Compatibility

Existing REST clients remain unchanged:

```bash
curl -s -X POST http://localhost:8088/agents/run \
  -H "Content-Type: application/json" \
  -d '{"task":"Investigate authentication coverage"}'
```

Use REST for shell automation, diagnostics, or clients without MCP. Fetch
`GET /setup` for the agent usage and repository integration playbook.
