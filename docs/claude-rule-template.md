# Context Engine Agent Rule

Use this block in a project's `CLAUDE.md`, `AGENTS.md`, or equivalent durable
agent instructions after registering the `context-engine` MCP server.

```markdown
## Context Engine

A junior engineer is available through the `context-engine` MCP server.

For non-trivial repository investigations, call `investigate_codebase` and give
it exact owner/repo-relative paths and focus symbols. Let the existing Context
Engine Agent plan, search memory, scan, grep, read, verify, and repair its
answer.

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

Use `load_context` for a bounded pre-task context bundle, `review_diff` after
editing, `audit_issue` for evidence-based issue investigation, and
`store_context_note` for explicit curated note storage.

Treat `scan_directory`, `find_in_code`, `summarize_file`,
`dependency_analysis`, `route_analysis`, `draft_file`, `scaffold_files`, and
`vector_search` as advanced direct tools. Do not manually orchestrate them when
`investigate_codebase` can own the investigation.
Discovery results are references first. Read only the specific files needed for
the task after reviewing returned paths and summaries. For advanced direct
discovery, use `mode=context_safe` first; if the result is thin, has too few
hits, or lacks enough content to choose the next read, make one re-call without
the mode flag before escalating to broader reading.

Context Engine never writes to the repository. It may persist explicit curated
notes through `store_context_note`. Verify cited source files before acting.
The senior engineer owns architecture, security decisions, code edits, and
final conclusions.

If Context Engine is unavailable, continue without it.
```

Example delegation. Ask about uncovered routes or tests in separate calls:

```text
investigate_codebase(
  task="In owner/repo/src/auth/middleware.ts, which routes does AuthMiddleware skip?"
)
```

The live usage and repository integration playbook is available from
`GET http://localhost:8088/setup`.
