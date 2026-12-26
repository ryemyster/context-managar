"""
markdown_writer.py — all markdown output formatting.

Every output file includes:
- timestamp
- scope
- source paths
- summary
- risks
- files Claude must verify
- suggested next prompts

Keep output concise — Claude reads this to orient, then verifies source.
"""

import time
from datetime import datetime, timezone
from pathlib import Path
from . import config, request_log
from .inference import inference


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def write(filename: str, content: str) -> str:
    """Write content to OUTPUT_DIR/filename, then evict oldest files if over size limit."""
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = config.OUTPUT_DIR / filename
    out.write_text(content, encoding="utf-8")
    _evict_if_needed()
    entry = request_log.current()
    if entry:
        entry.artifact = filename
    return str(out)


def _evictable_files() -> list[Path]:
    """Artifact files that may be deleted to stay under the size limit.

    Never the event log, curated context notes, or records of unfinished runs
    (written in the last day; a finished run's record is rewritten at the end).
    """
    files = [f for f in config.OUTPUT_DIR.iterdir() if f.is_file() and f.name != "events.jsonl"]
    recent = time.time() - 86400
    for folder in ("records", "markdown"):
        directory = config.OUTPUT_DIR / folder
        if directory.is_dir():
            files.extend(
                f for f in directory.iterdir()
                if f.is_file()
                and not f.name.startswith("context_note-")
                and f.stat().st_mtime < recent
            )
    return files


def _evict_if_needed() -> None:
    """Delete the oldest artifact files until OUTPUT_DIR is under ARTIFACTS_MAX_MB."""
    if config.ARTIFACTS_MAX_MB <= 0:
        return
    limit = config.ARTIFACTS_MAX_MB * 1024 * 1024
    total = sum(f.stat().st_size for f in config.OUTPUT_DIR.rglob("*") if f.is_file())
    if total <= limit:
        return
    for f in sorted(_evictable_files(), key=lambda f: f.stat().st_mtime):
        if total <= limit:
            break
        total -= f.stat().st_size
        f.unlink(missing_ok=True)


def _list(items: list[str], prefix: str = "-") -> str:
    if not items:
        return "_none_"
    return "\n".join(f"{prefix} {i}" for i in items)


def write_scan(
    path: str,
    files: list[str],
    summary: str,
    patterns: list[str],
    dependencies: list[str],
) -> str:
    slug = path.replace("/", "-").strip("-") or "root"
    content = f"""# Scan: `{path or "/"}`
_Generated: {ts()} — Model: {inference.settings.fast_model}_

## Summary
{summary}

## Files ({len(files)} total)
{_list(files[:60])}

## Patterns Observed
{_list(patterns)}

## External Dependencies
{_list(dependencies[:40])}

---
**Claude: verify actual source files before editing. This is a context summary only.**
"""
    return write(f"scan-{slug}.md", content)


def write_find(
    query: str,
    path: str,
    matches: list[dict],
    synthesis: str,
) -> str:
    import re
    slug = re.sub(r"[^a-z0-9]+", "-", query.lower())[:40]
    match_lines = "\n".join(
        f"- `{m['path']}` line {m['line_no']}: `{m['line'][:100]}`"
        for m in matches[:20]
    )
    content = f"""# Find: `{query}`
_Generated: {ts()} — Scope: `{path}`_

## Synthesis
{synthesis}

## Matches ({len(matches)} files)
{match_lines or "_no matches_"}

---
**Suggested next:** `/summarize` on the most relevant file above.
"""
    return write(f"find-{slug}.md", content)


def write_routes(routes_data: dict, analysis: str) -> str:
    api = routes_data.get("api_routes", [])
    pages = routes_data.get("page_routes", [])
    actions = routes_data.get("server_actions", [])
    mw = routes_data.get("middleware", [])
    auth = routes_data.get("auth_paths", [])

    api_lines = "\n".join(
        f"- `{r['path']}` [{', '.join(r['methods']) or 'unknown'}]"
        for r in api
    ) or "_none_"

    mw_lines = "\n".join(
        f"- `{m['path']}` → matchers: {', '.join(m['matchers']) or 'none'}"
        for m in mw
    ) or "_none_"

    content = f"""# Routes Map
_Generated: {ts()}_

## API Routes ({len(api)})
{api_lines}

## Page Routes ({len(pages)})
{_list([r for r in pages[:30]])}

## Server Actions ({len(actions)})
{_list(actions[:20])}

## Middleware ({len(mw)})
{mw_lines}

## Auth Paths ({len(auth)})
{_list(auth[:20])}

## Route Analysis
{analysis}

---
**Suggested next:** `/context` with focus on auth or specific feature area.
"""
    return write("routes.md", content)


def write_dependencies(path: str, dep_data: dict) -> str:
    slug = path.replace("/", "-").strip("-") or "root"
    graph = dep_data.get("graph", {})
    graph_lines = []
    for f, imports in list(graph.items())[:30]:
        if imports:
            graph_lines.append(f"- `{f}` → {', '.join(f'`{i}`' for i in imports[:5])}")

    content = f"""# Dependencies: `{path or "/"}`
_Generated: {ts()}_

## External Packages ({len(dep_data.get('external', []))})
{_list(dep_data.get('external', [])[:50])}

## Internal Imports ({len(dep_data.get('internal', []))})
{_list(dep_data.get('internal', [])[:50])}

## Package.json Declared Deps
{_list(dep_data.get('package_json_deps', [])[:50])}

## Import Graph (sample)
{chr(10).join(graph_lines) or "_none_"}

---
**Claude: cross-reference external packages against package.json for undeclared dependencies.**
"""
    return write(f"dependencies-{slug}.md", content)


def write_summary(
    file: str,
    purpose: str,
    dependencies: list[str],
    risks: list[str],
    arch_notes: list[str],
) -> str:
    slug = file.replace("/", "-").replace(".", "-")[:50]
    content = f"""# File Summary: `{file}`
_Generated: {ts()} — Model: {inference.settings.fast_model}_

## Purpose
{purpose}

## Dependencies
{_list(dependencies[:20])}

## Risks
{_list(risks)}

## Architectural Notes
{_list(arch_notes)}

---
**Claude: read the actual file at `{file}` before making changes.**
**Suggested next:** `/find` for any dependency or pattern identified above.
"""
    return write(f"summary-{slug}.md", content)


def write_context(
    task: str,
    files: list[str],
    summary: str,
    risks: list[str],
    suggested_files: list[str],
    vector_hits: list[dict],
    audit_table: list[dict] | None = None,
    warnings: list[str] | None = None,
    dropped_candidates: list[dict] | None = None,
) -> str:
    vh_lines = "\n".join(
        f"- `{h['path']}` (similarity: {h.get('similarity', 0):.2f})"
        for h in vector_hits[:8]
    ) or "_no vector hits_"
    audit_rows = audit_table or []
    audit_lines = "\n".join(
        "| {issue} | {status} | {evidence} | {missing} | {recommendation} |".format(
            issue=row.get("issue", ""),
            status=row.get("status", ""),
            evidence=", ".join(f"`{p}`" for p in row.get("evidence_files", [])[:5]) or "_none_",
            missing=", ".join(row.get("missing_evidence", [])[:5]) or "_none_",
            recommendation=row.get("recommendation", ""),
        )
        for row in audit_rows
        if isinstance(row, dict)
    )
    audit_section = ""
    if audit_rows:
        audit_section = f"""
## Issue Audit
| Issue | Status | Evidence Files | Missing Evidence | Recommendation |
|---|---|---|---|---|
{audit_lines}
"""

    warning_section = ""
    if warnings:
        warning_section = f"""
## Warnings
{_list(warnings)}
"""

    dropped_section = ""
    dropped = dropped_candidates or []
    if dropped:
        dropped_lines = [
            f"`{item.get('path', '')}` — {item.get('reason', '')}"
            for item in dropped[:20]
            if isinstance(item, dict)
        ]
        dropped_section = f"""
## Dropped Candidates
{_list(dropped_lines)}
"""

    content = f"""# Context Bundle
_Task: {task}_
_Generated: {ts()} — Model: {inference.settings.fast_model}_

## Summary
{summary}

## Relevant Files ({len(files)})
{_list(files[:30])}

## Vector Search Hits
{vh_lines}
{audit_section}
{warning_section}
{dropped_section}

## Risks
{_list(risks)}

## Files Claude Must Verify
{_list(suggested_files[:20])}

## Suggested Next Prompts
- "Read the files above and implement: {task}"
- "Review risks before editing"
- "Run `/diff-summary` after changes"

---
**This is scout context. Claude verifies source, makes all final decisions.**
"""
    return write("context-bundle.md", content)


def write_diff(
    summary: str,
    risks: list[str],
    files_touched: list[str],
    test_recs: list[str],
    diff_manifest: dict | None = None,
    risk_findings: list[dict] | None = None,
    not_reviewed: list[str] | None = None,
    document_check: dict | None = None,
) -> str:
    from hashlib import md5
    slug = md5(summary[:100].encode()).hexdigest()[:8]
    manifest = diff_manifest or {"file_count": len(files_touched)}
    classified = risk_findings or []
    risk_bucket_lines = [
        f"{item.get('category', 'unknown')}: {item.get('description', '')}"
        for item in classified
    ]
    content = f"""# Diff Summary
_Generated: {ts()} — Model: {inference.settings.reasoning_model}_

## Summary
{summary}

## Deterministic Diff Manifest
- Files touched: {manifest.get("file_count", len(files_touched))}
- Source files: {manifest.get("source_file_count", 0)}
- Test files: {manifest.get("test_file_count", 0)}
- Parts reviewed: {manifest.get("parts_reviewed", 0)} of {manifest.get("parts", 0)}

## Not Reviewed
{_list([*(not_reviewed or []), *manifest.get("generated_files_skipped", [])])}

## Names in Changed Documents That No Code File Has
{_list([f"{item['document']}:{item['line']}: {item['name']}" for item in (document_check or {}).get("names_not_found", [])])}

## Files Touched ({manifest.get("file_count", len(files_touched))})
{_list(files_touched)}

## Risks
{_list(risks)}

## Risk Classification
{_list(risk_bucket_lines)}

## Test Recommendations
{_list(test_recs)}

---
**Claude: review actual diff before final sign-off.**
"""
    return write(f"diff-{slug}.md", content)


def write_vector_results(query: str, matches: list[dict]) -> str:
    import re
    slug = re.sub(r"[^a-z0-9]+", "-", query.lower())[:40]
    lines = []
    for m in matches[:10]:
        sim = m.get("similarity")
        how = "matched by words" if sim is None else f"similarity: {sim:.2f}"
        lines.append(f"### `{m['path']}` ({how})\n```\n{m.get('chunk', '')[:300]}\n```")

    content = f"""# Vector Search: `{query}`
_Generated: {ts()}_

## Matches ({len(matches)})
{chr(10).join(lines) or "_no matches_"}

---
**Suggested next:** `/summarize` on the most relevant file.
"""
    return write(f"vector-{slug}.md", content)


def write_draft(file: str, task: str, mode: str, code: str) -> str:
    import re
    slug = re.sub(r"[^a-z0-9]+", "-", file.lower().replace("/", "-"))[:50]
    ext  = Path(file).suffix or ".txt"
    content = f"""# Draft: `{file}`
_Task: {task}_
_Generated: {ts()} — Mode: {mode} — Model: {inference.settings.fast_model}_

## Generated Code
```{ext.lstrip(".")}
{code}
```

---
**Claude: review this draft before applying. You own the write — qwen owns the generation.**
**Verify:** types, imports, edge cases, security boundaries. Edit inline before applying.
"""
    return write(f"draft-{slug}.md", content)


def write_scaffold_file(file: str, task: str, spec: str, mode: str, code: str) -> str:
    import re
    slug = re.sub(r"[^a-z0-9]+", "-", file.lower().replace("/", "-"))[:50]
    ext  = Path(file).suffix or ".txt"
    content = f"""# Scaffold: `{file}`
_Task: {task}_
_Spec: {spec}_
_Generated: {ts()} — Mode: {mode} — Model: {inference.settings.fast_model}_

## Generated Code
```{ext.lstrip(".")}
{code}
```

---
**Claude: review before applying. Check types, imports, edge cases. You own the write.**
"""
    return write(f"scaffold-{slug}.md", content)


def write_agent_run(
    task: str,
    final_answer: str,
    tool_calls_made: list[dict],
    iterations: int,
    stopped_reason: str,
    warnings: list[str],
) -> str:
    import re
    slug = re.sub(r"[^a-z0-9]+", "-", task.lower())[:40].strip("-")
    tool_rows = "\n".join(
        "| `{name}` | `{args}` | {result} |".format(
            name=tc.get("name", ""),
            args=str(tc.get("arguments", {}))[:60],
            result=str(tc.get("result", ""))[:80],
        )
        for tc in tool_calls_made
    ) or "_no tool calls_"

    warning_section = f"\n## Warnings\n{_list(warnings)}\n" if warnings else ""

    content = f"""# Agent Run
_Task: {task}_
_Generated: {ts()} — Model: {inference.settings.agent_model}_

## Final Answer
{final_answer or "_no answer returned_"}

## Tool Calls ({len(tool_calls_made)})
| Tool | Arguments | Result (truncated) |
|------|-----------|-------------------|
{tool_rows}

## Stats
- Iterations: {iterations}
- Stopped: {stopped_reason}
{warning_section}
---
**Calling agent: verify source files before acting on this output. The junior read the files; you own the decisions.**
"""
    return write(f"agent-{slug}.md", content)


def write_index_report(paths: list[str], result: dict) -> str:
    state = "Refused" if result.get("refused") else "Preview only" if result.get("dry_run") else "Done"
    content = f"""# Index Report
_Generated: {ts()}_

## Paths
{_list(paths)}

## Results: {state}
{result.get("reason") or ""}
- Files covered: {result.get("files", 0)}, changed: {result.get("files_changed", 0)}
- Chunks stored: {result.get("indexed", 0)}, already up to date: {result.get("skipped", 0)}
- Errors: {result.get("errors", 0)}

## Deleted and data files moved to the archive
{_list(result.get("removed_files") or [])}

## Files not covered in full
{_list([*(result.get("unreadable_files") or []), *(f"{name} (only the start was indexed)" for name in result.get("cut_short_files") or [])])}

## Large JSON files left out: {result.get("data_files_skipped", 0)}
{_list(result.get("data_files") or [])}

## Paths that do not exist
{_list(result.get("missing_paths") or [])}
"""
    return write("index-report.md", content)
