"""
tool_registry.py — tool definitions and executors for the agentic loop.

Each tool has:
- A JSON schema in OpenAI/Ollama/MCP-compatible function-calling format
- An async executor that returns a ToolResult
- A ToolMeta declaring its scope requirements and side-effect profile

Arcade.dev pattern compliance:
- Tool Description: LLM-optimized (when to call, what it returns, call order hints)
- Dependency Hint: descriptions embed "call X before Y" guidance
- Smart Defaults: path defaults documented; omit = search all repos
- Recovery Guide: errors include error_type, retryable flag, and recovery_hint
- Progressive Detail: read_file lists a large file's definitions and supports offset/limit
- Health Check: health_check tool verifies engine availability
- Permission Gate: all file paths go through safe_resolve()
- Token-Efficient Response: results truncated to AGENT_TOOL_RESULT_MAX_CHARS
- Scope Enforcement: each tool declares required scopes; execute_tool enforces them
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from fastapi import HTTPException

from . import config, supabase_vector
from .inference import inference
from .logger import log
from .repo_reader import read_file as _read_file
from .repo_reader import rel_path, safe_resolve, walk_repo
from .search_worker import find_in_repo, grep_pattern, list_definitions


# ── Result envelope ────────────────────────────────────────────────────────────

@dataclass
class ToolResult:
    ok: bool
    data: str
    error_type: str | None = None   # "path_rejected" | "not_found" | "invalid_input" | "engine_down" | "scope_denied" | "needs_confirmation"
    retryable: bool = False
    recovery_hint: str | None = None
    candidates: list[str] = field(default_factory=list)
    corrected_path: str | None = None   # path actually used when the requested one did not exist


# ── Tool metadata / scopes ─────────────────────────────────────────────────────

SCOPE_REPO_READ   = "repo:read"
SCOPE_MEMORY_READ = "memory:read"
SCOPE_ENGINE_READ = "engine:read"

@dataclass
class ToolMeta:
    scopes: list[str] = field(default_factory=list)
    side_effects: bool = False


# ── Helpers ────────────────────────────────────────────────────────────────────

def _same_name_in_repo(resolved: Path, limit: int = 5) -> list[str]:
    """Files or directories in the same owner/repo whose name matches the missing path.

    Models often get the directory wrong but the file name right
    (context-engine/app/mcp_server.py for context-engine/mcp_server.py); the
    sibling listing alone never points them at the real location.
    """
    try:
        parts = resolved.relative_to(config.REPO_ROOT).parts
    except ValueError:
        return []
    if len(parts) < 3:
        return []
    repo = config.REPO_ROOT / parts[0] / parts[1]
    if not repo.is_dir():
        return []
    found: list[str] = []
    for root, dirnames, filenames in os.walk(repo):
        dirnames[:] = sorted(name for name in dirnames if name not in config.SKIP_DIRS)
        for name in (*dirnames, *sorted(filenames)):
            if name == resolved.name and name not in config.NEVER_INDEX_FILES:
                found.append(rel_path(Path(root) / name))
                if len(found) >= limit:
                    return found
    return found


def _find_candidates(resolved: Path, is_file: bool = False) -> list[str]:
    """Suggest paths for a missing file or directory.

    Same-named entries elsewhere in the repository come first, then the
    children of the nearest existing ancestor.
    """
    candidates = _same_name_in_repo(resolved)
    anchor = resolved.parent if is_file else resolved
    while not anchor.exists() and anchor != config.REPO_ROOT:
        anchor = anchor.parent
    if anchor.exists() and anchor != config.REPO_ROOT:
        try:
            candidates.extend(
                rel_path(c)
                for c in sorted(anchor.iterdir())
                if c.name not in config.SKIP_DIRS and c.name not in config.NEVER_INDEX_FILES
            )
        except PermissionError:
            pass
    return list(dict.fromkeys(candidates))[:10]


def _only_match(resolved: Path, want: str) -> Path | None:
    """The one same-named file/directory in the repository, or None if there is not exactly one.

    want is "file", "dir" or "any". The match goes back through safe_resolve(),
    so a correction can never reach a path that could not be requested directly.
    """
    matches = _same_name_in_repo(resolved)
    if len(matches) != 1:
        return None
    try:
        match = safe_resolve(matches[0])
    except HTTPException:
        return None
    if (want == "file" and not match.is_file()) or (want == "dir" and not match.is_dir()):
        return None
    return match


async def _correct_or_suggest(requested: str, resolved: Path, want: str) -> tuple[Path, str | None, ToolResult | None]:
    """For a path that may not exist: (path to use, corrected path or None, error or None)."""
    if resolved.exists():
        return resolved, None, None
    match = await asyncio.to_thread(_only_match, resolved, want)
    if match is not None:
        corrected = rel_path(match)
        log.debug("tool path corrected requested=%s used=%s", requested, corrected)
        return match, corrected, None
    candidates = await asyncio.to_thread(_find_candidates, resolved, is_file=want == "file")
    hint = (f"'{requested}' does not exist. Did you mean one of: {candidates[:5]}?"
            if candidates else f"'{requested}' does not exist.")
    kind = "file" if want == "file" else "path"
    return resolved, None, ToolResult(
        ok=False, data=f"{kind} not found: '{requested}'",
        error_type="needs_confirmation", retryable=True,
        recovery_hint=hint, candidates=candidates,
    )


def _ok(data: str, requested: str = "", corrected: str | None = None) -> ToolResult:
    """A successful result that says so when a different path was used."""
    if corrected:
        data = (
            f"Note: '{requested}' does not exist. Used '{corrected}', the only match "
            f"for that name in the repository. Cite that path.\n{data}"
        )
    return ToolResult(ok=True, data=data, corrected_path=corrected)


def _truncate(text: str) -> str:
    limit = config.AGENT_TOOL_RESULT_MAX_CHARS
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated — {len(text) - limit} chars omitted. Narrow the path or the search to see the rest.]"


def _outline(lines: list[str], max_chars: int) -> str:
    """'line name' for each definition, dropping the most nested ones until it fits."""
    definitions = list_definitions(lines)
    while definitions:
        text = ", ".join(f"{line} {name}" for line, _, name in definitions)
        if len(text) <= max_chars:
            return text
        deepest = max(indent for _, indent, _ in definitions)
        if deepest == min(indent for _, indent, _ in definitions):
            cut = text[:max_chars].rsplit(", ", 1)[0]
            return f"{cut}, and more (use grep)"
        definitions = [item for item in definitions if item[1] < deepest]
    return ""


def _numbered_lines(lines: list[str], start: int, end: int) -> str:
    """Render lines[start:end] with 1-indexed line numbers within the result limit.

    Numbers let the agent cite exact lines and the verifier check them. When the
    output stops before EOF, the footer says to search for the part that matters.
    It names no next offset: the model copies one if given, and pages through the
    whole file. The first read of such a file also lists its definitions.
    """
    end = min(end, len(lines))
    out, last = _fit_lines(lines, start, end, config.AGENT_TOOL_RESULT_MAX_CHARS)
    if last >= len(lines):
        return "\n".join(out)

    outline = _outline(lines, config.AGENT_TOOL_RESULT_MAX_CHARS // 3) if start == 0 else ""
    if outline:
        out, last = _fit_lines(lines, start, end, config.AGENT_TOOL_RESULT_MAX_CHARS - len(outline))
        out.append(f"...[definitions in this file, as 'line name': {outline}]")
    out.append(
        f"...[showing lines {start + 1}-{last} of {len(lines)}. To reach a specific part, "
        + ("pick its line from the definitions above or " if outline else "")
        + "grep this file, then call read_file with offset set to that line]"
    )
    return "\n".join(out)


def _fit_lines(lines: list[str], start: int, end: int, limit: int) -> tuple[list[str], int]:
    """Numbered lines[start:end] that fit in limit characters, and the last line shown."""
    out: list[str] = []
    used = 0
    last = start
    for index in range(start, end):
        rendered = f"{index + 1:>5}\t{lines[index]}"
        if not out and len(rendered) > limit:
            rendered = rendered[:limit] + " ...[line truncated]"
        elif out and used + len(rendered) + 1 > limit:
            break
        out.append(rendered)
        used += len(rendered) + 1
        last = index + 1
    return out, last


# ── Tool schemas (OpenAI / Ollama / MCP compatible) ────────────────────────────

_SCAN_SCHEMA = {
    "type": "function",
    "function": {
        "name": "scan_directory",
        "description": (
            "List all code files in a directory. "
            "Call this FIRST when you don't know what files exist — it gives you a map to navigate. "
            "Then call read_file or find_in_code on specific files you discover. "
            "Returns a JSON object with 'files' (list of relative paths) and 'count'. "
            "Path must use 'owner/repo/subdir' format — e.g. 'ryemyster/context-manager/context-engine/app'. "
            "Never pass bare '.' or '/' — it will be rejected."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory to scan. Format: 'owner/repo/subdir'. Required.",
                },
            },
            "required": ["path"],
        },
    },
}

_FIND_SCHEMA = {
    "type": "function",
    "function": {
        "name": "find_in_code",
        "description": (
            "Search for a term or concept across all code files in a path. "
            "Returns matching file paths and the lines that matched. "
            "Use this to locate where a function, pattern, or concept is defined — faster than reading files one by one. "
            "Call scan_directory first if you need to know what directories exist. "
            "Use grep instead if you need precise regex matching. "
            "Returns up to 20 unique files with their first matching line. "
            "Path is optional — omit to search across all repos (slower)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Space-separated search terms. Matches any term. Example: 'rate limit middleware'.",
                },
                "path": {
                    "type": "string",
                    "description": "Scope the search. Format: 'owner/repo/subdir'. Optional.",
                },
            },
            "required": ["query"],
        },
    },
}

_READ_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": (
            "Read the contents of a specific file. "
            "Call this directly when the task provides an exact repository-relative file path. "
            "Otherwise use scan_directory or find_in_code first to identify the file. "
            "Each line is prefixed with its 1-indexed line number; cite those numbers. "
            "A large file comes back in part, with a list of its definitions and their lines: "
            "grep the file or use that list, then read from the right offset instead of paging. "
            "Path must use 'owner/repo/path/to/file.ext' format."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file": {
                    "type": "string",
                    "description": "File path from repo root. Format: 'owner/repo/path/to/file.py'. Required.",
                },
                "offset": {
                    "type": "integer",
                    "description": "Line number to start reading from (1-indexed). Default: 1.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max lines to return. Default: all. Use with offset to page large files.",
                },
            },
            "required": ["file"],
        },
    },
}

_GREP_SCHEMA = {
    "type": "function",
    "function": {
        "name": "grep",
        "description": (
            "Search for a regex pattern across files in a path, returning all matching lines. "
            "Use for precise pattern matching: function signatures, import statements, specific strings. "
            "For concept/keyword search, prefer find_in_code. "
            "Pattern is case-insensitive regex. Returns 'filepath:line: matching line' per hit."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Case-insensitive regex. Example: 'def run_agent|async def run'.",
                },
                "path": {
                    "type": "string",
                    "description": "Directory or single file to search. Format: 'owner/repo/subdir'. Optional.",
                },
            },
            "required": ["pattern"],
        },
    },
}

_HEALTH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "health_check",
        "description": (
            "Verify the context engine is healthy and models are available. "
            "Only useful when the task is about the engine's own status."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

_SEARCH_MEMORY_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_memory",
        "description": (
            "Search indexed artifacts and prior agent run results from memory. "
            "Call this FIRST when starting a task that may have been investigated before — "
            "before calling scan_directory or find_in_code. "
            "Returns matching chunks with similarity scores from prior runs, summaries, and indexed code. "
            "If results are found, use them as a starting point instead of re-scanning from scratch."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language description of what you are looking for.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max results to return. Default: 5. Max: 10.",
                },
            },
            "required": ["query"],
        },
    },
}

_PLAN_SCHEMA = {
    "type": "function",
    "function": {
        "name": "update_plan",
        "description": (
            "Record your current plan before starting exploration. "
            "Call this after search_memory and before any scan/read/grep calls. "
            "Stores: goal, numbered steps, current step index, and any known blockers. "
            "Call again to revise when the plan changes. "
            "The plan is persisted with the run and visible to callers."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "goal": {
                    "type": "string",
                    "description": "One-sentence statement of what you are trying to accomplish.",
                },
                "steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered list of steps to complete the goal.",
                },
                "current_step": {
                    "type": "integer",
                    "description": "0-based index of the step currently being executed. Default: 0.",
                },
                "blockers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Any blockers or unknowns that may affect the plan. Optional.",
                },
            },
            "required": ["goal", "steps"],
        },
    },
}


# ── Executors ──────────────────────────────────────────────────────────────────

async def _exec_scan_directory(arguments: dict) -> ToolResult:
    path = arguments.get("path", "")
    if not path:
        return ToolResult(ok=False, data="'path' is required",
                          error_type="invalid_input",
                          recovery_hint="Use format 'owner/repo/subdir'")
    try:
        base = safe_resolve(path)
    except HTTPException as e:
        return ToolResult(ok=False, data=f"path rejected — {e.detail}",
                          error_type="path_rejected",
                          recovery_hint=f"Expected 'owner/repo/subdir', got '{path}'")
    except Exception as e:
        return ToolResult(ok=False, data=str(e), error_type="engine_down", retryable=True)
    base, corrected, error = await _correct_or_suggest(path, base, "any")
    if error:
        return error
    paths = await asyncio.to_thread(lambda: [rel_path(f) for f in walk_repo(base)])
    listing = {"path": corrected or path, "files": paths, "count": len(paths)}
    if base.is_file():
        listing["note"] = "path is a file, not a directory; call read_file to read it"
    result = json.dumps(listing, indent=2)
    return _ok(_truncate(result), path, corrected)


async def _exec_find_in_code(arguments: dict) -> ToolResult:
    query = arguments.get("query", "")
    path = arguments.get("path", ".")
    if not query:
        return ToolResult(ok=False, data="'query' is required", error_type="invalid_input")
    corrected = None
    try:
        if path and path != ".":
            _, corrected, error = await _correct_or_suggest(path, safe_resolve(path), "any")
            if error:
                return error
        matches = await asyncio.to_thread(find_in_repo, query, base_path=corrected or path)
    except HTTPException as e:
        return ToolResult(ok=False, data=f"path rejected — {e.detail}",
                          error_type="path_rejected",
                          recovery_hint=f"Expected 'owner/repo/subdir', got '{path}'")
    except Exception as e:
        return ToolResult(ok=False, data=str(e), error_type="engine_down", retryable=True)
    if not matches:
        return ToolResult(ok=True, data=f"[no matches for '{query}' in '{corrected or path}']",
                          corrected_path=corrected)
    lines = []
    for m in matches:
        where = f"{m['path']}:{m['line_no']}"
        if m.get("symbol") and m.get("symbol_line") != m["line_no"]:
            where += f" (in {m['symbol']}, line {m['symbol_line']})"
        lines.append(f"{where}: {m['line'][:120]}")
        for extra in m.get("also", []):
            lines.append(f"{m['path']}:{extra['line_no']}: {extra['line'][:120]}")
    return _ok(_truncate("\n".join(lines)), path, corrected)


async def _exec_read_file(arguments: dict) -> ToolResult:
    file = arguments.get("file", "")
    offset = int(arguments.get("offset") or 1)
    limit = arguments.get("limit")
    if not file:
        return ToolResult(ok=False, data="'file' is required",
                          error_type="invalid_input",
                          recovery_hint="Use format 'owner/repo/path/to/file.py'")
    try:
        resolved = safe_resolve(file)
    except HTTPException as e:
        return ToolResult(ok=False, data=f"path rejected — {e.detail}",
                          error_type="path_rejected",
                          recovery_hint=f"Expected 'owner/repo/path/to/file.py', got '{file}'")
    except Exception as e:
        return ToolResult(ok=False, data=str(e), error_type="engine_down", retryable=True)
    resolved, corrected, error = await _correct_or_suggest(file, resolved, "file")
    if error:
        return error
    # When paging past the first block, request enough bytes to cover the offset.
    needed_bytes = max(config.MAX_FILE_BYTES, (offset + int(limit or 200)) * 300)
    content = _read_file(resolved, max_bytes=min(needed_bytes, 2_000_000))
    if not content:
        return ToolResult(ok=False, data=f"file not found or unreadable: '{file}'",
                          error_type="not_found")
    lines = content.splitlines()
    start = max(0, offset - 1)
    if start >= len(lines):
        return ToolResult(
            ok=False,
            data=f"offset {offset} is beyond EOF for '{file}' ({len(lines)} lines)",
            error_type="invalid_input",
            retryable=True,
            recovery_hint=(
                f"Use read_file with offset between 1 and {max(len(lines), 1)}, "
                "or answer from the lines already returned."
            ),
        )
    end = (start + int(limit)) if limit else len(lines)
    return _ok(_numbered_lines(lines, start, end), file, corrected)


def _grep_files(base: Path, pattern: str) -> list[str]:
    results: list[str] = []
    for f in walk_repo(base):
        content = _read_file(f)
        if not content:
            continue
        results.extend(f"{rel_path(f)}:{hit}" for hit in grep_pattern(content, pattern))
        if len(results) >= config.MAX_SNIPPETS_PER_QUERY:
            break
    return results


async def _exec_grep(arguments: dict) -> ToolResult:
    pattern = arguments.get("pattern", "")
    path = arguments.get("path", ".")
    if not pattern:
        return ToolResult(ok=False, data="'pattern' is required", error_type="invalid_input")
    try:
        base = safe_resolve(path) if path and path != "." else config.REPO_ROOT
    except HTTPException as e:
        return ToolResult(ok=False, data=f"path rejected — {e.detail}",
                          error_type="path_rejected",
                          recovery_hint=f"Expected 'owner/repo/subdir', got '{path}'")
    except Exception as e:
        return ToolResult(ok=False, data=str(e), error_type="engine_down", retryable=True)
    base, corrected, error = await _correct_or_suggest(path, base, "any")
    if error:
        return error
    results = await asyncio.to_thread(_grep_files, base, pattern)
    if not results:
        return ToolResult(ok=True, data=f"[no matches for pattern '{pattern}' in '{corrected or path}']",
                          corrected_path=corrected)
    return _ok(_truncate("\n".join(results)), path, corrected)


async def _exec_health_check(arguments: dict) -> ToolResult:
    # Runs inside the REST process, so check the dependencies directly: an HTTP
    # call back to this server would wait on the event loop it is blocking.
    try:
        models = await inference.list_models()
    except Exception as e:
        return ToolResult(ok=False, data=f"health_check failed: {e}",
                          error_type="engine_down", retryable=True)
    model = inference.settings.fast_model
    problems = []
    if not any(model in name for name in models):
        problems.append(f"model '{model}' is not available")
    if not config.REPO_ROOT.is_dir():
        problems.append(f"repository root {config.REPO_ROOT} is missing")
    if problems:
        return ToolResult(ok=False, data=f"health: degraded ({'; '.join(problems)})",
                          error_type="engine_down", retryable=True)
    return ToolResult(ok=True, data=f"health: ok (model {model})")


async def _exec_search_memory(arguments: dict) -> ToolResult:
    query = arguments.get("query", "").strip()
    if not query:
        return ToolResult(ok=False, data="'query' is required", error_type="invalid_input")
    limit = min(int(arguments.get("limit", 5)), 10)
    try:
        if not await supabase_vector.is_available():
            return ToolResult(ok=True, data="[no memory found for this query]")
        embedding = await inference.embed(query)
        results = await supabase_vector.search_memory(embedding, limit=limit, threshold=0.3)
    except Exception as exc:
        return ToolResult(ok=False, data=f"search_memory failed — {exc}",
                          error_type="engine_down", retryable=True)
    if not results:
        return ToolResult(ok=True, data="[no memory found for this query]")
    parts = [
        f"[{r['similarity']:.2f}] {r['path']}\n{r['chunk']}"
        for r in results
    ]
    return ToolResult(ok=True, data=_truncate("\n\n---\n\n".join(parts)))


async def _exec_update_plan(arguments: dict) -> ToolResult:
    goal  = arguments.get("goal", "").strip()
    steps = arguments.get("steps") or []
    if not goal or not steps:
        return ToolResult(ok=False, data="'goal' and 'steps' are required",
                          error_type="invalid_input")
    plan = {
        "goal":         goal,
        "steps":        list(steps),
        "current_step": int(arguments.get("current_step", 0)),
        "blockers":     list(arguments.get("blockers") or []),
    }
    return ToolResult(ok=True, data=json.dumps(plan))


# ── Registry ───────────────────────────────────────────────────────────────────

_REGISTRY: dict[str, tuple[dict, Callable, ToolMeta]] = {
    "scan_directory": (_SCAN_SCHEMA,          _exec_scan_directory, ToolMeta(scopes=[SCOPE_REPO_READ])),
    "find_in_code":   (_FIND_SCHEMA,          _exec_find_in_code,   ToolMeta(scopes=[SCOPE_REPO_READ])),
    "read_file":      (_READ_SCHEMA,          _exec_read_file,      ToolMeta(scopes=[SCOPE_REPO_READ])),
    "grep":           (_GREP_SCHEMA,          _exec_grep,           ToolMeta(scopes=[SCOPE_REPO_READ])),
    "health_check":   (_HEALTH_SCHEMA,        _exec_health_check,   ToolMeta(scopes=[SCOPE_ENGINE_READ])),
    "search_memory":  (_SEARCH_MEMORY_SCHEMA, _exec_search_memory,  ToolMeta(scopes=[SCOPE_MEMORY_READ])),
    "update_plan":    (_PLAN_SCHEMA,          _exec_update_plan,    ToolMeta(scopes=[])),
}

ALL_TOOLS: list[str] = list(_REGISTRY.keys())

# Enabled when a run names no tools. Every enabled tool's schema is in every agent
# prompt, so the two that gather no evidence are available only by name.
DEFAULT_AGENT_TOOLS: list[str] = [
    name for name in ALL_TOOLS if name not in {"health_check", "update_plan"}
]


def scopes_allow_tool(name: str, allowed_scopes: list[str] | None = None) -> bool:
    """Return whether a tool may run under the supplied capability scopes."""
    entry = _REGISTRY.get(name)
    if entry is None:
        return False
    meta = entry[2]
    if allowed_scopes is None or not meta.scopes:
        return True
    return any(scope in allowed_scopes for scope in meta.scopes)


def get_tool_definitions(names: list[str] | None = None) -> list[dict]:
    """Return Ollama/MCP-compatible tool definition list for the requested tools."""
    keys = names if names else ALL_TOOLS
    return [_REGISTRY[k][0] for k in keys if k in _REGISTRY]


def get_tool_metadata(name: str) -> ToolMeta | None:
    """Return ToolMeta for a named tool, or None if unknown."""
    entry = _REGISTRY.get(name)
    return entry[2] if entry else None


async def execute_tool(
    name: str,
    arguments: dict,
    allowed_scopes: list[str] | None = None,
) -> ToolResult:
    """
    Invoke a named tool and return a ToolResult.

    allowed_scopes: if provided, tools whose scopes are not covered will be denied.
    None means all scopes are permitted.
    """
    if name not in _REGISTRY:
        log.warning("tool_registry unknown tool '%s'", name)
        return ToolResult(
            ok=False,
            data=f"unknown tool '{name}'",
            error_type="invalid_input",
            recovery_hint=f"Available tools: {', '.join(ALL_TOOLS)}",
        )

    _, executor, meta = _REGISTRY[name]

    if allowed_scopes is not None and meta.scopes:
        if not any(s in allowed_scopes for s in meta.scopes):
            log.debug("tool_registry scope_denied tool=%s required=%s allowed=%s",
                      name, meta.scopes, allowed_scopes)
            return ToolResult(
                ok=False,
                data=f"tool '{name}' requires scope {meta.scopes}",
                error_type="scope_denied",
                retryable=False,
                recovery_hint=f"Add one of {meta.scopes} to allowed_scopes",
            )

    try:
        return await executor(arguments)
    except Exception as e:
        log.error("tool_registry execute_tool name=%s error: %s", name, e)
        return ToolResult(ok=False, data=str(e), error_type="engine_down", retryable=True)
