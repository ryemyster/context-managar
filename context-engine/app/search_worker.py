"""
search_worker.py — deterministic grep-style search across the repo.

No LLM involved. Fast. Runs before any model call.
"""

import re
from . import config
from .repo_reader import walk_repo, read_file, rel_path, safe_resolve


_DEFINITION = re.compile(
    r"^(\s*)(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:def|class|function)\s+([A-Za-z_$][\w$]*)"
    r"|^(\s*)(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?"
    r"(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>"
)


def list_definitions(lines: list[str]) -> list[tuple[int, int, str]]:
    """(1-indexed line, indent, name) of every def/class/function in lines."""
    found = []
    for i, line in enumerate(lines):
        match = _DEFINITION.match(line)
        if match:
            found.append((i + 1, len(match.group(1) or match.group(3) or ""), match.group(2) or match.group(4)))
    return found


def enclosing_definition(lines: list[str], index: int) -> tuple[str, int] | None:
    """(name, 1-indexed line) of the def/class/function containing lines[index].

    A search hit is often a comment or docstring; naming the function it sits
    in lets the agent answer "which function" without another read. Uses
    indentation, so it is a heuristic for Python and conventionally formatted JS/TS.
    """
    hit_indent = len(lines[index]) - len(lines[index].lstrip())
    for i in range(index, -1, -1):
        match = _DEFINITION.match(lines[i])
        if not match:
            continue
        indent = len(match.group(1) if match.group(1) is not None else match.group(3) or "")
        if i == index or indent < hit_indent:
            return (match.group(2) or match.group(4), i + 1)
        if indent == 0:
            return None
    return None


def find_in_repo(
    query: str,
    base_path: str = ".",
    max_results: int | None = None,
) -> list[dict]:
    """
    Search for query terms across all code files in base_path.

    Returns list of matches:
      {path, line_no, line} plus symbol/symbol_line and also[] when known

    Deterministic — no model calls.
    """
    limit = max_results or config.MAX_SNIPPETS_PER_QUERY
    terms = [t.lower() for t in query.split() if t]
    if not terms:
        return []

    base = safe_resolve(base_path) if base_path and base_path != "." else config.REPO_ROOT
    files = walk_repo(base)

    # Rank files by their best line: the number of distinct query terms on it,
    # then how many terms the file contains anywhere. First-match-per-file in
    # path order let a common term ("path") fill every slot before the file
    # that matched the whole query was reached.
    ranked: list[tuple[int, int, str, dict]] = []
    for f in files:
        content = read_file(f)
        if not content:
            continue
        lowered = content.lower()
        file_terms = sum(1 for term in terms if term in lowered)
        if not file_terms:
            continue

        lines = content.splitlines()
        # Up to three lines tied at the best score: the single best line hid
        # its neighbours (REQUEST_TIMEOUT shown, RUN_TIMEOUT on the next line not).
        best_score, best_lines = 0, []
        for i, line in enumerate(lines):
            ll = line.lower()
            score = sum(1 for term in terms if term in ll)
            if score > best_score:
                best_score, best_lines = score, [i]
            elif score == best_score and score and len(best_lines) < 3:
                best_lines.append(i)
        if not best_lines:
            continue
        best_index = best_lines[0]
        path = rel_path(f)
        match = {
            "path":           path,
            "line_no":        best_index + 1,
            "line":           lines[best_index].rstrip(),
        }
        enclosing = enclosing_definition(lines, best_index)
        if enclosing:
            match["symbol"], match["symbol_line"] = enclosing
        if len(best_lines) > 1:
            match["also"] = [
                {"line_no": i + 1, "line": lines[i].rstrip()} for i in best_lines[1:]
            ]
        ranked.append((best_score, file_terms, path, match))

    ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [match for _, _, _, match in ranked[:limit]]


def extract_imports(content: str) -> list[str]:
    """Deterministically extract all import paths from source content."""
    pattern = re.compile(
        r'(?:import|from|require)\s+[\'"]([^\'"\s]+)[\'"]',
        re.MULTILINE,
    )
    return list(dict.fromkeys(pattern.findall(content)))   # preserve order, dedupe


def grep_pattern(content: str, pattern: str) -> list[str]:
    """Find all lines matching a regex pattern. Returns "line_no: line" per match."""
    try:
        rx = re.compile(pattern, re.IGNORECASE | re.MULTILINE)
        return [f"{i}: {line.strip()}" for i, line in enumerate(content.splitlines(), 1) if rx.search(line)]
    except re.error:
        return []
