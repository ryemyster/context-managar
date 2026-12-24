"""
search_first.py — the search that runs before the agent's first step.

The small model tends to page through files instead of searching them. This looks
up the names and words of the question and hands the model the matching lines, so
its steps go to reading and explaining. No model call; read-only.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from . import config
from .direct_answers import code_names_in, existing_paths, file_names_in, find_places, words_outside_paths
from .repo_reader import read_file, rel_path, walk_repo
from .search_worker import list_definitions

_MAX_NAMES = 4
_PLACES_PER_NAME = 3
_FUNCTIONS = 5

_HEADER = (
    "[Search results for this question, gathered before you started. They are leads, not evidence: "
    "call read_file with offset near the line before you rely on one.]"
)

# Words that describe the request rather than the code.
_COMMON = frozenset(
    "about after all and any are answer before both but called calls cite code does each every exact explain file "
    "files find for from function functions given happens has have how instead into investigation its line lines list "
    "name named names not numbers one only owner part path paths read repo repository return returns set show source "
    "still summarize task tell than that the their them then there these they this through trace used uses using was "
    "what when where whether which who why will with you your".split()
)


def _stem(word: str) -> str:
    for ending, replacement in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)] + replacement
            break
    return word.rstrip("e")


def _stems(text: str) -> set[str]:
    """Word stems in prose or code; snake_case and camelCase names count as their words."""
    split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return {_stem(word) for word in re.findall(r"[a-z]{3,}", split.lower()) if word not in _COMMON}


def _narrow(scopes: list[Path], task: str) -> list[Path]:
    """The files the question names, else its narrowest paths.

    "In owner/repo/app: read runner.py" is about runner.py, not the whole folder.
    """
    named = file_names_in(task)
    files = [
        item for scope in scopes if scope.is_dir() for item in walk_repo(scope)
        if any(f"/{rel_path(item)}".endswith(f"/{name}") for name in named)
    ]
    files += [scope for scope in scopes if scope.is_file()]
    if files:
        return list(dict.fromkeys(files))
    return [scope for scope in scopes if not any(scope in other.parents for other in scopes)]


def _functions_about(wanted: set[str], scopes: list[Path]) -> list[str]:
    """Definitions whose code shares the most, and the rarest, words with the question."""
    code = [item for scope in scopes for item in walk_repo(scope, config.CODE_EXTENSIONS - {".md", ".json"})]
    blocks: list[tuple[str, int, list[str], set[str]]] = []
    for item in dict.fromkeys(code):
        lines = read_file(item).splitlines()
        starts = [line for line, _, _ in list_definitions(lines)]
        for start, end in zip(starts, [*starts[1:], len(lines) + 1]):
            block = lines[start - 1:end - 1]
            blocks.append((rel_path(item), start, block, _stems("\n".join(block)) & wanted))

    weight = {
        word: 1 + math.log((1 + len(blocks)) / (1 + sum(word in shared for *_, shared in blocks))) for word in wanted
    }
    ranked = sorted(
        ((sum(weight[word] for word in shared) / (len(block) + 30) ** 0.2, path, start, block, shared)
         for path, start, block, shared in blocks if len(shared) >= 2),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    hits = []
    for _, path, start, block, shared in ranked[:_FUNCTIONS]:
        hits.append(f"{path}:{start}: {block[0].strip()[:90]}")
        inside = [sum(weight[word] for word in _stems(line) & shared) for line in block[1:]]
        if any(inside):
            best = inside.index(max(inside)) + 1
            hits.append(f"{path}:{start + best}: {block[best].strip()[:120]}")
    return hits


def find_leads(task: str, required_paths: list[str] | None = None) -> str:
    """Lines in the named files and folders that match the question, or "" if there are none."""
    limit = config.AGENT_SEARCH_FIRST_CHARS
    scopes = existing_paths(task, required_paths or [], strict=False) if limit > 0 else []
    if not scopes:
        return ""
    words = words_outside_paths(task)
    scopes = _narrow(scopes, task)
    hits: list[str] = []
    for name in code_names_in(words)[:_MAX_NAMES]:
        hits.extend(find_places(name, scopes)[:_PLACES_PER_NAME])
    hits.extend(_functions_about(_stems(words), scopes))

    lines = [_HEADER]
    size = len(_HEADER)
    seen: set[str] = set()
    for hit in hits:
        place = ":".join(hit.split(":", 2)[:2])
        if place in seen or size + len(hit) + 3 > limit:
            continue
        seen.add(place)
        lines.append(f"- {hit}")
        size += len(hit) + 3
    return "\n".join(lines) if len(lines) > 1 else ""
