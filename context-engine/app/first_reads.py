"""
first_reads.py — the source text the agent starts with.

A question usually names its files, functions or sections. Left alone, the small
model pages through those files a screen at a time until the first pages no longer
fit in its context, and then answers without them. This picks the named parts by
script, within a size that stays in view for the whole run. No model call; read-only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from . import config
from .direct_answers import code_names_in, existing_paths, words_outside_paths
from .repo_reader import read_file, rel_path, walk_repo
from .search_first import narrow, stems
from .search_worker import list_definitions

MAX_FILES = 4            # more than this is a survey, not a question about particular code
_AROUND = 6              # lines shown on each side of a plain mention
_MENTIONS = 4            # mentions shown per name
_TOP = 40                # lines shown of a named file in which nothing matches
_DOCS = {".md", ".mdx", ".rst", ".txt"}
_QUOTED = re.compile(r"[\"“]([^\"“”\n]{3,200})[\"”]")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_MODIFIERS = r"(?:(?:export|abstract|public|private|protected|static|async|override|readonly|get|set)\s+)*"


@dataclass
class Read:
    file: str
    start: int       # first line, from 1
    end: int         # last line shown
    text: str        # numbered lines, as read_file returns them


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _block_end(lines: list[str], start: int) -> int:
    """Index of the last line of the definition at lines[start], judged by indentation."""
    base = _indent(lines[start])
    end = start
    for index in range(start + 1, len(lines)):
        line = lines[index]
        if not line.strip():
            continue
        if _indent(line) <= base and line.lstrip()[0] not in ")]}":
            break
        end = index
    return end


def _definition_lines(name: str, lines: list[str]) -> list[int]:
    found = [number - 1 for number, _, defined in list_definitions(lines) if defined == name]
    # A class method in TypeScript or JavaScript: "private async load(task: Task) {"
    method = re.compile(rf"^\s+{_MODIFIERS}#?{re.escape(name)}\s*(?:<[^>]*>)?\([^;]*$")
    not_call = re.compile(r"^\s*(?:return|await|if|for|while|switch|else|new|throw)\b")
    for index, line in enumerate(lines):
        if index not in found and method.match(line) and not not_call.match(line):
            following = next((other for other in lines[index + 1:] if other.strip()), "")
            if line.rstrip().endswith("{") or (line.rstrip().endswith("(") and _indent(following) > _indent(line)
                                               and any(") {" in other or "): " in other for other in lines[index:index + 12])):
                found.append(index)
    return sorted(found)


def _section(lines: list[str], index: int) -> tuple[int, int]:
    """The heading at lines[index] and its text, up to the next heading of the same level."""
    level = len(_HEADING.match(lines[index]).group(1))
    for end in range(index + 1, len(lines)):
        heading = _HEADING.match(lines[end])
        if heading and len(heading.group(1)) <= level:
            return index, end - 1
    return index, len(lines) - 1


def _paragraph(lines: list[str], index: int) -> tuple[int, int]:
    start = end = index
    while start > 0 and lines[start - 1].strip():
        start -= 1
    while end + 1 < len(lines) and lines[end + 1].strip():
        end += 1
    return start, end


def _quoted_regions(lines: list[str], quotes: list[str]) -> list[tuple[int, int]]:
    """Sections and paragraphs whose heading or text the question quotes."""
    found = []
    for quote in quotes:
        wanted = " ".join(quote.lower().split())
        for index, line in enumerate(lines):
            heading = _HEADING.match(line)
            if heading and wanted == " ".join(heading.group(2).lower().split()).strip("*`"):
                found.append(_section(lines, index))
                break
        else:
            for index in range(len(lines)):
                # A quoted sentence may wrap onto the next lines.
                if wanted[:20] in " ".join(lines[index].lower().split()) and wanted in " ".join(
                        " ".join(lines[index:index + 6]).lower().split()):
                    found.append(_paragraph(lines, index))
                    break
    return found


def _called_regions(lines: list[str], regions: list[tuple[int, int]], wanted: set[str]) -> list[tuple[int, int]]:
    """Functions of the same file that the given code calls, the most relevant first.

    The rule a question asks about is often one call away from the function it names.
    """
    text = "\n".join("\n".join(lines[start:end + 1]) for start, end in regions)
    found = []
    for name in dict.fromkeys(re.findall(r"([A-Za-z_$][\w$]*)\s*(?:<[^>\n]*>)?\(", text)):
        for index in _definition_lines(name, lines):
            if any(start <= index <= end for start, end in regions):
                continue
            end = _block_end(lines, index)
            shared = stems("\n".join(lines[index:end + 1])) & wanted
            if shared:
                found.append((-len(shared) / (end - index + 30) ** 0.2, index, end))
    return [(start, end) for _, start, end in sorted(found)[:2]]


def _named_regions(lines: list[str], names: list[str]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(definitions of the named things, places that mention them)."""
    definitions, mentions = [], []
    for name in names:
        defined = _definition_lines(name, lines)
        definitions += [(index, _block_end(lines, index)) for index in defined]
        word = re.compile(rf"(?<![\w$]){re.escape(name)}(?![\w$])")
        places = [index for index, line in enumerate(lines) if index not in defined and word.search(line)]
        mentions += [(max(0, i - _AROUND), min(len(lines) - 1, i + _AROUND)) for i in places[:_MENTIONS]]
    return definitions, mentions


def _likely_regions(lines: list[str], wanted: set[str], is_doc: bool) -> list[tuple[int, int]]:
    """Sections or definitions that share the most words with the question."""
    if is_doc:
        starts = [index for index, line in enumerate(lines) if _HEADING.match(line)]
        blocks = [(start, end - 1) for start, end in zip(starts, [*starts[1:], len(lines)])]
    else:
        starts = [number - 1 for number, _, _ in list_definitions(lines)]
        # A class ends where its first method starts, or one big class would win every time.
        blocks = [(start, min(_block_end(lines, start), following - 1))
                  for start, following in zip(starts, [*starts[1:], len(lines)])]
    scored = []
    for start, end in blocks:
        shared = stems("\n".join(lines[start:end + 1])) & wanted
        if len(shared) >= 2:
            scored.append((len(shared) / (end - start + 30) ** 0.2, start, end))
    return [(start, end) for _, start, end in sorted(scored, key=lambda item: (-item[0], item[1]))[:3]]


def _fill(path: str, lines: list[str], regions: list[tuple[int, int]], room: int) -> list[Read]:
    """Numbered text for as many regions as fit, best first, without showing a line twice."""
    shown: set[int] = set()
    used = 0
    for start, end in regions:
        for index in range(start, end + 1):
            if index in shown:
                continue
            cost = len(lines[index]) + 7
            if used + cost > room:
                break
            shown.add(index)
            used += cost
    reads: list[Read] = []
    limit = config.AGENT_TOOL_RESULT_MAX_CHARS
    current: list[int] = []

    def close() -> None:
        if current:
            text = "\n".join(f"{index + 1:>5}\t{lines[index]}" for index in current)
            reads.append(Read(path, current[0] + 1, current[-1] + 1, text[:limit]))

    size = 0
    for index in sorted(shown):
        cost = len(lines[index]) + 7
        if current and (index != current[-1] + 1 or size + cost > limit):
            close()
            current, size = [], 0
        current.append(index)
        size += cost
    close()
    return reads


def choose_reads(task: str, required_paths: list[str] | None = None) -> list[Read]:
    """The parts of the named files that the question is about, or [] when it names none."""
    budget = config.AGENT_FIRST_READS_CHARS
    scopes = existing_paths(task, required_paths or [], strict=False) if budget > 0 else []
    if not scopes:
        return []
    words = words_outside_paths(task)
    names = code_names_in(words)
    files = [path for path in narrow(scopes, task) if path.is_file()]
    if not files and names:
        # Only a folder is named: the files that define the named functions.
        for item in (item for scope in scopes for item in walk_repo(scope, config.CODE_EXTENSIONS - {".md", ".json"})):
            lines = read_file(item).splitlines()
            if any(_definition_lines(name, lines) for name in names):
                files.append(item)
    if not 0 < len(files) <= MAX_FILES:
        return []

    quotes = _QUOTED.findall(task)
    wanted = stems(words)
    chosen: list[tuple[Path, list[str], list[tuple[int, int]]]] = []
    for path in dict.fromkeys(files):
        lines = read_file(path).splitlines()
        if not lines:
            continue
        is_doc = path.suffix in _DOCS
        whole = sum(len(line) + 7 for line in lines) <= budget // len(files)
        if whole:
            regions = [(0, len(lines) - 1)]
        else:
            # Only what the question needs: more text makes the small model slower and less accurate.
            defined, mentioned = _named_regions(lines, names)
            regions = [*(_quoted_regions(lines, quotes) if is_doc else []), *defined, *_called_regions(lines, defined, wanted)]
            regions = regions or mentioned or _likely_regions(lines, wanted, is_doc)
            regions = regions or [(0, min(len(lines), _TOP) - 1)]
        chosen.append((path, lines, regions))

    # Each file gets an equal share; what the short ones leave goes to the others.
    needs = {
        path: sum(len(lines[index]) + 7 for index in {i for start, end in regions for i in range(start, end + 1)})
        for path, lines, regions in chosen
    }
    reads: list[Read] = []
    left = budget
    for position, (path, lines, regions) in enumerate(sorted(chosen, key=lambda item: needs[item[0]])):
        part = _fill(rel_path(path), lines, regions, left // (len(chosen) - position))
        left -= sum(len(read.text) for read in part)
        reads += part
    return reads

