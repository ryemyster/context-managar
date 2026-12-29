"""
direct_answers.py — answer list and exact-text questions by script, without the model.

run_agent() tries this first. A small local model is good at explaining one piece
of code and bad at checking sixty names against a folder, so two kinds of question
are answered here in milliseconds:

- compare_names: which names in a document are missing from a folder, and which
  files in the folder the document does not name
- find_name: every place one exact name appears

The match is deliberately strict. Anything that asks for an explanation, holds
several questions or names a path that does not exist returns None and goes to
the agent. Read-only; every caller path goes through safe_resolve().
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException

from . import config
from .repo_reader import is_secret_name, read_file, rel_path, safe_resolve, walk_repo
from .search_worker import list_definitions


@dataclass
class DirectAnswer:
    tool: str
    arguments: dict
    text: str
    inspected: set[str]   # repository-relative files that were read in full
    source_chars: int | None = None   # text the caller would have had to read; None = it had an equal shortcut


_MAX_TASK_CHARS = 600
_MAX_READ_BYTES = 2_000_000
_DOC_SUFFIXES = {".md", ".mdx", ".rst", ".txt"}

_PATH = re.compile(r"[\w.@-]+(?:/[\w.@-]+)+/?")
_WANTS_REASONING = re.compile(
    r"\b(why|how|explain|describe|summari[sz]e|should|what happens|which (?:function|method|class)s?)\b", re.I)
_SEVERAL_QUESTIONS = re.compile(r"\?.*\?|\(\s*[12a-b]\s*\)|(?:^|\n)\s*[12][.)]\s", re.S)

_ABSENCE = re.compile(
    r"\b(?:do(?:es)? not|don't|doesn't|no longer|(?:is|are) not|isn't|aren't|never)\s+"
    r"(?:exist|appear|present|mention|list|document|name|includ|cover|in\b)"
    r"|\b(?:missing|stale|outdated|undocumented|unlisted|out of date)\b", re.I)
_NAMES = re.compile(r"\b(?:names?|named|files?|functions?|modules?|variables?|settings?|symbols?|identifiers?)\b", re.I)

# {name} must be what the question is about: "where is X used", "which files call X",
# "list every reference to X". A name that only appears in the question is not enough.
_ASKS_WHERE = (
    r"\bwhere (?:(?:is|are|does|do) )?(?:the )?(?:\w+ )?{name}(?:'s)? (?:(?:is|are|get|gets) )?"
    r"(?:used|called|imported|referenced|mentioned|defined|declared|appears?|occurs?)\b"
    r"|\b(?:which|what|all|every) (?:\w+ )?files (?:that )?"
    r"(?:use|call|import|reference|mention|define|contain)s? (?:the )?(?:\w+ )?{name}(?!\w)"
    r"|\b(?:all|every|each) (?:\w+ )?(?:use|usage|call|caller|import|reference|mention|occurrence)s? "
    r"(?:of|to) (?:the )?(?:\w+ )?{name}(?!\w)"
)

_FILE_NAME = re.compile(
    r"[\w@./-]*[\w@-]\.(?:tsx?|jsx?|mjs|cjs|py|go|rs|sh|sql|json|ya?ml|toml)\b(?!\.?\w)")
_ENV_NAME = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b(?!\.\w)")
_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_IDENTIFIER = re.compile(r"[A-Za-z_$][\w$]*")
_ENV_READ = re.compile(
    r"process\.env(?:\.|\[\s*['\"])([A-Z][A-Z0-9_]+)"
    r"|(?:getenv\(|environ(?:\.get\(|\[))\s*['\"]([A-Z][A-Z0-9_]+)")


def answer_directly(task: str, required_paths: list[str] | None = None) -> DirectAnswer | None:
    """The scripted answer, or None when the question needs the agent."""
    if len(task) > _MAX_TASK_CHARS or _WANTS_REASONING.search(task) or _SEVERAL_QUESTIONS.search(task):
        return None
    paths = existing_paths(task, required_paths or [])
    if not paths:
        return None
    words = words_outside_paths(task)

    documents = [path for path in paths if path.is_file() and path.suffix in _DOC_SUFFIXES]
    folders = [path for path in paths if path.is_dir()]
    if len(documents) == 1 and folders and _ABSENCE.search(words) and _NAMES.search(words):
        result = _compare_names(documents[0], folders)
    elif (name := _only_code_name(words)) and _asks_where(name, words):
        result = _find_name(name, paths)
    else:
        return None

    needed = {path.strip("/") for path in required_paths or []}
    return result if needed <= result.inspected else None


def existing_paths(task: str, required_paths: list[str], strict: bool = True) -> list[Path]:
    """Files and folders the caller named.

    A path may be relative to a repository named in the same question,
    or be left without one when only one repository has it. When strict,
    one full path that does not exist makes the result empty, because the agent can
    correct a wrong path and a script cannot.
    """
    names = [raw.rstrip("./") for raw in [*_PATH.findall(task), *required_paths]]
    repos = [name for name in names if name.count("/") == 1 and _resolve(name)]
    found: list[Path] = []
    for name in names:
        path = (_resolve(name) or next((hit for repo in repos if (hit := _resolve(f"{repo}/{name}"))), None)
                or _in_one_repository(name))
        if path:
            found.append(path)
        elif strict and name.count("/") >= 2:
            return []
    return list(dict.fromkeys(found))


def _resolve(name: str) -> Path | None:
    try:
        path = safe_resolve(name)
    except HTTPException:
        return None
    return path if path.exists() and path != config.REPO_ROOT else None


def _in_one_repository(name: str) -> Path | None:
    """The file a path without owner/repo means, if exactly one repository has it."""
    if "." not in name.rsplit("/", 1)[-1] or ".." in name.split("/"):
        return None
    hits = []
    for owner in config.REPO_ROOT.iterdir():
        if owner.name.startswith(".") or not owner.is_dir():
            continue
        try:
            hits += [f"{owner.name}/{repo.name}/{name}" for repo in owner.iterdir() if (repo / name).is_file()]
        except OSError:
            continue
    return _resolve(hits[0]) if len(hits) == 1 else None


def _looks_like_code(name: str) -> bool:
    return "_" in name.strip("_") or re.search(r"[a-z0-9][A-Z]|[A-Z]{2}[a-z]", name) is not None


def words_outside_paths(task: str) -> str:
    return _PATH.sub(" ", task)


def file_names_in(text: str) -> list[str]:
    return [re.sub(r"^(?:\.{0,2}/)+", "", name) for name in dict.fromkeys(_FILE_NAME.findall(text))]


def code_names_in(words: str) -> list[str]:
    """Names in the text that look like code; anything quoted in backticks counts."""
    quoted = [name.removesuffix("()") for name in _INLINE_CODE.findall(words)]
    plain = [name for name in _IDENTIFIER.findall(_FILE_NAME.sub(" ", words)) if _looks_like_code(name)]
    return [name for name in dict.fromkeys(quoted or plain) if _IDENTIFIER.fullmatch(name)]


def _only_code_name(words: str) -> str | None:
    names = code_names_in(words)
    return names[0] if len(names) == 1 else None


def _asks_where(name: str, words: str) -> bool:
    plain = " ".join(words.replace("`", "").replace(f"{name}()", name).split())
    return re.search(_ASKS_WHERE.replace("{name}", re.escape(name)), plain, re.I) is not None


def _read_all(scopes: list[Path]) -> dict[str, str]:
    files = dict.fromkeys(item for scope in scopes for item in walk_repo(scope))
    return {rel_path(item): read_file(item, max_bytes=_MAX_READ_BYTES) for item in files}


def _file_paths(base: Path) -> list[str]:
    """Every file under base, whatever its type, without secret files."""
    found = []
    for root, dirnames, filenames in os.walk(base):
        dirnames[:] = [name for name in dirnames if name not in config.SKIP_DIRS]
        found.extend(rel_path(Path(root) / name) for name in filenames if not is_secret_name(name))
    return sorted(found)


def _words_in(text: str) -> set[str]:
    return set(_IDENTIFIER.findall(text))


def _matching_files(name: str, files: list[str]) -> list[str]:
    """Files whose path ends with name. A .js import may point at a .ts source."""
    stem, _, suffix = name.rpartition(".")
    names = [name] + ([f"{stem}.ts", f"{stem}.tsx"] if suffix in {"js", "jsx"} else [])
    return [path for path in files if any(("/" + path).endswith("/" + option) for option in names)]


def _document_names(text: str) -> tuple[dict[str, int], dict[str, int], list[str]]:
    """(file names, code names, plain words skipped), each name with its first line."""
    files: dict[str, int] = {}
    names: dict[str, int] = {}
    skipped: dict[str, None] = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = re.sub(r"\w+://\S+", " ", line)
        for match in _FILE_NAME.findall(line):
            files.setdefault(re.sub(r"^(?:\.{0,2}/)+", "", match), number)
        for match in _ENV_NAME.findall(line):
            names.setdefault(match, number)
        for code in _INLINE_CODE.findall(line):
            code = code.strip()
            call = re.fullmatch(r"([\w$.]+)\(.*\)", code)
            for part in (call.group(1) if call else code).split("."):
                if not _IDENTIFIER.fullmatch(part) or _FILE_NAME.fullmatch(code):
                    continue
                if call or _looks_like_code(part):
                    names.setdefault(part, number)
                else:
                    skipped.setdefault(part)
    return files, names, [word for word in skipped if word not in names]


def _compare_names(document: Path, folders: list[Path]) -> DirectAnswer:
    doc = rel_path(document)
    where = ", ".join(rel_path(folder) for folder in folders)
    text = read_file(document, max_bytes=_MAX_READ_BYTES)
    file_names, code_names, skipped = _document_names(text)

    sources = _read_all(folders)
    folder_files = [path for folder in folders for path in _file_paths(folder)]
    folder_words = set().union(*(_words_in(content) for content in sources.values()))
    missing_files = {name: line for name, line in file_names.items() if not _matching_files(name, folder_files)}
    missing_names = {name: line for name, line in code_names.items() if name not in folder_words}

    # A name outside the folder is usually a test or another package, not a stale
    # reference, so say where it is instead of only calling it missing.
    repo = config.REPO_ROOT.joinpath(*Path(doc).parts[:2])
    nowhere: list[str] = []
    elsewhere: list[str] = []
    repo_files = _file_paths(repo) if missing_files else []
    for name, line in missing_files.items():
        places = _matching_files(name, repo_files) or _matching_files(name.rsplit("/", 1)[-1], repo_files)
        _sort_missing(name, line, places, nowhere, elsewhere)
    if missing_names:
        repo_words = {path: _words_in(content) for path, content in _read_all([repo]).items() if path != doc}
        for name, line in missing_names.items():
            _sort_missing(name, line, [p for p, found in repo_words.items() if name in found], nowhere, elsewhere)

    doc_words = _words_in(text)
    unnamed = [
        path for path in folder_files
        if not any(option in text for option in (Path(path).name, Path(path).with_suffix(".js").name))
    ]
    settings = {a or b for content in sources.values() for a, b in _ENV_READ.findall(content)}

    parts = [
        f"Checked by script, no model used: {len(file_names)} file names and {len(code_names)} code names in {doc} "
        f"against {len(folder_files)} files in {where}.",
        _section("Named in the document but found nowhere else in the repository", nowhere),
        _section("Not in the folder, but found elsewhere in the repository", elsewhere),
        _section("Files in the folder that the document does not name", unnamed),
        _section("Environment variables the folder's code reads that the document does not name",
                 sorted(settings - doc_words)),
        "Read the line before calling a name out of date: a document may name something to say it was removed. "
        "A name counts as found even if it appears only in a comment. "
        "Functions in the folder that the document leaves out were not checked."
        + (f" Plain words in backticks were not checked: {', '.join(skipped)}." if skipped else ""),
    ]
    return DirectAnswer(
        "compare_names", {"document": doc, "folders": [rel_path(folder) for folder in folders]},
        "\n\n".join(parts), {doc, *sources}, source_chars=len(text),
    )


def _sort_missing(name: str, line: int, places: list[str], nowhere: list[str], elsewhere: list[str]) -> None:
    if not places:
        nowhere.append(f"{name} (line {line})")
        return
    more = f" and {len(places) - 2} more" if len(places) > 2 else ""
    elsewhere.append(f"{name} (line {line}): {', '.join(places[:2])}{more}")


def _section(title: str, items: list[str]) -> str:
    if not items:
        return f"{title}: none."
    return f"{title} ({len(items)}):\n" + "\n".join(f"- {item}" for item in items)


def _unsearched(scopes: list[Path]) -> str:
    """File types present in scopes that walk_repo() leaves out."""
    types = {Path(path).suffix for scope in scopes if scope.is_dir() for path in _file_paths(scope)}
    return ", ".join(sorted(types - config.CODE_EXTENSIONS - {""})[:5])


def _places(name: str, sources: dict[str, str]) -> list[str]:
    """"path:line: text" for each line with the whole name: definitions, then code, then documents."""
    whole_name = re.compile(rf"(?<![\w$]){re.escape(name)}(?![\w$])")
    assigned = re.compile(
        rf"\s*(?:export\s+)?(?:(?:const|let|var|type|interface|enum)\s+)?{re.escape(name)}\s*(?::[^=]+)?=(?!=)")
    hits: list[tuple[int, str]] = []
    for path, content in sources.items():
        if name not in content:
            continue
        lines = content.splitlines()
        document = Path(path).suffix in _DOC_SUFFIXES
        defined = {line for line, _, found in list_definitions(lines) if found == name}
        for number, line in enumerate(lines, 1):
            if whole_name.search(line):
                definition = not document and (number in defined or assigned.match(line) is not None)
                hits.append((
                    0 if definition else 2 if document else 1,
                    f"{path}:{number}: {line.strip()[:120]}" + (" (definition)" if definition else ""),
                ))
    return [hit for _, hit in sorted(hits, key=lambda item: item[0])]


def find_places(name: str, scopes: list[Path]) -> list[str]:
    return _places(name, _read_all(scopes))


def _find_name(name: str, scopes: list[Path]) -> DirectAnswer:
    sources = _read_all(scopes)
    hits = _places(name, sources)
    in_files = len({hit.split(":", 1)[0] for hit in hits})
    where = ", ".join(rel_path(scope) for scope in scopes)
    text = (
        f"Found by script, no model used: lines with `{name}`: {len(hits)}, in files: {in_files}. "
        f"Searched {len(sources)} code and text files in {where}."
    )
    if hits:
        text += "\n\n" + "\n".join(f"- {hit}" for hit in hits)
    elif types := _unsearched(scopes):
        text += f" Other file types, such as {types}, were not searched."
    return DirectAnswer("find_name", {"name": name, "paths": [rel_path(s) for s in scopes]}, text, set(sources))


# These name removed things on purpose.
_HISTORY = re.compile(r"(?:^|/)(?:CHANGELOG|MIGRATION|HISTORY)[^/]*$", re.I)


def _is_checked_document(path: str) -> bool:
    return Path(path).suffix in _DOC_SUFFIXES and not _HISTORY.search(path)


def _added_lines(diff_text: str) -> dict[str, list[tuple[int, str]]]:
    """Added lines of each changed file in a git diff, with their new line numbers."""
    added: dict[str, list[tuple[int, str]]] = {}
    for file_diff in re.split(r"(?m)^(?=diff --git )", diff_text):
        header, *hunks = re.split(r"(?m)^(?=@@ )", file_diff)
        target = re.search(r"(?m)^\+\+\+ (?:b/)?(\S+)", header)
        if not target or target[1] == "/dev/null":
            continue
        for hunk in hunks:
            start = re.match(r"@@ -\S+ \+(\d+)", hunk)
            if not start:
                continue
            number = int(start[1])
            for line in hunk.splitlines()[1:]:
                if line.startswith("+"):
                    added.setdefault(target[1], []).append((number, line[1:]))
                number += not line.startswith(("-", "\\"))
    return added


def _repository_of(added: dict[str, list[tuple[int, str]]]) -> Path | None:
    """The one repository whose files on disk contain these lines; a diff does not name it."""
    matches = []
    for repo in config.REPO_ROOT.glob("*/*"):
        for name, lines in added.items():
            try:
                path = safe_resolve(f"{rel_path(repo)}/{name}")
            except HTTPException:
                break
            on_disk = set(read_file(path, max_bytes=_MAX_READ_BYTES).splitlines()) if path.is_file() else set()
            if any(text not in on_disk for _, text in lines):
                break
        else:
            matches.append(repo)
    return matches[0] if len(matches) == 1 else None


def repository_of_diff(diff_text: str) -> str | None:
    """owner/repo a diff belongs to, when exactly one repository on disk holds its lines."""
    added = _added_lines(diff_text)
    repo = _repository_of(added) if added else None
    return rel_path(repo) if repo else None


def check_changed_documents(diff_text: str) -> dict:
    """Names on added document lines that no code file in the repository has.

    Returns {} when no document changed, or {"skipped": reason} when the diff does
    not match one repository on disk.
    """
    added = {path: lines for path, lines in _added_lines(diff_text).items() if _is_checked_document(path)}
    if not added:
        return {}
    repo = _repository_of(added)
    if repo is None:
        return {"skipped": "the changed documents do not match exactly one repository on disk"}
    files = _file_paths(repo)
    code_words: set[str] = set()
    for path, content in _read_all([repo]).items():
        if Path(path).suffix not in _DOC_SUFFIXES:
            code_words |= _words_in(content)
    missing: dict[tuple[str, str], int] = {}
    for document, lines in added.items():
        for number, text in lines:
            file_names, code_names, _ = _document_names(text)
            for name in file_names:
                if not _matching_files(name, files):
                    missing.setdefault((document, name), number)
            for name in code_names:
                if name not in code_words:
                    missing.setdefault((document, name), number)
    return {
        "repository": rel_path(repo),
        "documents": sorted(added),
        "names_not_found": [
            {"document": document, "line": line, "name": name} for (document, name), line in missing.items()
        ],
    }
