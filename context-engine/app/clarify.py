"""
clarify.py — asks the caller back when a question gives the agent nowhere to start.

Without a repository, file or code name the agent spends its steps scanning folders
and ends without an answer. Saying what is missing takes milliseconds instead of
minutes. Deliberately narrow: any place or code name in the question lets it through.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import config, keyword_index
from .direct_answers import code_names_in, existing_paths, file_names_in, words_outside_paths

_SUGGESTIONS = 5


def _repositories() -> list[str]:
    found = []
    for owner in sorted(Path(config.REPO_ROOT).iterdir()):
        if owner.is_dir() and not owner.name.startswith("."):
            try:
                found += [f"{owner.name}/{repo.name}" for repo in sorted(owner.iterdir())
                          if repo.is_dir() and not repo.name.startswith(".")]
            except OSError:
                continue
    return found


def _names_a_repository(task: str, repositories: list[str]) -> bool:
    return any(re.search(rf"(?<![\w-]){re.escape(name.split('/')[1])}(?![\w-])", task, re.I) for name in repositories)


def ask_back(task: str, required_paths: list[str] | None = None) -> str:
    """What the caller should add before asking again, or "" when the question can be worked on."""
    words = words_outside_paths(task)
    if required_paths or file_names_in(task) or code_names_in(words) or existing_paths(task, [], strict=False):
        return ""
    repositories = _repositories()
    if _names_a_repository(task, repositories):
        return ""
    lines = [
        "[NEEDS DETAIL: nothing was read. The question names no repository, file or function, so there is nowhere to start.]",
        "",
        "Ask again with:",
        "1. the repository, as owner/repo",
        "2. the file, function or behavior you mean, if you know it",
    ]
    matches = keyword_index.search(task, limit=_SUGGESTIONS)
    if matches:
        lines += ["", "Files whose words match the question best:", *(f"- {match['path']}" for match in matches)]
    return "\n".join(lines)
