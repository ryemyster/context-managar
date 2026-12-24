"""
archive_policy.py — which rows of the Supabase archive table are throwaway.

An allowlist: only the kinds named here can ever be purged. Curated notes, issue
audits, project files and anything unrecognized are kept, whatever their age.
Used by the dashboard's counts and by purge_archive.py.
"""

from __future__ import annotations

import re

# Added to every purge and count: a run a caller marked "keep" is not throwaway.
NOT_KEPT = {"metadata->>keep": "is.null"}

_REPORTS = "*context-store/artifacts/"

# Kind -> path patterns, with * as the wildcard (PostgREST's form of LIKE).
THROWAWAY: dict[str, tuple[str, ...]] = {
    "Agent runs": ("agent_run://agents/run/*", _REPORTS + "agent-*"),
    "Diff reviews": (_REPORTS + "diff-*",),
    "Searches and reports": tuple(_REPORTS + name for name in (
        "find-*", "scan-*", "summary-*", "dependencies-*", "draft-*", "scaffold-*", "vector-*",
        "routes.md", "context-bundle.md", "index-report.md",
    )),
}


def path_filter(kinds: tuple[str, ...] | None = None) -> str:
    """The PostgREST `or` filter that selects these kinds (all of them by default)."""
    patterns = [pattern for kind in kinds or tuple(THROWAWAY) for pattern in THROWAWAY[kind]]
    return "(" + ",".join(f'path.like."{pattern}"' for pattern in patterns) + ")"


def kind_of(path: str) -> str | None:
    """The throwaway kind of a path, or None when the row must be kept."""
    for kind, patterns in THROWAWAY.items():
        for pattern in patterns:
            if re.fullmatch(".*".join(map(re.escape, pattern.split("*"))), path, re.S):
                return kind
    return None
