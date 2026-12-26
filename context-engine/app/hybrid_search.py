"""
hybrid_search.py — one ranked list from search by meaning and search by words.

Measured on 180 commit messages from two projects, looking for a file the commit
changed among the first 8 results: meaning alone 63%, both together 73%.
"""

from __future__ import annotations

import asyncio

from . import keyword_index, supabase_vector

_CANDIDATES = 40       # taken from each search
_FILTERED = 200        # the vector search cannot filter by repository, so more are fetched and filtered here
_RANK_OFFSET = 20      # how fast the value of a rank falls off; 20 and 60 did equally well


def _belongs(path: str, repo: str, notes: dict[str, str]) -> bool:
    return path.startswith(f"{repo}/") or notes.get(path) == repo


async def _nothing() -> list[dict]:
    return []


async def search(query: str, embedding: list[float] | None, limit: int = 8, threshold: float = 0.3, repo: str = "") -> list[dict]:
    """The best files for a query, each with its best chunk: [{path, chunk, similarity, found_by}].

    similarity is None for a file that only the word search found. Without an
    embedding (vector store or model down) the word search answers alone.
    """
    repo = repo.strip("/")
    by_meaning, by_words = await asyncio.gather(
        supabase_vector.search(embedding, _FILTERED if repo else max(limit, _CANDIDATES), threshold)
        if embedding else _nothing(),
        asyncio.to_thread(keyword_index.search, query, max(limit, _CANDIDATES), repo),
    )
    if repo:
        notes = await asyncio.to_thread(keyword_index.note_repos)
        by_meaning = [row for row in by_meaning if _belongs(row["path"], repo, notes)]

    found: dict[str, dict] = {}
    scores: dict[str, float] = {}
    for name, rows in (("meaning", by_meaning), ("words", by_words)):
        paths = list(dict.fromkeys(row["path"] for row in rows))
        for rank, path in enumerate(paths, 1):
            scores[path] = scores.get(path, 0.0) + 1 / (_RANK_OFFSET + rank)
        for row in rows:
            entry = found.setdefault(row["path"], {
                "path": row["path"], "chunk": row["chunk"], "similarity": row.get("similarity"), "found_by": name})
            if entry["found_by"] not in (name, "both"):
                entry["found_by"] = "both"
    return [found[path] for path in sorted(scores, key=lambda path: -scores[path])[:limit]]
