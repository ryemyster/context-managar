"""
vector.py — vector search and indexing routes.
"""

import time
from fastapi import APIRouter
from .. import auto_index, hybrid_search, indexer, supabase_vector
from .. import markdown_writer as mw
from ..inference import inference
from ..logger import log


from ..models import IndexRequest, VectorSearchRequest
from ..response_shaper import limits_for, reference, shaped_response

router = APIRouter()


@router.post("/vector-search")
async def vector_search(req: VectorSearchRequest):
    """
    Search indexed code and notes by meaning (Supabase pgvector) and by words
    (local index), merged into one list with one result per file. repo limits it
    to one owner/repo.
    Degrades gracefully if vectors not available.
    Writes: /output/vector-{slug}.md
    """
    t0 = time.monotonic()
    log.debug("POST /vector-search query=%r limit=%d", req.query, req.limit)
    detail, max_results, max_chars = limits_for(req)
    embedding = await inference.embed(req.query) if await supabase_vector.is_available() else None
    matches = await hybrid_search.search(
        req.query, embedding, limit=max_results + 1, threshold=req.threshold, repo=req.repo)
    if embedding is None:
        log.warning("POST /vector-search used words only: the vector store or embeddings are unavailable")
        if not matches:
            return shaped_response(
                detail=detail,
                results=[],
                full_payload={"query": req.query, "matches": [], "written_to": "", "available": False},
                max_results=max_results,
                max_chars=max_chars,
                available=False,
            )
    written  = mw.write_vector_results(req.query, matches)

    log.debug("POST /vector-search done matches=%d dur=%.2fs", len(matches), time.monotonic() - t0)
    full_payload = {
        "query":      req.query,
        "matches":    matches,
        "written_to": written,
        "available":  True,
    }
    refs = [
        reference(
            kind="vector_match",
            path=m.get("path", ""),
            title=m.get("path", ""),
            summary=m.get("chunk", ""),
            score=m.get("similarity"),
            suffix=str(i),
        )
        for i, m in enumerate(matches)
    ]
    return shaped_response(
        detail=detail,
        results=refs,
        full_payload=full_payload,
        max_results=max_results,
        max_chars=max_chars,
        written_to=written,
        available=True,
    )


@router.post("/index")
async def index(req: IndexRequest):
    """
    Index code chunks into Supabase pgvector.

    ONLY uses nomic-embed-text (embed model). No qwen calls.
    This keeps memory pressure low and avoids model swaps during indexing.

    Every file under the paths is covered. Rows of deleted files move to the
    archive. A run that would take the database past 80% of its limit is refused
    before anything changes; dry_run reports the same plan without acting on it.
    """
    available = await supabase_vector.is_available()
    if not available:
        log.warning("POST /index skipped — vector store not available (migration not run?)")
        return {
            "paths":      req.paths,
            "indexed":    0,
            "skipped":    0,
            "errors":     0,
            "available":  False,
            "reason":     "vector store not ready — run the Supabase migration (supabase/migrations/) to create the code_embeddings table, then retry",
            "written_to": "",
        }

    if req.dry_run:
        result = await indexer.run(req.paths, dry_run=True, force=req.force)
    else:
        result = await auto_index.index(req.paths, force=req.force)
    written = mw.write_index_report(req.paths, result)
    return {"paths": req.paths, "available": True, **result, "written_to": written}
