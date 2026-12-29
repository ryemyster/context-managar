"""
repo.py — static codebase analysis, search, reading, and context building routes.
"""

import time
import asyncio
from pathlib import Path
from fastapi import APIRouter, HTTPException, Body
from pydantic import ValidationError
from .. import artifact_store, config, keyword_index, notes, request_log, supabase_vector
from .. import markdown_writer as mw
from ..context_builder import build_context
from ..dependency_mapper import map_dependencies
from ..diff_reviewer import review_diff
from ..inference import inference
from ..logger import log
from ..repo_reader import build_snippet_block, read_file, safe_resolve
from ..route_extractor import extract_routes
from ..scanner import scan_directory
from ..search_worker import extract_imports, find_in_repo

from ..models import (
    ScanRequest, FindRequest, DependenciesRequest, RoutesRequest,
    ReadRequest, SummarizeRequest, ContextRequest, DiffRequest,
    ManageNotesRequest, StoreContextNoteRequest,
)
from ..response_shaper import limits_for, reference, read_response, shaped_response

router = APIRouter()

# Constrains the /summarize JSON so it always parses; mirrors the prompt in summarize().
# maxItems and maxLength keep the reply inside the output cap (Ollama enforces both);
# a model that writes long items is otherwise cut off mid-object.
_SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "purpose": {"type": "string", "maxLength": 300},
        "dependencies": {"type": "array", "items": {"type": "string", "maxLength": 80}, "maxItems": 15},
        "risks": {"type": "array", "items": {"type": "string", "maxLength": 200}, "maxItems": 5},
        "architectural_notes": {"type": "array", "items": {"type": "string", "maxLength": 200}, "maxItems": 5},
    },
    "required": ["purpose", "dependencies", "risks", "architectural_notes"],
    "additionalProperties": False,
}


def _context_note_markdown(note: dict, artifact_id: str) -> str:
    tags = ", ".join(note["tags"]) if note["tags"] else "none"
    return (
        f"# {note['title']}\n\n"
        f"- Artifact ID: `{artifact_id}`\n"
        f"- Source: `{note['source']}`\n"
        f"- Repo: `{note['repo']}`\n"
        f"- Scope: `{note['scope']}`\n"
        f"- Tags: {tags}\n\n"
        "## Content\n\n"
        f"{note['content'].strip()}\n"
    )


def _context_note_retrieval_hints(note: dict, artifact_id: str) -> dict:
    hint_terms = [note["title"], note["repo"], note["scope"], note["source"], *note["tags"]]
    return {
        "artifact_ref": f"context_note://context_note/{artifact_id}",
        "vector_query": " ".join(term for term in hint_terms if term),
        "filters": {
            "repo": note["repo"],
            "scope": note["scope"],
            "source": note["source"],
            "tags": note["tags"],
        },
    }


@router.post("/scan")
async def scan(req: ScanRequest):
    """
    Scan a directory. Walk files → extract deps → one model synthesis call.
    Writes: /output/scan-{slug}.md
    """
    t0 = time.monotonic()
    log.debug("POST /scan path=%s", req.path or "/")
    if not req.path or req.path in (".", "/"):
        raise HTTPException(status_code=400, detail="path must be scoped to a subdirectory — bare '.' or empty string would scan all of REPO_ROOT")
    base = safe_resolve(req.path)
    if not base.exists():
        raise HTTPException(status_code=404, detail=f"Path not found: {req.path!r}")

    result = await scan_directory(req.path)
    detail, max_results, max_chars = limits_for(req)

    written = mw.write_scan(
        path=req.path,
        files=result["files"],
        summary=result["summary"],
        patterns=result["patterns"],
        dependencies=result["dependencies"],
    )

    asyncio.create_task(supabase_vector.store_artifact(written))
    log.debug("POST /scan done files=%d dur=%.2fs", len(result["files"]), time.monotonic() - t0)
    full_payload = {
        "path":         req.path,
        "files":        result["files"],
        "summary":      result["summary"],
        "patterns":     result["patterns"],
        "dependencies": result["dependencies"],
        "written_to":   written,
    }
    refs = [
        reference(
            kind="file",
            path=path,
            title=path.rsplit("/", 1)[-1],
            summary=f"Discovered by scan of {req.path}. Read with /read for content.",
            score=1.0,
            suffix=str(i),
        )
        for i, path in enumerate(result["files"])
    ]
    if detail == "standard":
        refs.insert(0, reference(
            kind="scan",
            path=req.path,
            title=f"Scan summary: {req.path}",
            summary=f"{result['summary']} Patterns: {', '.join(result['patterns'][:5])}. Dependencies: {', '.join(result['dependencies'][:10])}.",
            score=1.0,
        ))
    return shaped_response(
        detail=detail,
        results=refs,
        full_payload=full_payload,
        max_results=max_results,
        max_chars=max_chars,
        written_to=written,
    )


@router.post("/find")
async def find(req: FindRequest):
    """
    Grep the repo for query terms. One model synthesis call on top matches.
    Writes: /output/find-{slug}.md
    """
    t0 = time.monotonic()
    log.debug("POST /find query=%r path=%s", req.query, req.path or "/")
    detail, max_results, max_chars = limits_for(req)
    matches = await asyncio.to_thread(find_in_repo, req.query, req.path, max_results=max_results + 1)

    # Build snippet block from top matches
    match_snippets: list[tuple[str, str]] = []
    for m in matches[:10]:
        try:
            f = safe_resolve(m["path"])
            content = read_file(f)
            if content:
                match_snippets.append((m["path"], content))
        except Exception:
            pass

    if match_snippets:
        snippet_block = build_snippet_block(match_snippets)
        prompt = f"""Query: "{req.query}"
Files: {snippet_block}
Where is "{req.query}" implemented? Key files? (2-3 sentences)"""
        synthesis = await inference.generate(prompt)
    else:
        synthesis = "No matches found for query."

    written = mw.write_find(
        query=req.query,
        path=req.path,
        matches=matches,
        synthesis=synthesis,
    )

    asyncio.create_task(supabase_vector.store_artifact(written))
    log.debug("POST /find done matches=%d dur=%.2fs", len(matches), time.monotonic() - t0)
    full_payload = {
        "query":      req.query,
        "path":       req.path,
        "matches":    [m["path"] for m in matches],
        "files":      [m["path"] for m in matches],
        "written_to": written,
    }
    refs = [
        reference(
            kind="match",
            path=m["path"],
            title=f"{m['path']}:{m.get('line_no', 1)}",
            summary=f"Line {m.get('line_no', 1)}: {m.get('line', '').strip()}",
            score=1.0 - min(i, 20) * 0.02,
            suffix=str(m.get("line_no", i)),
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
    )


@router.post("/routes")
async def routes(req: RoutesRequest = Body(default_factory=RoutesRequest)):
    """
    Extract all Next.js routes. Deterministic + one model analysis call.
    Writes: /output/routes.md
    """
    t0 = time.monotonic()
    log.debug("POST /routes")
    detail, max_results, max_chars = limits_for(req)
    base = safe_resolve(req.path) if req.path and req.path != "." else None
    routes_data = await asyncio.to_thread(extract_routes, base)

    api_routes = routes_data["api_routes"]
    if api_routes:
        # Build snippets from API routes for model analysis
        route_snippets: list[tuple[str, str]] = []
        for r in api_routes[:15]:
            try:
                f = safe_resolve(r["path"])
                content = read_file(f)
                if content:
                    route_snippets.append((r["path"], content))
            except Exception:
                pass

        snippet_block = build_snippet_block(route_snippets)
        prompt = f"""Next.js routes. One line each: HTTP method, auth required, what it does.
{snippet_block}"""
        analysis = await inference.generate(prompt)
    else:
        analysis = "No API route files detected."

    written = mw.write_routes(routes_data, analysis)

    all_routes = list(dict.fromkeys(
        [r["path"] for r in routes_data["api_routes"]] +
        routes_data["page_routes"]
    ))

    asyncio.create_task(supabase_vector.store_artifact(written))
    log.debug("POST /routes done api=%d pages=%d dur=%.2fs", len(routes_data["api_routes"]), len(routes_data["page_routes"]), time.monotonic() - t0)
    full_payload = {
        "routes":         all_routes,
        "api_routes":     [r["path"] for r in routes_data["api_routes"]],
        "server_actions": routes_data["server_actions"],
        "middleware":     [m["path"] for m in routes_data["middleware"]],
        "auth_paths":     routes_data["auth_paths"],
        "written_to":     written,
    }
    refs: list[dict] = []
    for r in routes_data["api_routes"]:
        refs.append(reference(
            kind="api_route",
            path=r["path"],
            title=r["path"],
            summary=f"API route methods: {', '.join(r.get('methods') or ['unknown'])}. Read with /read for handler content.",
            score=1.0,
        ))
    refs.extend(reference(
        kind="page_route",
        path=path,
        title=path,
        summary="Next.js page route. Read with /read for content.",
        score=0.9,
    ) for path in routes_data["page_routes"])
    refs.extend(reference(
        kind="middleware",
        path=m["path"],
        title=m["path"],
        summary=f"Middleware matchers: {', '.join(m.get('matchers') or ['unspecified'])}.",
        score=0.95,
    ) for m in routes_data["middleware"])
    return shaped_response(
        detail=detail,
        results=refs,
        full_payload=full_payload,
        max_results=max_results,
        max_chars=max_chars,
        written_to=written,
    )


@router.post("/dependencies")
async def dependencies(req: DependenciesRequest):
    """
    Map all imports and dependencies. Purely deterministic — no model call.
    Writes: /output/dependencies-{slug}.md
    """
    t0 = time.monotonic()
    log.debug("POST /dependencies path=%s", req.path or "/")
    detail, max_results, max_chars = limits_for(req)
    dep_data = await asyncio.to_thread(map_dependencies, req.path)
    written  = mw.write_dependencies(req.path, dep_data)
    asyncio.create_task(supabase_vector.store_artifact(written))
    log.debug("POST /dependencies done dur=%.2fs", time.monotonic() - t0)

    full_payload = {
        "path":       req.path,
        "internal":   dep_data["internal"],
        "external":   dep_data["external"],
        "graph":      dep_data["graph"],
        "written_to": written,
    }
    refs = [
        reference(
            kind="dependency_file",
            path=path,
            title=path,
            summary=f"Imports: {', '.join(imports[:8]) or 'none detected'}.",
            score=1.0 - min(i, 20) * 0.02,
        )
        for i, (path, imports) in enumerate(dep_data["graph"].items())
    ]
    if detail == "standard":
        refs.insert(0, reference(
            kind="dependency_summary",
            path=req.path,
            title=f"Dependencies: {req.path}",
            summary=f"External packages: {', '.join(dep_data['external'][:20])}. Internal imports: {', '.join(dep_data['internal'][:20])}.",
            score=1.0,
        ))
    return shaped_response(
        detail=detail,
        results=refs,
        full_payload=full_payload,
        max_results=max_results,
        max_chars=max_chars,
        written_to=written,
    )


@router.post("/read")
async def read(req: ReadRequest):
    """
    Dedicated content fetch endpoint.

    Search/discovery endpoints return references by default; callers use /read
    when they intentionally want file content in the response.
    """
    f = safe_resolve(req.path)
    if not f.exists() or not f.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {req.path!r}")
    max_chars = req.max_chars or config.MAX_FILE_BYTES
    content = read_file(f, max_bytes=max_chars + 1)
    if not content:
        raise HTTPException(status_code=422, detail="File is empty or unreadable")
    return read_response(req.path, content, max_chars)


@router.post("/summarize")
async def summarize(req: SummarizeRequest):
    """
    Summarize a single file: purpose, deps, risks, architectural notes.
    Writes: /output/summary-{slug}.md
    """
    t0 = time.monotonic()
    log.debug("POST /summarize file=%s", req.file)
    f = safe_resolve(req.file)
    if not f.exists() or not f.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {req.file!r}")

    content = read_file(f)
    if not content.strip():
        raise HTTPException(status_code=422, detail="File is empty or unreadable")

    det_deps = extract_imports(content)

    prompt = f"""Analyze this file. Respond with JSON only — no markdown fences, no explanation.

File: {req.file}
{content[:config.MAX_TOTAL_CHARS]}

Respond with exactly this structure:
{{"purpose":"one sentence: what this file does","dependencies":["dep1","dep2"],"risks":["risk1"],"architectural_notes":["note1"]}}"""

    request_log.add_source(min(len(content), config.MAX_TOTAL_CHARS))
    raw    = await inference.generate(prompt, response_schema=_SUMMARY_SCHEMA)
    parsed = inference.parse_json_response(raw)

    purpose    = parsed.get("purpose",               raw[:300] if not parsed else "")
    deps       = parsed.get("dependencies",           det_deps)
    risks      = parsed.get("risks",                  [])
    arch_notes = parsed.get("architectural_notes",    [])

    written = mw.write_summary(req.file, purpose, deps[:30], risks, arch_notes)

    asyncio.create_task(supabase_vector.store_artifact(written))
    log.debug("POST /summarize done dur=%.2fs", time.monotonic() - t0)
    return {
        "file":               req.file,
        "purpose":            purpose,
        "dependencies":       deps[:30],
        "risks":              risks,
        "architectural_notes": arch_notes,
        "written_to":         written,
    }


@router.post("/context")
async def context(req: ContextRequest):
    """
    Build a full context bundle for a specific task.

    Order: scan → grep → vector search (nomic) → synthesis (qwen).
    Note: vector search and synthesis use different models.
    With MAX_LOADED_MODELS=1, there will be one model swap (~5-10s).

    Writes: /output/context-bundle.md
    """
    t0 = time.monotonic()
    log.debug("POST /context task=%r paths=%s", req.task, req.paths)
    try:
        result = await build_context(
            task=req.task,
            paths=req.paths,
            focus=req.focus,
            use_vector=req.use_vector,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    written = mw.write_context(
        task=req.task,
        files=result["files"],
        summary=result["summary"],
        risks=result["risks"],
        suggested_files=result["suggested_files"],
        vector_hits=result["vector_hits"],
        audit_table=result.get("audit_table", []),
        warnings=result.get("warnings", []),
        dropped_candidates=result.get("dropped_candidates", []),
    )
    markdown_content = ""
    try:
        markdown_content = Path(written).read_text(encoding="utf-8")
    except Exception:
        pass

    response_payload = {
        "task":               req.task,
        "files":              result["files"],
        "summary":            result["summary"],
        "risks":              result["risks"],
        "suggested_files":    result["suggested_files"],
        "vector_hits":        [h.get("path", "") for h in result["vector_hits"]],
        "audit_table":        result.get("audit_table", []),
        "warnings":           result.get("warnings", []),
        "dropped_candidates": result.get("dropped_candidates", []),
        "scope":              result.get("scope", []),
        "written_to":         written,
    }
    artifacts = artifact_store.write_record(
        tool="context",
        request=req.model_dump(),
        response=response_payload,
        markdown=markdown_content or None,
    )
    response_payload["artifacts"] = artifacts

    asyncio.create_task(supabase_vector.store_artifact(written))
    log.debug("POST /context done files=%d vector_hits=%d dur=%.2fs", len(result["files"]), len(result["vector_hits"]), time.monotonic() - t0)
    return response_payload


async def _store_note(note: dict) -> dict:
    """Save a note's record and put it in both searches."""
    response_payload = {**note, "kind": "context_note"}
    artifact_id = artifact_store.make_event_id(
        "context_note",
        {"request": note, "response": response_payload},
    )
    artifacts = artifact_store.write_record(
        event_id=artifact_id,
        tool="context_note",
        request=note,
        response=response_payload,
        markdown=_context_note_markdown(note, artifact_id),
    )
    warnings = await notes.finish(artifact_id)
    if warnings:
        warnings.append(
            ("The new version is saved, and the old one stays in search until this is done. " if note.get("replaces")
             else "The note is saved, but search by meaning can't find it yet. ")
            + (f"The engine tries again every {config.AUTO_INDEX_MINUTES:g} minutes, so don't send it a second time."
               if config.AUTO_INDEX_MINUTES > 0 else "Automatic retries are off (AUTO_INDEX_MINUTES=0)."))
    retrieval_hints = _context_note_retrieval_hints(note, artifacts["event_id"])
    try:
        await asyncio.to_thread(
            keyword_index.put_note, retrieval_hints["artifact_ref"], keyword_index.note_text(note), keyword_index.note_repo(note["repo"]))
    except Exception as exc:   # the note is saved; sync_notes adds it on the next round
        log.warning("note not added to the keyword index: %s", exc)
    return {
        "artifact_id": artifacts["event_id"],
        "artifact_path": artifacts["markdown"] or artifacts["record"],
        "record_path": artifacts["record"],
        "retrieval_hints": retrieval_hints,
        "warnings": warnings,
        "artifacts": artifacts,
    }


@router.post("/store-context-note")
async def store_context_note(req: StoreContextNoteRequest):
    """
    Persist a curated context note as a durable artifact and index it immediately.
    A session note leaves search after 14 days, or after expires_in_days.
    """
    return await _store_note(notes.with_expiry(req.model_dump()))


@router.post("/notes")
async def manage_notes(req: ManageNotesRequest):
    """
    Look after curated notes: list, open, replace, archive or restore them.

    Nothing is ever deleted. A replaced, archived or expired note leaves search,
    can still be opened, and can be restored.
    """
    try:
        if req.action == "list":
            return await asyncio.to_thread(
                notes.list_notes, req.repo, req.scope or "", req.tag, "" if req.state == "all" else req.state, req.limit)
        if req.action == "open":
            return {"note": await asyncio.to_thread(notes.open_note, req.note_id)}
        if req.action == "archive":
            return {"note": await notes.archive(req.note_id, req.reason)}
        if req.action == "restore":
            return {"note": await notes.restore(req.note_id)}

        old = notes.check_replaceable(req.note_id)
        changes = {name: value for name in ("title", "content", "source", "repo", "scope", "tags")
                   if (value := getattr(req, name)) not in ("", None)}
        if not changes and req.expires_in_days is None:
            raise notes.NoteError("a replacement needs at least one changed field, such as content")
        kept_end = old.get("expires_at") if req.expires_in_days is None and "scope" not in changes else None
        note = StoreContextNoteRequest(**{
            **{name: old.get(name) for name in ("title", "content", "source", "repo", "scope")},
            "tags": old.get("tags") or [], **changes, "expires_in_days": req.expires_in_days,
        }).model_dump()
        note = {**note, "expires_at": kept_end} if kept_end else notes.with_expiry(note)
        note.pop("expires_in_days", None)
        stored = await _store_note({**note, "replaces": req.note_id})
        return {"note": await asyncio.to_thread(notes.open_note, stored["artifact_id"]), "warnings": stored["warnings"]}
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=[error["msg"] for error in exc.errors()]) from exc
    except notes.NoteError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/diff-summary")
async def diff_summary(req: DiffRequest):
    """
    Summarize a git diff: changes, risks, test recommendations.
    A large diff is reviewed in parts; `not_reviewed` lists anything left out.
    Writes: /output/diff-{hash}.md
    Always writes an artifact — including on model error or timeout.
    """
    t0 = time.monotonic()
    log.debug("POST /diff-summary diff_len=%d", len(req.diff))
    result = await review_diff(req.diff)

    t_artifact = time.monotonic()
    written = mw.write_diff(
        summary=result["summary"],
        risks=result["risks"],
        files_touched=result["files_touched"],
        test_recs=result["test_recommendations"],
        diff_manifest=result.get("diff_manifest"),
        risk_findings=result.get("risk_findings"),
        not_reviewed=result["not_reviewed"],
        document_check=result["document_check"],
    )
    artifact_ms = int((time.monotonic() - t_artifact) * 1000)

    timing = {**result["timing_ms"], "artifact_write": artifact_ms, "total": int((time.monotonic() - t0) * 1000)}

    if result["model_error"]:
        log.warning("POST /diff-summary model_error diff_len=%d model_ms=%d written=%s",
                    len(req.diff), result["timing_ms"]["model"], written)
    else:
        log.debug("POST /diff-summary done files=%d model_ms=%d total_ms=%d written=%s",
                  len(result["files_touched"]), result["timing_ms"]["model"], timing["total"], written)

    # Not saved to the database: a review is about one moment of one diff, and the report is on disk.
    return {
        "summary":              result["summary"],
        "risks":                result["risks"],
        "risk_findings":        result.get("risk_findings", []),
        "files_touched":        result["files_touched"],
        "diff_manifest":        result.get("diff_manifest", {}),
        "not_reviewed":         result["not_reviewed"],
        "document_check":       result["document_check"],
        "test_recommendations": result["test_recommendations"],
        "model_error":          result["model_error"],
        "timing_ms":            timing,
        "written_to":           written,
    }
