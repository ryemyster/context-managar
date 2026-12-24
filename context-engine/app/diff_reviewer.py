"""
diff_reviewer.py — git diff analysis.

Deterministic: touched files, and names in changed documents that no code file has.
Model: one reasoning call per part of the diff for summary, risks, test recommendations.
A part holds at most DIFF_MAX_CHARS, so a large diff is read in full; whatever could
not be reviewed is listed in the result.
"""

import asyncio
import re
import time
from . import config, request_log
from .direct_answers import check_changed_documents, repository_of_diff
from .inference import inference
from .logger import log

# Generated files: long, and nothing in them can be judged by reading.
_GENERATED = re.compile(r"(?:^|/)(?:[^/]+\.lock|package-lock\.json|pnpm-lock\.yaml|npm-shrinkwrap\.json)$")

DIFF_HEADER_PATTERN = re.compile(r"^diff --git a/(.+?) b/(.+)$", re.MULTILINE)
FILE_HEADER_PATTERN = re.compile(r'^(?:---|\+\+\+)\s+(?:[ab]/)?(.+)$', re.MULTILINE)

# Constrains the model's JSON so it always parses; mirrors the prompt in review_diff().
_REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "risks": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "test_recommendations": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
    },
    "required": ["summary", "risks", "test_recommendations"],
    "additionalProperties": False,
}


def extract_touched_files(diff_text: str) -> list[str]:
    """Extract file paths from diff headers."""
    raw: list[str] = []
    for before, after in DIFF_HEADER_PATTERN.findall(diff_text):
        raw.extend([before, after])
    raw.extend(FILE_HEADER_PATTERN.findall(diff_text))
    return list(dict.fromkeys(
        f for f in raw
        if f not in ("/dev/null", "null") and not f.startswith("/dev/null")
    ))


def build_diff_manifest(diff_text: str) -> dict:
    """Return deterministic diff metadata that must not be model-generated."""
    files = extract_touched_files(diff_text)
    source_files = [
        path for path in files
        if not re.search(r"(^|/)(tests?|__tests__|specs?)/|[._-](test|spec)\.", path)
    ]
    test_files = [path for path in files if path not in source_files]
    return {
        "files_touched": files,
        "file_count": len(files),
        "source_files": source_files,
        "source_file_count": len(source_files),
        "test_files": test_files,
        "test_file_count": len(test_files),
    }


def _split_file(diff: str, limit: int) -> tuple[list[str], bool]:
    """One file's diff in pieces that each repeat its header, and whether a line was cut."""
    if len(diff) <= limit:
        return [diff], False
    header, *hunks = re.split(r"(?m)^(?=@@ )", diff)
    header = header[: limit // 2]
    room = limit - len(header)
    pieces: list[str] = []
    current = ""
    cut = False
    for line in "".join(hunks).splitlines(keepends=True):
        if len(line) > room:
            line, cut = line[: room - 1] + "\n", True
        full = len(current) + len(line) > room
        if current and (full or (line.startswith("@@ ") and len(current) > room // 2)):
            pieces.append(header + current)
            current = ""
        current += line
    if current:
        pieces.append(header + current)
    return pieces or [header], cut or not hunks


def split_diff(diff_text: str, limit: int) -> tuple[list[tuple[list[str], str]], list[str]]:
    """([(files, text)] with each text at most limit, notes on what is left out).

    Splits by file, then by hunk, and keeps small neighbouring files together.
    """
    parts: list[tuple[list[str], str]] = []
    notes: list[str] = []
    for file_diff in filter(str.strip, re.split(r"(?m)^(?=diff --git )", diff_text)):
        files = extract_touched_files(file_diff.split("\n@@ ", 1)[0])
        name = files[-1] if files else "(no file header)"
        if _GENERATED.search(name):
            notes.append(f"{name}: generated file, skipped")
            continue
        pieces, cut = _split_file(file_diff, limit)
        if cut:
            notes.append(f"{name}: very long lines were cut")
        for piece in pieces:
            if parts and len(parts[-1][1]) + len(piece) <= limit:
                parts[-1] = (list(dict.fromkeys([*parts[-1][0], name])), parts[-1][1] + piece)
            else:
                parts.append(([name], piece))
    return parts, notes


def classify_risk(text: str) -> dict:
    """Classify model risk prose so generic or follow-up findings are visible but de-emphasized."""
    lowered = text.lower()
    if any(token in lowered for token in ("out of scope", "follow-up", "future", "hardening")):
        bucket = "follow_up"
    elif any(token in lowered for token in ("may", "might", "could", "potential", "consider")):
        bucket = "generic_hardening"
    else:
        bucket = "in_scope"
    return {
        "category": bucket,
        "description": text,
    }


async def _review_part(files: list[str], text: str) -> dict:
    """One model call. Returns the parsed review, or {"error": reason}."""
    prompt = f"""Analyze this git diff. Respond with JSON only — no markdown fences.

Files in this diff: {", ".join(files)}

{text}

Respond with exactly:
{{
  "summary": "2-3 sentences describing what changed and why it matters",
  "risks": ["potential regression or issue", "..."],
  "test_recommendations": ["what to verify", "..."]
}}"""
    raw = await inference.generate_reasoning(prompt, response_schema=_REVIEW_SCHEMA)
    if raw.startswith("["):
        return {"error": raw[:300]}
    return inference.parse_json_response(raw) or {"error": "the model returned no usable review"}


async def review_diff(diff_text: str) -> dict:
    """
    Analyze a git diff.

    The model reads the diff in parts, one at a time, until all are done or
    DIFF_REVIEW_BUDGET_S is used up. `not_reviewed` lists everything it did not
    read, and the summary starts with that when it is not empty.
    model_error is True only when no part could be reviewed.
    """
    started = time.monotonic()
    manifest = build_diff_manifest(diff_text)
    parts, notes = split_diff(diff_text, config.DIFF_MAX_CHARS)
    generated = [note for note in notes if note.endswith("skipped")]
    not_reviewed = [note for note in notes if note not in generated]
    document_check = await asyncio.to_thread(check_changed_documents, diff_text)
    entry = request_log.current()
    if entry:
        entry.repo = document_check.get("repository") or await asyncio.to_thread(repository_of_diff, diff_text)
    prompt_build_ms = int((time.monotonic() - started) * 1000)

    model_started = time.monotonic()
    reviews: list[tuple[list[str], dict]] = []
    errors: list[str] = []
    longest = 0.0
    for number, (files, text) in enumerate(parts, 1):
        part_started = time.monotonic()
        # Stop while there is still time to return what was reviewed.
        if reviews and part_started - model_started + longest > config.DIFF_REVIEW_BUDGET_S:
            left = list(dict.fromkeys(name for names, _ in parts[number - 1:] for name in names))
            not_reviewed.append(f"time limit reached, some or all of: {', '.join(left)}")
            break
        request_log.set_step(f"Review part {number} of {len(parts)}: {', '.join(files)}"[:request_log.LABEL_CHARS])
        review = await _review_part(files, text)
        longest = max(longest, time.monotonic() - part_started)
        if "error" in review:
            errors.append(review["error"])
            not_reviewed.append(f"{', '.join(files)}: {review['error']}")
        else:
            reviews.append((files, review))
        log.debug("diff review part %d/%d chars=%d ok=%s", number, len(parts), len(text), "error" not in review)
    model_ms = int((time.monotonic() - model_started) * 1000)

    several = len(parts) > 1
    summary = "\n".join(
        (f"{', '.join(files)}: " if several else "") + str(review.get("summary", ""))
        for files, review in reviews
    )
    if not parts:
        summary = "Nothing to review: the diff is empty or holds only generated files."
    elif not reviews:
        summary = errors[0]
    elif not_reviewed:
        summary = f"[NOT FULLY REVIEWED: {'; '.join(not_reviewed)}]\n{summary}"

    risk_findings = [
        classify_risk(str(risk)) | ({"files": files} if several else {})
        for files, review in reviews for risk in review.get("risks", [])
    ]
    return {
        "summary":              summary,
        "risks":                [finding["description"] for finding in risk_findings],
        "risk_findings":        risk_findings,
        "files_touched":        manifest["files_touched"],
        "diff_manifest":        {
            **manifest,
            "parts": len(parts),
            "parts_reviewed": len(reviews),
            "generated_files_skipped": generated,
            "truncated_for_model": bool(not_reviewed),
        },
        "not_reviewed":         not_reviewed,
        "document_check":       document_check,
        "test_recommendations": list(dict.fromkeys(
            str(item) for _, review in reviews for item in review.get("test_recommendations", [])
        )),
        "model_error":          bool(errors) and not reviews,
        "timing_ms": {
            "prompt_build": prompt_build_ms,
            "model":        model_ms,
        },
    }
