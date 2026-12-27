"""
agent_runner.py — core agentic loop.

Coordinates inference.chat_with_tools() and tool_registry.execute_tool()
so the model can autonomously call tools until it has a final answer.

No FastAPI dependency — pure async Python. Import and await run_agent().
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config, request_log
from . import tool_registry
from .clarify import ask_back
from .direct_answers import DirectAnswer, answer_directly
from .first_reads import choose_reads
from .inference import (
    PINNED,
    agent_overhead_chars,
    agent_prefix,
    context_overflow,
    inference,
    shrunk_budget,
)
from .logger import log
from .search_first import find_leads

_BASE_SYSTEM_PROMPT = (
    "You are a read-only code analysis agent. Use the enabled tools to gather "
    "real repository evidence before drawing conclusions. Never claim that you "
    "called a tool unless the runtime returned its result. Invoke tools through "
    "the native tool-call interface; do not describe a future call or print a "
    "JSON/XML imitation of one. You may provide a final answer only after at "
    "least one enabled tool has returned evidence. Prefer targeted file reads "
    "and specific code searches over broad directory scanning once you have "
    "candidate paths. If the iteration budget is low, gather the most relevant "
    "evidence first and then synthesize the best supported answer. "
    f"Repository root: {config.REPO_ROOT}"
)

_MAX_NOTHING_NEW = 3   # useless tool calls in a row before the agent has to answer


@dataclass
class AgentResult:
    final_answer: str
    iterations: int
    tool_calls_made: list[dict] = field(default_factory=list)
    # "final_answer" | "max_iterations" | "timeout" | "model_error" | "coverage_incomplete"
    # | "verification_failed" | "verification_unavailable" | "needs_detail"
    stopped_reason: str = "final_answer"
    message_history: list[dict] = field(default_factory=list)
    memory_context_used: bool = False
    memory_hits: int = 0
    plan_state: dict = field(default_factory=dict)
    verification: dict = field(default_factory=dict)
    evidence_coverage: dict = field(default_factory=dict)
    unknown_tools: list[str] = field(default_factory=list)
    source_chars: int | None = None   # repository text read for the caller, each result once


def _coerce_arguments(raw) -> dict:
    """Normalize tool call arguments — Ollama sometimes double-encodes them as a JSON string."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _normalize_tool_arguments(arguments: dict) -> dict:
    """Convert model-produced absolute repo paths to the public relative contract."""
    normalized = dict(arguments)
    for key in ("file", "path"):
        value = normalized.get(key)
        if not isinstance(value, str) or not value.startswith("/"):
            continue
        try:
            normalized[key] = str(Path(value).resolve().relative_to(config.REPO_ROOT))
        except ValueError:
            pass
    return normalized


def _serialize_tool_result(result: tool_registry.ToolResult) -> str:
    """Convert a ToolResult into the string that goes into the model's message history."""
    if result.ok:
        return result.data
    parts = [f"[{result.error_type}, retryable={result.retryable}] {result.data}"]
    if result.recovery_hint:
        parts.append(f"— {result.recovery_hint}")
    if result.candidates:
        parts.append(f"Candidates: {', '.join(result.candidates[:5])}")
    return " ".join(parts)


def _looks_like_tool_intent_answer(content: str) -> bool:
    """Detect non-final prose where a model describes the next tool action."""
    text = " ".join(content.lower().split())
    if not text:
        return False
    intent_phrases = (
        "need to read",
        "need to inspect",
        "need to search",
        "need to scan",
        "need more evidence",
        "need to call",
        "should read",
        "should inspect",
        "should search",
        "should call",
        "let's read",
        "let us read",
        "i will read",
        "i'll read",
        "call read_file",
        "use read_file",
        "call grep",
        "use grep",
        "call scan_directory",
        "use scan_directory",
    )
    return any(phrase in text for phrase in intent_phrases)


def _inconclusive_answer(max_iter: int, tool_calls_made: list[dict]) -> str:
    """Return a clear non-answer when the loop exhausts before synthesis succeeds."""
    calls = len(tool_calls_made)
    if not calls:
        return f"[agent completed {max_iter} iterations without tool evidence or a conclusive answer]"
    last_tools = ", ".join(
        str(call.get("name") or "unknown")
        for call in tool_calls_made[-3:]
    )
    return (
        f"[agent completed {max_iter} iterations and {calls} tool calls without "
        f"a conclusive answer; last tools: {last_tools}]"
    )


def _mark_unverified(answer: str, verification: dict) -> str:
    """Label an answer the verifier rejected or could not check.

    The small local verifier also rejects correct answers, so the caller gets the
    answer and the reason instead of nothing. The label comes first so it
    survives truncated summaries.
    """
    if verification.get("passed") is False:
        reason = " ".join(str(verification.get("rationale") or "no reason given").split())[:400]
        label = f"[NOT VERIFIED: the checker rejected this answer. Its reason: {reason}"
    else:
        label = f"[NOT VERIFIED: the checker could not run ({verification.get('error', 'unknown error')})."
    return f"{label} Check the answer against the source before using it.]\n\n{answer}"


def _partial_answer_from_evidence(max_iter: int, tool_calls_made: list[dict], why: str = "") -> str:
    """Return a deterministic, evidence-only answer when there is no usable model answer."""
    if not tool_calls_made:
        return ""

    evidence_lines = []
    for call in tool_calls_made[-6:]:
        name = str(call.get("name") or "unknown")
        arguments = call.get("arguments") or {}
        result = " ".join(str(call.get("result") or "").split())
        if len(result) > 240:
            result = result[:240].rstrip() + "..."
        evidence_lines.append(f"- {name} {arguments}: {result}")

    return (
        "Partial answer from tool evidence: "
        + (why or f"the agent reached the {max_iter}-iteration limit before model synthesis completed")
        + ", but it did gather the following repository evidence:\n"
        + "\n".join(evidence_lines)
    )


def _evidence_coverage(required_paths: list[str], tool_calls_made: list[dict]) -> dict:
    """Report whether a delegated investigation read every required source file."""
    required = list(dict.fromkeys(path.strip("/") for path in required_paths if path.strip("/")))
    inspected = {
        str(call.get("corrected_path") or call.get("arguments", {}).get("file", "")).strip("/")
        for call in tool_calls_made
        if call.get("name") == "read_file"
        and str(call.get("result", "")).strip()
        and not str(call.get("result", "")).lstrip().startswith("[")
    }
    missing = [path for path in required if path not in inspected]
    return {
        "required_paths": required,
        "inspected_paths": sorted(inspected),
        "missing_paths": missing,
        "complete": not missing,
    }


def _direct_result(direct: DirectAnswer, required_paths: list[str]) -> AgentResult:
    """An agent result for an answer that came from a script."""
    log.info("agent_runner answered by script tool=%s arguments=%s", direct.tool, direct.arguments)
    required = list(dict.fromkeys(path.strip("/") for path in required_paths))
    return AgentResult(
        final_answer=direct.text,
        source_chars=direct.source_chars,
        iterations=0,
        tool_calls_made=[{"name": direct.tool, "arguments": direct.arguments, "result": direct.text[:200]}],
        verification={
            "passed": True,
            "method": "script",
            "rationale": "Read directly from the files by a script; no model was used.",
            "unsupported_claims": [],
        },
        evidence_coverage={
            "required_paths": required,
            "inspected_paths": sorted(direct.inspected) if len(direct.inspected) <= 50 else required,
            "missing_paths": [],
            "complete": True,
        },
    )


def _source_chars(tool_calls_made: list[dict]) -> int:
    """Size of the repository text the agent read, counting a repeated result once."""
    return sum(len(text) for text in {
        str(call["evidence"]) for call in tool_calls_made
        if call.get("evidence") and call.get("name") in {"read_file", "scan_directory", "find_in_code", "grep"}
        and not str(call["evidence"]).startswith("[")
    })


def _tool_names(tool_defs: list[dict]) -> list[str]:
    return [
        schema.get("function", {}).get("name", "")
        for schema in tool_defs
        if schema.get("function", {}).get("name")
    ]


def _build_system_prompt(tool_defs: list[dict], custom_prompt: str | None = None) -> str:
    """Build instructions that never reference tools excluded from this run."""
    names = _tool_names(tool_defs)
    parts = [custom_prompt.strip() if custom_prompt else _BASE_SYSTEM_PROMPT]
    parts.append(f"Enabled tools: {', '.join(names) if names else '(none)'}.")

    order = [
        name for name in (
            "scan_directory",
            "find_in_code",
            "grep",
            "read_file",
        )
        if name in names
    ]
    if order:
        parts.append(
            "Use only enabled tools. Suggested order when relevant: "
            + " -> ".join(order)
            + "."
        )
    if "read_file" in names:
        parts.append(
            "When the task supplies an exact repository-relative file path, "
            "call read_file directly; discovery is unnecessary."
        )
    if "read_file" in names and "grep" in names:
        parts.append(
            "Do not page through a large file. Use its definition list or grep it for "
            "the names in the task, then read_file at the matching offset."
        )
    if "update_plan" in names:
        parts.append(
            "Use update_plan only when planning will materially improve a multi-step "
            "investigation; do not spend a low iteration budget on planning instead "
            "of evidence gathering."
        )
    if "search_memory" in names:
        parts.append(
            "Prior memory may already be injected before the task. Call search_memory "
            "only for a specific missing lead; do not repeat broad memory searches."
        )
    return " ".join(parts)


def _synthesis_timeout(t_start: float, budget: float) -> float:
    """Writing the answer is a full agent turn (tens of seconds on a local 9b
    model), so it gets the per-call limit rather than the tool-selection limit,
    bounded by the remaining run budget."""
    remaining = budget - (time.monotonic() - t_start)
    return max(0.0, min(config.OLLAMA_AGENT_CALL_TIMEOUT, remaining))


async def _answer_from_current_evidence(
    messages: list[dict],
    tool_defs: list[dict],
    model: str | None,
    timeout: float,
) -> str:
    """Ask the model to synthesize a final answer from gathered tool evidence."""
    if timeout <= 0:
        return ""
    synthesized = await inference.answer_from_evidence(
        messages,
        tools=tool_defs,
        model=model,
        timeout=timeout,
    )
    if synthesized.get("final_answer"):
        synthesized_answer = str(synthesized["final_answer"]).strip()
        if not _looks_like_tool_intent_answer(synthesized_answer):
            return synthesized_answer
        log.warning("agent_runner rejected tool-intent evidence synthesis")
    else:
        log.debug(
            "agent_runner evidence synthesis failed error=%s",
            synthesized.get("error"),
        )
    return ""


def _recover_text_tool_calls(content: str, allowed_names: set[str]) -> list[dict]:
    """Recover valid enabled tool calls when a model prints JSON instead of native calls."""
    if not content or not allowed_names:
        return []

    decoder = json.JSONDecoder()
    parsed_objects: list[dict] = []
    for index, char in enumerate(content):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(content[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            parsed_objects.append(value)

    recovered: list[dict] = []
    for value in parsed_objects:
        candidates = value.get("tool_calls") if isinstance(value.get("tool_calls"), list) else [value]
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            function = candidate.get("function") if isinstance(candidate.get("function"), dict) else candidate
            name = function.get("name")
            arguments = _coerce_arguments(function.get("arguments", {}))
            if name in allowed_names:
                recovered.append({"function": {"name": name, "arguments": arguments}})
        if recovered:
            break
    return recovered


async def run_agent(
    task: str,
    tools: list[str] | None = None,
    system_prompt: str | None = None,
    max_iterations: int | None = None,
    model: str | None = None,
    allowed_scopes: list[str] | None = None,
    required_paths: list[str] | None = None,
) -> AgentResult:
    """
    Run the agentic loop for a task.

    The model receives the task + tool definitions, then loops:
      think → call tool(s) → observe result → repeat until final answer or stop condition.

    Args:
        task:           What the agent should accomplish.
        tools:          Tool names to enable (None = tool_registry.DEFAULT_AGENT_TOOLS).
        system_prompt:  Override the default system prompt.
        max_iterations: Max think→act cycles (default: AGENT_MAX_ITERATIONS).
        model:          Ollama model name override (default: OLLAMA_AGENT_MODEL).
        allowed_scopes: Scope whitelist enforced on every tool call (None = all scopes).

    Returns AgentResult with final_answer, iteration count, full tool call trace, and plan_state.
    """
    max_iter  = max_iterations if max_iterations is not None else config.AGENT_MAX_ITERATIONS
    budget    = config.OLLAMA_AGENT_TIMEOUT
    unknown_tools: list[str] = []
    if tools:
        unknown_tools = [t for t in tools if t not in tool_registry.ALL_TOOLS]
        if unknown_tools:
            log.warning(
                "agent_runner dropped unknown tools=%s available=%s",
                unknown_tools,
                tool_registry.ALL_TOOLS,
            )
            tools = [t for t in tools if t not in unknown_tools] or None
    available_tools = [
        name
        for name in (tools or tool_registry.DEFAULT_AGENT_TOOLS)
        if tool_registry.scopes_allow_tool(name, allowed_scopes)
    ]
    denied_tools = [
        name
        for name in (tools or tool_registry.DEFAULT_AGENT_TOOLS)
        if name not in available_tools
    ]
    if denied_tools:
        log.debug(
            "agent_runner filtered denied tools tools=%s allowed_scopes=%s",
            denied_tools,
            allowed_scopes,
        )
    # Questions a script answers exactly never reach the model. A caller that names
    # tools or a prompt has asked for the agent, so it gets the agent.
    if not tools and not system_prompt and tool_registry.scopes_allow_tool("grep", allowed_scopes):
        direct = await asyncio.to_thread(answer_directly, task, required_paths)
        if direct:
            return _direct_result(direct, required_paths or [])
    if not tools and not system_prompt:
        try:
            missing = await asyncio.to_thread(ask_back, task, required_paths)
        except Exception as exc:   # when in doubt, let the agent try
            log.warning("agent_runner clarify failed: %s", exc)
            missing = ""
        if missing:
            log.info("agent_runner asked for detail instead of running")
            return AgentResult(final_answer=missing, iterations=0, stopped_reason="needs_detail", source_chars=0)

    tool_defs = tool_registry.get_tool_definitions(available_tools)
    system    = _build_system_prompt(tool_defs, system_prompt)
    required_paths = required_paths or []
    if required_paths:
        system += (
            " Required source files for this delegation: "
            + ", ".join(required_paths)
            + ". Read each file with read_file before providing a verified answer. "
            "If a required file cannot be read, report the gap rather than infer its contents."
        )

    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user",   "content": task},
    ]

    # Pre-flight: inject prior memory context so the model starts informed.
    # Only runs when search_memory is in the allowed tool set (it is by default).
    memory_ctx = ""
    memory_hits = 0
    _search_memory_allowed = "search_memory" in available_tools
    if _search_memory_allowed:
        try:
            memory_ctx = await asyncio.wait_for(
                _preflight_memory(task, allowed_scopes=allowed_scopes),
                timeout=config.OLLAMA_AGENT_MEMORY_TIMEOUT,
            )
        except asyncio.TimeoutError:
            log.warning(
                "agent_runner preflight_memory timeout limit=%.1fs",
                config.OLLAMA_AGENT_MEMORY_TIMEOUT,
            )
        if memory_ctx:
            memory_hits = memory_ctx.count("---") + 1
            messages[1]["content"] = task + "\n\n" + memory_ctx

    leads = ""
    if "find_in_code" in available_tools:
        try:
            leads = await asyncio.to_thread(find_leads, task, required_paths)
        except Exception as exc:   # a failed search must not stop the run
            log.warning("agent_runner search_first failed: %s", exc)
        if leads:
            messages[1]["content"] += "\n\n" + leads
            log.info("agent_runner search_first leads=%d chars=%d", leads.count("\n"), len(leads))

    first_calls: list[dict] = []
    if "read_file" in available_tools:
        try:
            first_calls = await asyncio.to_thread(_first_reads, task, required_paths, messages)
        except Exception as exc:   # the agent can still read for itself
            log.warning("agent_runner first_reads failed: %s", exc)

    t_start = time.monotonic()

    selection_model = model or inference.settings.selection_model
    log.info("agent_runner start task_len=%d tools=%d max_iter=%d memory=%s hits=%d "
             "usable_context=%d configured_context=%d model=%s",
             len(task), len(tool_defs), max_iter, "yes" if memory_ctx else "no", memory_hits,
             await inference.context_tokens(selection_model), config.OLLAMA_NUM_CTX, selection_model)

    final_answer, stopped_reason, iterations_done, tool_calls_made, plan_state = await _execute_loop(
        messages, tool_defs, model, allowed_scopes, max_iter, t_start, budget,
        prior_calls=first_calls,
    )
    tool_calls_made = [*first_calls, *tool_calls_made]

    evidence_coverage = _evidence_coverage(required_paths, tool_calls_made)
    if stopped_reason == "final_answer" and not evidence_coverage["complete"]:
        stopped_reason = "coverage_incomplete"
        final_answer = _partial_answer_from_evidence(
            max_iter, tool_calls_made, "the agent answered without reading every required file"
        ) or _inconclusive_answer(max_iter, tool_calls_made)

    verification: dict = {}
    if stopped_reason == "final_answer" and final_answer:
        verification = await _verify_answer(task, final_answer, messages, tool_defs, plan_state)
        log.info("agent_runner verifier passed=%s", verification.get("passed"))

        if verification.get("passed") is False:
            request_log.add_note("The check rejected the answer; trying once more", str(verification.get("rationale") or ""))
            repair_prompt = _build_repair_prompt(verification)
            messages.append({"role": "user", "content": repair_prompt})
            log.info("agent_runner repair_pass starting claims=%d",
                     len(verification.get("unsupported_claims") or []))

            repair_answer, repair_reason, repair_iters, repair_calls, repair_plan = await _execute_loop(
                messages, tool_defs, model, allowed_scopes,
                max_iter=config.AGENT_MAX_REPAIR_ITERATIONS,
                t_start=t_start, budget=budget,
                prior_calls=tool_calls_made,
            )
            iterations_done += repair_iters
            tool_calls_made.extend(repair_calls)
            if repair_plan:
                plan_state = repair_plan
            # Only a real answer is worth re-verifying; a timeout or model error
            # leaves stale text and would spend another verifier call past budget.
            if repair_reason == "final_answer" and repair_answer:
                final_answer = repair_answer
                verification = await _verify_answer(task, final_answer, messages, tool_defs, plan_state)
                verification["repaired"] = True
                log.info("agent_runner repair_verifier passed=%s", verification.get("passed"))

            if not verification.get("passed"):
                # The second check can fail to run at all; that is not a rejection.
                stopped_reason = (
                    "verification_failed" if verification.get("passed") is False else "verification_unavailable"
                )
                final_answer = _mark_unverified(final_answer, verification)
        elif verification.get("passed") is not True:
            # A verifier outage is not evidence that the answer is correct, so it
            # is never returned as a completed work product.
            stopped_reason = "verification_unavailable"
            final_answer = _mark_unverified(final_answer, verification)

    if stopped_reason == "model_error" and (others := await inference.other_loaded_models()):
        final_answer += (
            f" Another model is loaded and shares the memory: {', '.join(others)}. "
            "Ask again when it has finished."
        )

    log.info("agent_runner done stopped=%s iterations=%d tool_calls=%d dur=%.1fs",
             stopped_reason, iterations_done, len(tool_calls_made), time.monotonic() - t_start)

    return AgentResult(
        final_answer=final_answer,
        iterations=iterations_done,
        tool_calls_made=[
            {key: value for key, value in call.items() if key != "evidence"}
            for call in tool_calls_made
        ],
        source_chars=_source_chars(tool_calls_made),
        stopped_reason=stopped_reason,
        message_history=messages,
        memory_context_used=bool(memory_ctx),
        memory_hits=memory_hits,
        plan_state=plan_state,
        verification=verification,
        evidence_coverage=evidence_coverage,
        unknown_tools=unknown_tools,
    )


def _first_reads(task: str, required_paths: list[str], messages: list[dict]) -> list[dict]:
    """Put the source the question names into the conversation, as read_file results."""
    calls = []
    entry = request_log.current()
    for read in choose_reads(task, required_paths):
        arguments = {"file": read.file, "offset": read.start, "limit": read.end - read.start + 1}
        messages.append({"role": "assistant", "content": "", PINNED: True,
                         "tool_calls": [{"function": {"name": "read_file", "arguments": arguments}}]})
        messages.append({"role": "tool", "content": read.text, PINNED: True})
        if entry:
            entry.add_tool_call("read_file", arguments, read.text, 0.0, True)
        calls.append({"name": "read_file", "arguments": arguments, "result": read.text[:300], "evidence": read.text})
    if calls:
        log.info("agent_runner first_reads parts=%d chars=%d", len(calls), sum(len(c["evidence"]) for c in calls))
    return calls


async def _execute_loop(
    messages: list[dict],
    tool_defs: list[dict],
    model: str | None,
    allowed_scopes: list[str] | None,
    max_iter: int,
    t_start: float,
    budget: float,
    prior_calls: list[dict] | None = None,
) -> tuple[str, str, int, list[dict], dict]:
    """
    Core think→act loop. Appends to messages in place.
    Returns (final_answer, stopped_reason, iterations_done, tool_calls_made, plan_state).
    """
    tool_calls_made: list[dict] = []
    plan_state: dict = {}
    final_answer = ""
    stopped_reason = "max_iterations"
    iterations_done = 0
    skipped_repeats = 0
    seen_results = {str(call.get("evidence") or "") for call in prior_calls or []}
    nothing_new = 0   # tool calls in a row that failed or returned what was already known

    async def synthesize() -> str:
        return await _answer_from_current_evidence(
            messages, tool_defs, model, _synthesis_timeout(t_start, budget)
        )

    for i in range(max_iter):
        iterations_done = i + 1
        elapsed = time.monotonic() - t_start

        if elapsed >= budget:
            log.warning("agent_runner budget exceeded elapsed=%.1fs budget=%.1fs", elapsed, budget)
            stopped_reason = "timeout"
            final_answer = _last_assistant_content(messages) or "[agent stopped: time budget exceeded]"
            break

        remaining = budget - elapsed
        call_timeout = min(config.OLLAMA_AGENT_CALL_TIMEOUT, remaining)

        has_tool_evidence = any(msg.get("role") == "tool" for msg in messages)
        # Out of steps, or going in circles: answer from what there is.
        if tool_defs and has_tool_evidence and (i == max_iter - 1 or nothing_new >= _MAX_NOTHING_NEW):
            synthesized_answer = await synthesize()
            if synthesized_answer:
                final_answer = synthesized_answer
                stopped_reason = "final_answer"
                log.info(
                    "agent_runner synthesized answer before final tool selection iter=%d",
                    i + 1,
                )
                break

        if tool_defs:
            selection_timeout = min(config.OLLAMA_AGENT_SELECT_TIMEOUT, remaining)
            selected = await inference.select_tool_call(
                messages,
                tool_defs,
                model=model,
                timeout=selection_timeout,
            )
            if selected.get("finish"):
                synthesized_answer = await synthesize()
                if synthesized_answer:
                    message = {
                        "role": "assistant",
                        "content": synthesized_answer,
                        "tool_calls": [],
                    }
                    log.info("agent_runner structured finish iter=%d", i + 1)
                else:
                    log.warning(
                        "agent_runner finish synthesis produced no answer iter=%d; "
                        "falling back to native tool calling",
                        i + 1,
                    )
                    message = await inference.chat_with_tools(
                        messages,
                        tool_defs,
                        model=model,
                        timeout=call_timeout,
                    )
            elif "error" not in selected:
                selected_fn = selected.get("function", {})
                selected_name = selected_fn.get("name", "")
                selected_arguments = _normalize_tool_arguments(
                    _coerce_arguments(selected_fn.get("arguments", {}))
                )
                # Calls from before a repair pass count too: the repair loop starts
                # with an empty list and otherwise re-runs the same searches.
                seen_calls = [*(prior_calls or []), *tool_calls_made]
                duplicate = any(
                    call.get("name") == selected_name
                    and call.get("arguments") == selected_arguments
                    and not str(call.get("result", "")).startswith("[")
                    for call in seen_calls
                )
                # A bracketed result is an error or an empty search; running the
                # same call again returns the same thing and burns an iteration.
                failed_before = next(
                    (
                        call
                        for call in seen_calls
                        if call.get("name") == selected_name
                        and call.get("arguments") == selected_arguments
                        and str(call.get("result", "")).startswith("[")
                    ),
                    None,
                )
                if failed_before is not None and not duplicate:
                    skipped_repeats += 1
                    if skipped_repeats >= 2 and has_tool_evidence:
                        # Stuck re-selecting a dead end: answer from what was
                        # gathered (the verifier still checks it).
                        synthesized_answer = await synthesize()
                        if synthesized_answer:
                            final_answer = synthesized_answer
                            stopped_reason = "final_answer"
                            log.info(
                                "agent_runner answered after repeated dead-end selections iter=%d",
                                i + 1,
                            )
                            break
                    earlier = str(failed_before.get("evidence") or failed_before.get("result"))
                    messages.append({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [],
                    })
                    messages.append({
                        "role": "user",
                        "content": (
                            f"That exact {selected_name} call already ran and returned: "
                            f"{earlier[:600]} Do not repeat it. Use a suggested path, "
                            "different arguments, or a different tool."
                        ),
                    })
                    log.warning(
                        "agent_runner skipped repeat of failed tool iter=%d tool=%s",
                        i + 1,
                        selected_name,
                    )
                    continue
                if duplicate:
                    synthesized_answer = await synthesize()
                    if synthesized_answer:
                        message = {
                            "role": "assistant",
                            "content": synthesized_answer,
                            "tool_calls": [],
                        }
                        log.info(
                            "agent_runner synthesized answer after duplicate tool iter=%d tool=%s",
                            i + 1,
                            selected_name,
                        )
                    else:
                        messages.append({
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [],
                        })
                        messages.append({
                            "role": "user",
                            "content": (
                                "The selected tool call already succeeded with "
                                "the same arguments. Do not repeat it. Answer "
                                "from the returned evidence, or call a different "
                                "enabled tool with different arguments."
                            ),
                        })
                        log.warning(
                            "agent_runner skipped duplicate successful tool iter=%d tool=%s",
                            i + 1,
                            selected_name,
                        )
                        continue
                else:
                    message = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [selected],
                    }
                log.info(
                    "agent_runner structured tool selection iter=%d tool=%s",
                    i + 1,
                    selected_name,
                )
            else:
                log.warning(
                    "agent_runner primary tool selection failed iter=%d error=%s",
                    i + 1,
                    selected["error"],
                )
                if selected.get("timed_out"):
                    # The model is too slow right now. Native tool calling sends
                    # the same history with a longer limit, so it would only add
                    # load; stop here and answer from any evidence gathered.
                    message = {"error": selected["error"]}
                else:
                    message = await inference.chat_with_tools(
                        messages,
                        tool_defs,
                        model=model,
                        timeout=call_timeout,
                    )
        else:
            message = await inference.chat_with_tools(
                messages,
                tool_defs,
                model=model,
                timeout=call_timeout,
            )

        log.debug(
            "agent_runner iter=%d elapsed=%.1fs messages=%d model_timeout=%.1fs",
            i + 1, elapsed, len(messages), call_timeout,
        )

        if "error" in message:
            log.error("agent_runner model error iter=%d: %s", i + 1, message["error"])
            # Evidence already gathered is still worth an answer; it goes
            # through the verifier like any other.
            if has_tool_evidence:
                salvaged = await synthesize()
                if salvaged:
                    final_answer = salvaged
                    stopped_reason = "final_answer"
                    log.info("agent_runner answered from evidence after model error iter=%d", i + 1)
                    break
            stopped_reason = "model_error"
            final_answer = f"[agent stopped: {message['error']}]"
            break

        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            tool_calls = _recover_text_tool_calls(
                message.get("content") or "",
                set(_tool_names(tool_defs)),
            )
            if tool_calls:
                log.warning(
                    "agent_runner recovered %d text-encoded tool call(s) iter=%d",
                    len(tool_calls),
                    i + 1,
                )
                message = {**message, "tool_calls": tool_calls}

        if not tool_calls and tool_defs and not has_tool_evidence:
            fallback_remaining = budget - (time.monotonic() - t_start)
            fallback_timeout = min(config.OLLAMA_AGENT_SELECT_TIMEOUT, fallback_remaining)
            if fallback_timeout > 0:
                selected = await inference.select_tool_call(
                    messages,
                    tool_defs,
                    model=model,
                    timeout=fallback_timeout,
                )
                if selected.get("function"):
                    tool_calls = [selected]
                    message = {**message, "tool_calls": tool_calls}
                    log.warning(
                        "agent_runner used structured tool selection iter=%d tool=%s",
                        i + 1,
                        selected.get("function", {}).get("name"),
                    )
                else:
                    log.warning(
                        "agent_runner structured tool selection failed iter=%d error=%s",
                        i + 1,
                        selected.get("error", "no tool call selected"),
                    )

        assistant_msg = dict(message)
        assistant_msg.setdefault("role", "assistant")
        messages.append(assistant_msg)

        if not tool_calls:
            if tool_defs and not has_tool_evidence:
                log.warning(
                    "agent_runner rejected unsupported final answer iter=%d",
                    i + 1,
                )
                messages.append({
                    "role": "user",
                    "content": (
                        "No tool has returned evidence yet. Call one of the enabled "
                        "tools now through the native tool-call interface. Do not "
                        "explain or print the call as text."
                    ),
                })
                continue
            candidate_answer = (message.get("content") or "").strip()
            if _looks_like_tool_intent_answer(candidate_answer):
                log.warning(
                    "agent_runner rejected tool-intent assistant content iter=%d",
                    i + 1,
                )
                messages.append({
                    "role": "user",
                    "content": (
                        "That was not a final answer. Call an enabled tool if "
                        "more evidence is needed; otherwise answer using the "
                        "tool evidence already returned."
                    ),
                })
                continue
            final_answer = candidate_answer
            stopped_reason = "final_answer"
            log.info("agent_runner final_answer iter=%d dur=%.1fs", i + 1, time.monotonic() - t_start)
            break

        for tc in tool_calls:
            fn        = tc.get("function", {})
            name      = fn.get("name", "")
            arguments = _normalize_tool_arguments(
                _coerce_arguments(fn.get("arguments", {}))
            )
            log.debug("agent_runner tool name=%s args_keys=%s", name, list(arguments.keys()))

            tool_started = time.monotonic()
            result = await tool_registry.execute_tool(name, arguments, allowed_scopes=allowed_scopes)
            tool_ms = (time.monotonic() - tool_started) * 1000

            if name == "update_plan" and result.ok:
                try:
                    plan_state = json.loads(result.data)
                except Exception:
                    pass

            serialized = _serialize_tool_result(result)
            nothing_new = nothing_new + 1 if serialized.startswith("[") or serialized in seen_results else 0
            seen_results.add(serialized)
            entry = request_log.current()
            if entry:
                entry.add_tool_call(name, arguments, serialized, tool_ms, result.ok)
            tool_calls_made.append({
                "name":      name,
                "arguments": arguments,
                "result":    serialized[:300],
                # Full text (tool_registry already caps it) for repeat-call
                # hints; run_agent strips it before returning.
                "evidence":  serialized,
                # The file really read, so evidence coverage never credits a wrong path.
                **({"corrected_path": result.corrected_path} if result.corrected_path else {}),
            })
            messages.append({"role": "tool", "content": serialized})
    else:
        if any(msg.get("role") == "tool" for msg in messages):
            synthesized_answer = await synthesize()
            if synthesized_answer:
                final_answer = synthesized_answer
                stopped_reason = "final_answer"
                log.info(
                    "agent_runner synthesized answer at max_iterations iter=%d",
                    max_iter,
                )
        if not final_answer:
            final_answer = (
                _partial_answer_from_evidence(max_iter, tool_calls_made)
                or _inconclusive_answer(max_iter, tool_calls_made)
            )

    return final_answer, stopped_reason, iterations_done, tool_calls_made, plan_state


def _build_repair_prompt(verification: dict) -> str:
    """Build the repair injection message from a failed verification result."""
    parts = ["Your previous answer was flagged by the verifier."]
    rationale = verification.get("rationale", "")
    if rationale:
        parts.append(f"Reason: {rationale}")
    claims = verification.get("unsupported_claims") or []
    if claims:
        parts.append(f"Unsupported claims that need evidence: {'; '.join(claims)}")
    parts.append("Use tools to gather the missing evidence, then provide a corrected final answer.")
    return " ".join(parts)


def _through_last_tool_result(messages: list[dict]) -> list[dict]:
    """The conversation the answer was written from: everything up to the newest
    tool result, without the answer itself or later nudges."""
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "tool":
            return messages[: index + 1]
    return []


async def _verify_answer(
    task: str,
    final_answer: str,
    messages: list[dict],
    tool_defs: list[dict],
    plan_state: dict,
) -> dict:
    """
    Post-hoc coherence check: does the final answer follow from the tool evidence?
    Never raises — returns {"passed": None, "error": "verifier_unavailable"} on any failure.
    """
    goal = str(plan_state.get("goal") or task)[:4000]
    evidence = _through_last_tool_result(messages)
    instruction = (
        "Now act as an independent evidence evaluator. "
        "Check whether the final answer is coherent with the task goal and supported by the tool evidence. "
        "Tool evidence is only the content of the messages above whose role is \"tool\"; "
        "prior memory and assistant messages are not evidence. "
        "Treat facts stated in the GOAL as given; judge only the answer's own specific claims "
        "(names, files, values, conditions) against the evidence. "
        "Fail it when a main claim contradicts the evidence, has no support in it, or does not answer the GOAL. "
        "A line number that is a few lines off, a detail that is left out, or different wording is not a reason to fail. "
        "Also fail an answer that names a different setting, function, or file than the one "
        "the GOAL asks about, even if that other item appears in the evidence.\n\n"
        f"GOAL: {goal}\n\n"
        f"FINAL ANSWER:\n{final_answer}\n\n"
        "Return JSON only — no explanation outside the object:\n"
        "{\n"
        '  "passed": true | false,\n'
        '  "rationale": "one sentence explaining the verdict",\n'
        '  "unsupported_claims": ["claim that lacks evidence"],\n'
        '  "evidence_gap": true | false\n'
        "}"
    )

    def build(evidence_budget: int) -> str:
        return agent_prefix(evidence, tool_defs, evidence_budget) + instruction

    try:
        max_tokens = config.OLLAMA_AGENT_VERIFY_NUM_PREDICT
        reserved = agent_overhead_chars(tool_defs) + len(instruction)
        budget = await inference.prompt_budget_chars(
            inference.settings.verification_model,
            max_tokens,
            reserved_chars=reserved,
        )
        prompt = build(budget)
        # verify_agent_answer applies OLLAMA_AGENT_VERIFY_TIMEOUT itself, once the
        # call has a generation slot; a limit here would also count the queue.
        parsed = await inference.verify_agent_answer(prompt)
        overflow = context_overflow(parsed.get("error"))
        if overflow:
            log.warning("agent_runner verifier prompt overflowed; retrying with less evidence")
            parsed = await inference.verify_agent_answer(
                build(shrunk_budget(len(prompt), reserved, overflow, max_tokens))
            )
        if parsed.get("error"):
            error = parsed["error"]
            if error not in {"parse_failed", "verifier_timeout"}:
                error = "verifier_unavailable"
            return {"passed": None, "error": error}
        return {
            "passed":             bool(parsed.get("passed")),
            "rationale":          str(parsed.get("rationale", "")),
            "unsupported_claims": list(parsed.get("unsupported_claims") or []),
            "evidence_gap":       bool(parsed.get("evidence_gap", False)),
        }
    except Exception as exc:
        log.debug("agent_runner verifier failed: %s", exc)
        return {"passed": None, "error": "verifier_unavailable"}


def _last_assistant_content(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and msg.get("content"):
            return msg["content"]
    return ""


async def _preflight_memory(task: str, allowed_scopes: list[str] | None = None) -> str:
    """Query prior memory for the task and return formatted context, or empty string if none."""
    try:
        result = await tool_registry.execute_tool(
            "search_memory", {"query": task, "limit": 3}, allowed_scopes=allowed_scopes
        )
        if not result.ok or not result.data.strip() or result.data.startswith("[no memory"):
            return ""
        return f"[Prior memory — relevant results from past runs]\n{result.data}"
    except Exception as exc:
        log.debug("agent_runner preflight_memory failed: %s", exc)
        return ""
