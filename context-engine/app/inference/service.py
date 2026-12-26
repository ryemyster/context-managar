"""Provider-neutral inference service and task-role routing."""

import asyncio
import copy
import json
import re
import time
from contextlib import asynccontextmanager

import httpx

from .. import config as app_config, request_log
from ..logger import log
from ..metrics import metrics
from .config import InferenceConfig, load_inference_config
from .factory import create_provider
from .models import ChatRequest, EmbeddingBatchRequest, EmbeddingRequest, GenerationRequest
from .provider import InferenceProvider

# Prompt budgeting for agent calls. Measured prompts ran 4.6-5.0 characters per
# token; budgeting at 3.5 leaves room for code-heavy text that tokenizes worse.
_CHARS_PER_TOKEN = 3.5
_TEMPLATE_TOKENS = 256      # chat template, role markers, response priming
_MIN_PROMPT_CHARS = 1500
PINNED = "pinned"           # marks messages that stay in view when history is trimmed; never sent to a model
_TRIM_TO = 0.6              # share of the history budget kept after an overflow
_CONTEXT_OVERFLOW = re.compile(
    r"request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)"
)


# Every agent step (select, answer, verify) sends this system message and the
# same tools + conversation text, and puts its own instruction last. The steps
# then share one long prompt prefix that Ollama reuses from cache instead of
# re-reading the evidence (~7 ms per token on a 16 GB M3).
_AGENT_SYSTEM = (
    "You are one step of a read-only repository analysis agent. The user message "
    "lists the enabled tools, then the conversation and tool evidence so far, and "
    "ends with the instruction for this step. Follow only that final instruction."
)


def context_overflow(error: object) -> tuple[int, int] | None:
    """(requested, available) tokens when an error says the prompt overflowed."""
    match = _CONTEXT_OVERFLOW.search(str(error or ""))
    return (int(match.group(1)), int(match.group(2))) if match else None


def shrunk_budget(
    prompt_chars: int,
    reserved_chars: int,
    overflow: tuple[int, int],
    max_tokens: int,
) -> int:
    """Variable-content budget for a retry after an overflow.

    Uses the rejected prompt's own characters per token: of its prompt_chars,
    reserved_chars were fixed text, the rest was variable content, and the
    variable part must lose the excess tokens plus room for the output.
    """
    requested, available = overflow
    chars_per_token = prompt_chars / max(requested, 1)
    allowed_tokens = available - max_tokens - _TEMPLATE_TOKENS
    excess_chars = int((requested - allowed_tokens) * chars_per_token * 1.2)
    used_variable = max(0, prompt_chars - reserved_chars)
    return max(_MIN_PROMPT_CHARS, used_variable - excess_chars)


class InferenceService:
    def __init__(self, settings: InferenceConfig | None = None):
        self.settings = settings or load_inference_config()
        self.generation_provider: InferenceProvider = create_provider(
            self.settings.generation
        )
        if self.settings.embedding == self.settings.generation:
            self.embedding_provider = self.generation_provider
        else:
            self.embedding_provider = create_provider(self.settings.embedding)
        # Smallest context an overflow error reported per model; used when the
        # server cannot say what it loaded.
        self._context_limits: dict[str, int] = {}
        self._generation_slots = asyncio.Semaphore(app_config.INFERENCE_GENERATION_CONCURRENCY)

    def busy(self) -> bool:
        """True while a generation runs or waits, so background work can hold back."""
        return self._generation_slots.locked()

    @asynccontextmanager
    async def _generation_slot(self, role: str):
        """Hold one generation slot. Time spent waiting for it is logged and is
        not part of the call's timeout or recorded duration."""
        queued = time.monotonic()
        async with self._generation_slots:
            waited = time.monotonic() - queued
            entry = request_log.current()
            if entry:
                entry.queue_ms += waited * 1000
            if waited >= 1:
                log.info("inference %s waited %.1fs for a generation slot", role, waited)
            yield

    async def generate(
        self,
        prompt: str,
        response_schema: dict | None = None,
    ) -> str:
        """Fast-role generation. Pass response_schema when the caller parses JSON:
        without it, smaller models intermittently emit malformed JSON."""
        request = GenerationRequest(
            prompt=prompt,
            model=self.settings.fast_model,
            timeout=app_config.OLLAMA_TIMEOUT,
            temperature=0.1,
            max_tokens=(
                app_config.OLLAMA_JSON_NUM_PREDICT
                if response_schema
                else app_config.OLLAMA_NUM_PREDICT
            ),
            context_window=app_config.OLLAMA_NUM_CTX,
            response_schema=response_schema,
        )
        return await self._generate(request, "generate")

    async def generate_reasoning(
        self,
        prompt: str,
        response_schema: dict | None = None,
    ) -> str:
        request = GenerationRequest(
            prompt=prompt,
            model=self.settings.reasoning_model,
            timeout=app_config.OLLAMA_REASON_TIMEOUT,
            temperature=0.2,
            max_tokens=app_config.OLLAMA_REASON_PREDICT,
            context_window=app_config.OLLAMA_NUM_CTX,
            response_schema=response_schema,
        )
        return await self._generate(request, "reasoning")

    async def _generate(self, request: GenerationRequest, role: str) -> str:
        async with self._generation_slot(role):
            return await self._generate_now(request, role)

    async def _generate_now(self, request: GenerationRequest, role: str) -> str:
        log.debug(
            "inference %s provider=%s model=%s prompt_len=%d",
            role,
            self.generation_provider.name,
            request.model,
            len(request.prompt),
        )
        started = time.monotonic()
        try:
            result = await self.generation_provider.generate(request)
            duration_ms = (time.monotonic() - started) * 1000
            metrics.record_inference(
                operation=role,
                provider=self.generation_provider.name,
                model=request.model,
                duration_ms=duration_ms,
                outcome="success",
            )
            log.debug(
                "inference %s done provider=%s dur=%.2fs response_len=%d",
                role,
                self.generation_provider.name,
                duration_ms / 1000,
                len(result),
            )
            return result
        except httpx.TimeoutException:
            duration_ms = (time.monotonic() - started) * 1000
            metrics.record_inference(
                operation=role,
                provider=self.generation_provider.name,
                model=request.model,
                duration_ms=duration_ms,
                outcome="timeout",
            )
            log.warning(
                "inference %s timeout provider=%s model=%s dur=%.2fs",
                role,
                self.generation_provider.name,
                request.model,
                duration_ms / 1000,
            )
            qualifier = "reasoning " if role == "reasoning" else ""
            return f"[timeout — {qualifier}prompt may be too long, try a smaller path]"
        except Exception as exc:
            duration_ms = (time.monotonic() - started) * 1000
            metrics.record_inference(
                operation=role,
                provider=self.generation_provider.name,
                model=request.model,
                duration_ms=duration_ms,
                outcome="error",
            )
            log.error("inference %s error: %s", role, exc)
            return f"[model error: {exc}]"

    async def embed(self, text: str) -> list[float] | None:
        return await self._embed(
            "embed",
            lambda: self.embedding_provider.embed(
                EmbeddingRequest(
                    text=text,
                    model=self.settings.embedding_model,
                    timeout=app_config.OLLAMA_EMBED_TIMEOUT,
                )
            ),
        )

    async def embed_batch(self, texts: list[str]) -> list[list[float]] | None:
        """One vector per text in order, or None when the batch failed."""
        vectors = await self._embed(
            "embed_batch",
            lambda: self.embedding_provider.embed_batch(
                EmbeddingBatchRequest(
                    texts=texts,
                    model=self.settings.embedding_model,
                    timeout=app_config.OLLAMA_EMBED_TIMEOUT,
                )
            ),
        )
        if vectors is not None and len(vectors) != len(texts):
            log.warning("inference embed_batch returned %d vectors for %d texts", len(vectors), len(texts))
            return None
        return vectors

    async def _embed(self, operation: str, call):
        started = time.monotonic()
        outcome = "error"
        try:
            result = await call()
            outcome = "success"
            return result
        except httpx.TimeoutException as exc:
            outcome = "timeout"
            log.warning("inference %s timeout: %s", operation, exc)
            return None
        except Exception as exc:
            log.warning("inference %s failed: %s", operation, exc)
            return None
        finally:
            metrics.record_inference(
                operation=operation,
                provider=self.embedding_provider.name,
                model=self.settings.embedding_model,
                duration_ms=(time.monotonic() - started) * 1000,
                outcome=outcome,
            )

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str | None = None,
        timeout: float | None = None,
        response_schema: dict | None = None,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> dict:
        async with self._generation_slot("chat"):
            return await self._chat_now(
                messages, tools, model, timeout, response_schema, temperature, max_tokens
            )

    async def _chat_now(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        model: str | None,
        timeout: float | None,
        response_schema: dict | None,
        temperature: float,
        max_tokens: int | None,
    ) -> dict:
        request_timeout = timeout or app_config.OLLAMA_AGENT_CALL_TIMEOUT
        started = time.monotonic()
        try:
            response = await self.generation_provider.chat(
                ChatRequest(
                    messages=messages,
                    tools=tools or [],
                    model=model or self.settings.agent_model,
                    timeout=request_timeout,
                    response_schema=response_schema,
                    temperature=temperature,
                    max_tokens=max_tokens or app_config.OLLAMA_AGENT_NUM_PREDICT,
                    context_window=app_config.OLLAMA_NUM_CTX,
                )
            )
            metrics.record_inference(
                operation="chat",
                provider=self.generation_provider.name,
                model=model or self.settings.agent_model,
                duration_ms=(time.monotonic() - started) * 1000,
                outcome="success",
            )
            return response
        except httpx.TimeoutException:
            metrics.record_inference(
                operation="chat",
                provider=self.generation_provider.name,
                model=model or self.settings.agent_model,
                duration_ms=(time.monotonic() - started) * 1000,
                outcome="timeout",
            )
            return {"error": f"timeout after {request_timeout:.0f}s — model took too long"}
        except Exception as exc:
            metrics.record_inference(
                operation="chat",
                provider=self.generation_provider.name,
                model=model or self.settings.agent_model,
                duration_ms=(time.monotonic() - started) * 1000,
                outcome="error",
            )
            overflow = context_overflow(exc)
            if overflow:
                self._context_limits[model or self.settings.agent_model] = overflow[1]
            log.error("inference chat error: %s", exc)
            return {"error": str(exc)}

    async def context_tokens(self, model: str) -> int:
        """Context the model can actually use.

        Prefers what the server reports it loaded: Ollama falls back to a smaller
        context than num_ctx when the requested one does not fit in memory.
        Then the smallest size an overflow error reported, then OLLAMA_NUM_CTX.
        """
        configured = app_config.OLLAMA_NUM_CTX
        probe = getattr(self.generation_provider, "loaded_context", None)
        loaded = None
        if probe is not None:
            try:
                loaded = await probe(model)
            except Exception as exc:
                log.debug("inference context probe failed: %s", exc)
        if loaded:
            self._context_limits[model] = loaded
            return min(configured, loaded)
        learned = self._context_limits.get(model)
        return min(configured, learned) if learned else configured

    async def prompt_budget_chars(
        self,
        model: str,
        max_tokens: int,
        reserved_chars: int = 0,
    ) -> int:
        """Characters of variable prompt content that fit beside max_tokens of output."""
        usable = await self.context_tokens(model) - max_tokens - _TEMPLATE_TOKENS
        return max(_MIN_PROMPT_CHARS, int(usable * _CHARS_PER_TOKEN) - reserved_chars)

    async def _chat_fitting(
        self,
        build,
        *,
        model: str,
        max_tokens: int,
        reserved_chars: int = 0,
        **chat_kwargs,
    ) -> dict:
        """chat() with messages built for the current context budget.

        build(budget_chars) returns the messages. When the server still reports
        an overflow (the estimate is approximate, or the model reloaded with a
        smaller context), rebuild once with a smaller budget.
        """
        budget = await self.prompt_budget_chars(model, max_tokens, reserved_chars)
        built = build(budget)
        message = await self.chat(built, model=model, max_tokens=max_tokens, **chat_kwargs)
        overflow = context_overflow(message.get("error"))
        if overflow:
            sent_chars = len(json.dumps(built)) + len(json.dumps(chat_kwargs.get("tools") or []))
            smaller = shrunk_budget(sent_chars, reserved_chars, overflow, max_tokens)
            log.warning(
                "inference prompt overflowed the %d-token context (%d tokens); "
                "retrying with %d chars instead of %d",
                overflow[1], overflow[0], smaller, budget,
            )
            message = await self.chat(build(smaller), model=model, max_tokens=max_tokens, **chat_kwargs)
        return message

    async def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str | None = None,
        timeout: float | None = None,
    ) -> dict:
        request_log.set_step("Choose the next step")
        return await self._chat_fitting(
            lambda budget: _fit_native_messages(messages, budget),
            model=model or self.settings.selection_model,
            max_tokens=app_config.OLLAMA_AGENT_NUM_PREDICT,
            reserved_chars=len(json.dumps(tools)),
            tools=tools,
            timeout=timeout,
        )

    async def select_tool_call(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str | None = None,
        timeout: float | None = None,
    ) -> dict:
        """Choose the next agent step with a schema-constrained response.

        Returns {"function": {"name", "arguments"}} for a tool call,
        {"finish": True} when the model judges the gathered evidence sufficient,
        or {"error": ...} (with "timed_out" when the model ran out of time). Finishing is offered only after a tool has returned
        evidence. Selection never writes the answer: the caller synthesizes it
        separately, because free-text answers inside this token-capped object
        were cut off mid-string and left the JSON unparseable.
        """
        compact_tools = _compact_tools(tools)
        names = [tool["name"] for tool in compact_tools]
        if not names:
            return {"error": "no enabled tools"}
        has_evidence = any(message.get("role") == "tool" for message in messages)
        if has_evidence:
            rule = (
                "Use finish only when the tool evidence already contains the specific "
                "facts the task asks for; a file listing or a search hit alone is rarely "
                "enough. Otherwise use call_tool to gather what is missing."
            )
        else:
            rule = "No tool has returned evidence yet, so call the tool that will gather it."
            if "read_file" in names:
                rule += " When the task names a specific file path, call read_file on that path."
        instruction = (
            f"Choose the next action. {rule} "
            "Never repeat an identical successful tool call. "
            "Return only the JSON object required by the response schema."
        )

        def build(budget: int) -> list[dict]:
            return _agent_step(agent_prefix(messages, tools, budget), instruction)

        schema = _selection_schema(compact_tools, allow_finish=has_evidence)
        request_timeout = timeout or app_config.OLLAMA_AGENT_SELECT_TIMEOUT
        request_log.set_step("Choose the next step")
        message = await self._chat_fitting(
            build,
            model=model or self.settings.selection_model,
            max_tokens=200,
            reserved_chars=agent_overhead_chars(tools) + len(instruction),
            timeout=request_timeout,
            response_schema=schema,
            temperature=0,
        )
        if message.get("error"):
            error = message["error"]
            if str(error).startswith("timeout after"):
                return {
                    "error": (
                        "structured tool selection timed out after "
                        f"{request_timeout:.0f}s"
                    ),
                    "timed_out": True,
                }
            return {"error": error}
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            call = tool_calls[0]
            function = call.get("function") if isinstance(call, dict) else {}
            raw_name = str(function.get("name") or "")
            name = raw_name.rsplit(".", 1)[-1]
            arguments = function.get("arguments") or {}
            if name in names and isinstance(arguments, dict):
                return {"function": {"name": name, "arguments": arguments}}
        parsed = parse_json_response(str(message.get("content") or ""))
        # "final_answer" is the pre-anyOf spelling; a provider that ignores the
        # schema may still produce it. Its text is discarded either way.
        if parsed.get("action") in {"finish", "final_answer"} or (
            parsed.get("final_answer") and parsed.get("action") is None
        ):
            if has_evidence:
                return {"finish": True}
            return {"error": "structured selection chose to finish before any tool evidence"}
        nested_tool = parsed.get("tool_call") or parsed.get("tool") or {}
        if isinstance(nested_tool, dict):
            name = parsed.get("name") or nested_tool.get("name")
            # `{}` is a valid argument object (zero-argument tools such as
            # health_check); test presence, not truthiness.
            arguments = (
                parsed["arguments"] if "arguments" in parsed else nested_tool.get("arguments")
            )
        else:
            name = parsed.get("name")
            arguments = parsed.get("arguments")
        if (
            parsed.get("action") not in {"call_tool", None}
            or name not in names
            or not isinstance(arguments, dict)
        ):
            content = str(message.get("content") or "")
            log.warning(
                "inference selection invalid len=%d head=%r tail=%r",
                len(content), content[:160], content[-80:],
            )
            return {"error": "structured tool selection returned an invalid call"}
        return {"function": {"name": name, "arguments": arguments}}

    async def verify_agent_answer(
        self,
        prompt: str,
        model: str | None = None,
        timeout: float | None = None,
    ) -> dict:
        schema = {
            "type": "object",
            "properties": {
                "passed": {"type": "boolean"},
                "rationale": {"type": "string"},
                "unsupported_claims": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "evidence_gap": {"type": "boolean"},
            },
            "required": [
                "passed",
                "rationale",
                "unsupported_claims",
                "evidence_gap",
            ],
            "additionalProperties": False,
        }
        request_log.set_step("Check the answer")
        message = await self.chat(
            _agent_step(prompt, ""),
            model=model or self.settings.verification_model,
            timeout=timeout or app_config.OLLAMA_AGENT_VERIFY_TIMEOUT,
            response_schema=schema,
            temperature=0,
            max_tokens=app_config.OLLAMA_AGENT_VERIFY_NUM_PREDICT,
        )
        if message.get("error"):
            return {
                "error": (
                    "verifier_timeout"
                    if str(message["error"]).startswith("timeout after")
                    else message["error"]
                )
            }
        parsed = parse_json_response(str(message.get("content") or ""))
        if "passed" not in parsed:
            for key in ("supported", "is_supported"):
                if key in parsed:
                    parsed = {
                        "passed": bool(parsed.get(key)),
                        "rationale": str(parsed.get("rationale") or ""),
                        "unsupported_claims": list(parsed.get("unsupported_claims") or []),
                        "evidence_gap": bool(parsed.get("evidence_gap") is True),
                    }
                    break
        return parsed if "passed" in parsed else {"error": "parse_failed"}

    async def answer_from_evidence(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> dict:
        """Write the answer from the evidence gathered so far.

        Pass the run's tools so the prompt prefix matches the selection step.
        """
        instruction = (
            "Now answer the task: the first user message in the conversation above. "
            "Use only the accumulated tool evidence. Be concise. Cite "
            "repository-relative paths, and cite line numbers exactly as the "
            "evidence shows them. State the answer directly without describing your "
            "process. Do not call tools and do not return JSON. "
            "Answer exactly the task. Do not broaden the answer."
        )

        def build(budget: int) -> list[dict]:
            return _agent_step(agent_prefix(messages, tools or [], budget), instruction)

        request_log.set_step("Write the answer")
        message = await self._chat_fitting(
            build,
            model=model or self.settings.fast_model,
            max_tokens=app_config.OLLAMA_AGENT_NUM_PREDICT,
            reserved_chars=agent_overhead_chars(tools or []) + len(instruction),
            timeout=timeout or app_config.OLLAMA_AGENT_CALL_TIMEOUT,
            temperature=0,
        )
        if message.get("error"):
            return {"error": message["error"]}
        if message.get("tool_calls"):
            return {"error": "synthesis returned a tool call"}
        content = str(message.get("content") or "").strip()
        parsed = parse_json_response(content)
        answer = str(parsed.get("final_answer") or "").strip()
        if answer:
            return {"final_answer": answer}
        if content:
            return {"final_answer": content}
        return {"error": "empty final answer"}

    async def list_models(self) -> list[str]:
        return await self.generation_provider.list_models()

    async def list_embedding_models(self) -> list[str]:
        return await self.embedding_provider.list_models()

    async def loaded_embedding_models(self) -> list[str]:
        return await self.embedding_provider.loaded_models()

    async def other_loaded_models(self) -> dict[str, int]:
        """Loaded models that are not this engine's, with their size in bytes.

        They share the memory. When both do not fit, every call here gets slow or times out.
        """
        probe = getattr(self.generation_provider, "loaded_model_sizes", None)
        if probe is None:
            return {}
        settings = self.settings
        ours = {settings.fast_model, settings.reasoning_model, settings.agent_model, settings.selection_model,
                settings.verification_model, settings.embedding_model}
        ours |= {f"{name}:latest" for name in ours}
        return {name: size for name, size in (await probe()).items() if name not in ours}

    @staticmethod
    def parse_json_response(text: str) -> dict:
        return parse_json_response(text)


def _compact_tools(tools: list[dict]) -> list[dict]:
    return [
        {
            "name": tool["function"]["name"],
            "description": tool["function"].get("description", ""),
            "parameters": tool["function"].get("parameters", {}),
        }
        for tool in tools
        if tool.get("function", {}).get("name")
    ]


def agent_overhead_chars(tools: list[dict]) -> int:
    """Characters every agent step spends before any conversation text."""
    return len(json.dumps(_compact_tools(tools), separators=(",", ":"))) + len(_AGENT_SYSTEM) + 100


def agent_prefix(messages: list[dict], tools: list[dict], budget: int) -> str:
    """The prompt text shared by every agent step: tools, then the conversation.

    Must stay byte-identical across steps for the same messages and tools, and
    the conversation may only grow at its end, or Ollama re-reads all of it.
    """
    conversation = _fit_conversation(
        messages,
        min(budget, app_config.AGENT_EVIDENCE_MAX_CHARS),
    )
    return (
        f"Enabled tools:\n{json.dumps(_compact_tools(tools), separators=(',', ':'))}\n\n"
        f"Conversation and evidence:\n{json.dumps(conversation, separators=(',', ':'))}\n\n"
    )


def _agent_step(prefix: str, instruction: str) -> list[dict]:
    return [
        {"role": "system", "content": _AGENT_SYSTEM},
        {"role": "user", "content": prefix + instruction},
    ]


def _render_conversation(messages: list[dict]) -> list[dict]:
    """Compact chat history for a single-prompt model call.

    Assistant tool calls are spelled out ("called read_file {...}") so the model
    knows which file or query produced each following tool result; the native
    message has empty content. Each message is capped slightly above
    AGENT_TOOL_RESULT_MAX_CHARS so a tool result's paging footer survives.
    """
    per_message = app_config.AGENT_TOOL_RESULT_MAX_CHARS + 200
    rendered = []
    for message in messages:
        content = str(message.get("content") or "")
        calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict):
                arguments = function.get("arguments") or {}
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, sort_keys=True)
                calls.append(f"called {function.get('name', '')} {arguments}")
        if calls:
            content = "\n".join([content, *calls]).strip()
        rendered.append({"role": message.get("role", ""), "content": content[:per_message]})
    return rendered


def _newest_within(items: list[dict], budget: int) -> list[dict]:
    """Keep the most recent messages whose content fits the character budget.

    When the history overflows, the oldest messages are dropped until it fills
    _TRIM_TO of the budget, not just enough to fit. The kept part then starts at
    the same message for the next several steps, so Ollama can reuse its cached
    prompt; dropping one message per step made it re-read everything every time.
    The newest message is always kept, cut to the budget if it alone is larger.
    """
    def size(item: dict) -> int:
        return len(item["content"]) + 32

    start = used = 0
    for end, item in enumerate(items):
        used += size(item)
        if used > budget:
            while start < end and used > budget * _TRIM_TO:
                used -= size(items[start])
                start += 1
    kept = items[start:]
    if len(kept) == 1 and size(kept[0]) > budget:
        return [{**kept[0], "content": kept[0]["content"][: max(0, budget - 32)]}]
    return kept


def _fit_conversation(messages: list[dict], budget: int) -> list[dict]:
    """Rendered agent history for one prompt, within budget characters.

    Keeps the agent system prompt when it fits in a quarter of the budget (it
    carries the required-files instruction), then the task (first user
    message), then as many of the newest messages as fit.
    """
    rendered = _render_conversation(messages)
    system_index = 0 if messages and messages[0].get("role") == "system" else None
    task_index = next(
        (i for i, message in enumerate(messages) if message.get("role") == "user"),
        None,
    )
    remaining = budget
    head: list[dict] = []
    if system_index is not None:
        system = rendered[system_index]
        if len(system["content"]) + 32 <= budget // 4:
            head.append(system)
            remaining -= len(system["content"]) + 32
    if task_index is not None:
        task = {**rendered[task_index], "content": rendered[task_index]["content"][: budget // 3]}
        head.append(task)
        remaining -= len(task["content"]) + 32
    kept = {system_index, task_index}
    for i, message in enumerate(messages):
        size = len(rendered[i]["content"]) + 32
        if message.get(PINNED) and size <= remaining - budget // 4:   # leave room for newer messages
            head.append(rendered[i])
            remaining -= size
            kept.add(i)
    others = [r for i, r in enumerate(rendered) if i not in kept]
    tail = _newest_within(others, remaining) if others and remaining > 64 else []
    return head + tail


def _fit_native_messages(messages: list[dict], budget: int) -> list[dict]:
    """Trim native chat history to budget characters.

    Keeps the system prompt and the task, then the newest messages; a tool
    result whose assistant tool call was dropped is dropped with it.
    """
    per_message = app_config.AGENT_TOOL_RESULT_MAX_CHARS + 200

    def capped(message: dict) -> dict:
        message = {key: value for key, value in message.items() if key != PINNED}
        content = message.get("content")
        if isinstance(content, str) and len(content) > per_message:
            return {**message, "content": content[:per_message]}
        return message

    def size(message: dict) -> int:
        return (
            min(len(str(message.get("content") or "")), per_message)
            + len(json.dumps(message.get("tool_calls") or []))
            + 32
        )

    head: list[dict] = []
    start = 0
    if messages and messages[0].get("role") == "system":
        head.append(capped(messages[0]))
        start = 1
    if start < len(messages) and messages[start].get("role") == "user":
        head.append(capped(messages[start]))
        start += 1
    used = sum(size(message) for message in head)
    tail: list[dict] = []
    for message in reversed(messages[start:]):
        if tail and used + size(message) > budget:
            break
        tail.append(capped(message))
        used += size(message)
    tail.reverse()
    while tail and tail[0].get("role") == "tool":
        tail.pop(0)
    return head + tail


def _selection_schema(tools: list[dict], allow_finish: bool) -> dict:
    """Build the next-step schema: one anyOf branch per enabled tool.

    Each branch pins the tool name and uses that tool's own parameter schema,
    so the model cannot pair one tool's name with another's arguments or put
    arbitrary content in "arguments". The finish branch is present only when
    tool evidence exists.

    Top-level anyOf is verified against Ollama; wrapping it in an object made
    the local model choose worse steps. OpenAI-compatible servers may reject
    a top-level anyOf, in which case selection errors and the agent falls back
    to native tool calling.
    """
    branches = []
    for tool in tools:
        parameters = tool.get("parameters")
        arguments = copy.deepcopy(parameters) if isinstance(parameters, dict) and parameters else {
            "type": "object",
        }
        if arguments.get("type") == "object" and "properties" in arguments:
            arguments.setdefault("additionalProperties", False)
        branches.append({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["call_tool"]},
                "name": {"type": "string", "enum": [tool["name"]]},
                "arguments": arguments,
            },
            "required": ["action", "name", "arguments"],
            "additionalProperties": False,
        })
    if allow_finish:
        branches.append({
            "type": "object",
            "properties": {"action": {"type": "string", "enum": ["finish"]}},
            "required": ["action"],
            "additionalProperties": False,
        })
    return {"anyOf": branches}


def parse_json_response(text: str) -> dict:
    """Extract the first JSON object from a model response."""
    stripped = re.sub(r"```(?:json)?\s*", "", text).strip()
    for candidate in (stripped, text):
        try:
            match = re.search(r"\{.*\}", candidate, re.DOTALL)
            if match:
                return json.loads(match.group())
        except Exception:
            continue
    return {}


inference = InferenceService()
