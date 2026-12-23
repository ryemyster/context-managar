"""Focused tests for inference providers and role routing."""

import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app import config
from app.inference.config import InferenceConfig, ProviderConfig, load_inference_config
from app.inference.models import ChatRequest, EmbeddingRequest, GenerationRequest
from app.inference.providers.ollama import OllamaProvider
from app.inference.providers.openai_compatible import OpenAICompatibleProvider
from app.inference.service import InferenceService


def settings(
    generation: str = "ollama",
    embedding: str = "ollama",
) -> InferenceConfig:
    return InferenceConfig(
        generation=ProviderConfig(generation, "https://generation.example", "secret"),
        embedding=ProviderConfig(embedding, "http://localhost:11434"),
        fast_model="fast-model",
        reasoning_model="reason-model",
        agent_model="agent-model",
        selection_model="select-model",
        verification_model="verify-model",
        embedding_model="nomic-embed-text",
    )


def test_blank_new_configuration_falls_back_to_legacy_values(monkeypatch):
    for name in (
        "INFERENCE_GENERATION_PROVIDER",
        "INFERENCE_GENERATION_ENDPOINT",
        "INFERENCE_FAST_MODEL",
        "INFERENCE_EMBEDDING_PROVIDER",
        "INFERENCE_EMBEDDING_ENDPOINT",
        "INFERENCE_EMBEDDING_MODEL",
    ):
        monkeypatch.setenv(name, "")

    loaded = load_inference_config()
    assert loaded.generation.name == "ollama"
    assert loaded.generation.endpoint == config.OLLAMA_HOST.rstrip("/")
    assert loaded.fast_model == config.OLLAMA_MODEL
    assert loaded.embedding.endpoint == config.OLLAMA_HOST.rstrip("/")
    assert loaded.embedding_model == config.OLLAMA_EMBED_MODEL


@pytest.mark.asyncio
async def test_service_routes_generation_and_embeddings_independently():
    service = InferenceService(settings("openai_compatible", "ollama"))
    service.generation_provider.generate = AsyncMock(return_value="generated")
    service.embedding_provider.embed = AsyncMock(return_value=[0.1, 0.2])

    assert await service.generate("prompt") == "generated"
    assert await service.embed("text") == [0.1, 0.2]

    generation = service.generation_provider.generate.await_args.args[0]
    embedding = service.embedding_provider.embed.await_args.args[0]
    assert generation.model == "fast-model"
    assert embedding.model == "nomic-embed-text"


@pytest.mark.asyncio
async def test_service_reasoning_uses_reasoning_role():
    service = InferenceService(settings())
    service.generation_provider.generate = AsyncMock(return_value="analysis")

    assert await service.generate_reasoning("diff") == "analysis"
    request = service.generation_provider.generate.await_args.args[0]
    assert request.model == "reason-model"
    assert request.temperature == 0.2
    assert request.max_tokens == config.OLLAMA_REASON_PREDICT


_EVIDENCE = [
    {"role": "user", "content": "task"},
    {"role": "tool", "content": "file body"},
]

_SELECT_TOOLS = [
    {"type": "function", "function": {
        "name": "read_file",
        "parameters": {
            "type": "object",
            "properties": {"file": {"type": "string"}},
            "required": ["file"],
        },
    }},
    {"type": "function", "function": {
        "name": "grep",
        "parameters": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
            "required": ["pattern"],
        },
    }},
]


@pytest.mark.asyncio
async def test_service_uses_selection_model_for_selector_and_fallback_routes():
    service = InferenceService(settings())
    service.chat = AsyncMock(return_value={"content": '{"action":"finish"}'})
    tools = [{"type": "function", "function": {"name": "read_file"}}]

    result = await service.select_tool_call(_EVIDENCE, tools)
    assert result == {"finish": True}
    assert service.chat.await_args.kwargs["model"] == "select-model"

    await service.chat_with_tools([], tools)
    assert service.chat.await_args.kwargs["model"] == "select-model"


@pytest.mark.asyncio
async def test_selection_schema_has_one_branch_per_tool_and_no_finish_without_evidence():
    service = InferenceService(settings())
    service.chat = AsyncMock(return_value={
        "content": '{"action":"call_tool","name":"grep","arguments":{"pattern":"def x"}}',
    })

    result = await service.select_tool_call([{"role": "user", "content": "task"}], _SELECT_TOOLS)

    assert result == {"function": {"name": "grep", "arguments": {"pattern": "def x"}}}
    kwargs = service.chat.await_args.kwargs
    branches = kwargs["response_schema"]["anyOf"]
    assert [b["properties"]["name"]["enum"] for b in branches] == [["read_file"], ["grep"]]
    read_args = branches[0]["properties"]["arguments"]
    assert read_args["properties"] == {"file": {"type": "string"}}
    assert read_args["additionalProperties"] is False
    assert all("final_answer" not in b["properties"] for b in branches)
    assert kwargs["max_tokens"] == 200
    prompt = service.chat.await_args.args[0][1]["content"]
    assert "No tool has returned evidence yet" in prompt
    assert "call read_file on that path" in prompt
    # The caller's tool definitions must not be mutated by the schema builder.
    assert "additionalProperties" not in _SELECT_TOOLS[0]["function"]["parameters"]


@pytest.mark.asyncio
async def test_selection_schema_offers_finish_once_evidence_exists():
    service = InferenceService(settings())
    service.chat = AsyncMock(return_value={"content": '{"action":"finish"}'})

    await service.select_tool_call(_EVIDENCE, _SELECT_TOOLS)

    branches = service.chat.await_args.kwargs["response_schema"]["anyOf"]
    assert branches[-1]["properties"] == {"action": {"type": "string", "enum": ["finish"]}}
    assert len(branches) == len(_SELECT_TOOLS) + 1


@pytest.mark.asyncio
async def test_selector_rejects_finish_before_any_evidence():
    """A legacy final_answer response without evidence is not a usable step."""
    service = InferenceService(settings())
    service.chat = AsyncMock(return_value={
        "content": '{"action":"final_answer","name":"read_file","arguments":{},"final_answer":"ollama2"}',
    })

    result = await service.select_tool_call([], _SELECT_TOOLS)

    assert "error" in result


@pytest.mark.asyncio
async def test_selector_treats_legacy_final_answer_as_finish_after_evidence():
    service = InferenceService(settings())
    service.chat = AsyncMock(return_value={
        "content": '{"action":"final_answer","final_answer":"done"}',
    })

    assert await service.select_tool_call(_EVIDENCE, _SELECT_TOOLS) == {"finish": True}


@pytest.mark.asyncio
async def test_verifier_output_cap_is_configurable(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_AGENT_VERIFY_NUM_PREDICT", 512)
    service = InferenceService(settings())
    service.chat = AsyncMock(return_value={"content": '{"passed": true}'})

    await service.verify_agent_answer("prompt")

    assert service.chat.await_args.kwargs["max_tokens"] == 512


@pytest.mark.asyncio
async def test_generate_forwards_response_schema():
    service = InferenceService(settings())
    service.generation_provider.generate = AsyncMock(return_value="{}")
    schema = {"type": "object", "properties": {"summary": {"type": "string"}}}

    await service.generate("prompt", response_schema=schema)
    assert service.generation_provider.generate.await_args.args[0].response_schema == schema

    await service.generate_reasoning("prompt", response_schema=schema)
    assert service.generation_provider.generate.await_args.args[0].response_schema == schema

    await service.generate("prompt")
    assert service.generation_provider.generate.await_args.args[0].response_schema is None


@pytest.mark.asyncio
async def test_service_selector_accepts_native_tool_call_response():
    service = InferenceService(settings())
    service.chat = AsyncMock(
        return_value={
            "content": "",
            "tool_calls": [{
                "function": {
                    "name": "repo_browser.read_file",
                    "arguments": {"file": "owner/repo/app.py"},
                },
            }],
        }
    )
    tools = [{"type": "function", "function": {"name": "read_file"}}]

    result = await service.select_tool_call([], tools)

    assert result == {
        "function": {
            "name": "read_file",
            "arguments": {"file": "owner/repo/app.py"},
        },
    }


@pytest.mark.asyncio
async def test_service_selector_accepts_nested_tool_call_json():
    service = InferenceService(settings())
    service.chat = AsyncMock(
        return_value={
            "content": (
                '{"tool_call":{"name":"read_file",'
                '"arguments":{"file":"owner/repo/app.py"}}}'
            )
        }
    )
    tools = [{"type": "function", "function": {"name": "read_file"}}]

    result = await service.select_tool_call([], tools)

    assert result == {
        "function": {
            "name": "read_file",
            "arguments": {"file": "owner/repo/app.py"},
        },
    }


@pytest.mark.asyncio
async def test_service_verifier_accepts_supported_alias():
    service = InferenceService(settings())
    service.chat = AsyncMock(return_value={"content": '{"supported": true}'})

    result = await service.verify_agent_answer("prompt")

    assert result["passed"] is True
    assert result["unsupported_claims"] == []
    assert result["evidence_gap"] is False


@pytest.mark.asyncio
async def test_service_answer_from_evidence_uses_fast_model_and_preserves_task():
    service = InferenceService(settings())
    service.chat = AsyncMock(return_value={"content": "The first heading is # context-engine."})

    result = await service.answer_from_evidence([
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Tell me the first heading only."},
        {"role": "tool", "content": "# context-engine\n\nbody"},
    ])

    assert result == {"final_answer": "The first heading is # context-engine."}
    assert service.chat.await_args.kwargs["model"] == "fast-model"
    prompt = service.chat.await_args.args[0][1]["content"]
    assert "Tell me the first heading only." in prompt
    assert "Answer exactly the task" in prompt


@pytest.mark.asyncio
async def test_service_preserves_generation_timeout_shape():
    service = InferenceService(settings())
    service.generation_provider.generate = AsyncMock(
        side_effect=httpx.ReadTimeout("slow")
    )

    result = await service.generate("prompt")
    assert result == "[timeout — prompt may be too long, try a smaller path]"


@pytest.mark.asyncio
async def test_ollama_provider_translates_generate_request():
    provider = OllamaProvider("http://localhost:11434")
    response = AsyncMock()
    response.raise_for_status = lambda: None
    response.json = lambda: {"response": " done "}
    client = AsyncMock()
    client.post.return_value = response

    with patch.object(provider, "get_client", return_value=client):
        result = await provider.generate(
            GenerationRequest(
                prompt="hello",
                model="qwen",
                timeout=12,
                context_window=8192,
            )
        )

    assert result == "done"
    payload = client.post.await_args.kwargs["json"]
    assert payload["model"] == "qwen"
    assert payload["options"]["num_ctx"] == 8192
    assert client.post.await_args.kwargs["timeout"] == 12


@pytest.mark.asyncio
async def test_ollama_provider_uses_existing_embedding_contract():
    provider = OllamaProvider("http://localhost:11434")
    response = AsyncMock()
    response.raise_for_status = lambda: None
    response.json = lambda: {"embedding": [0.1, 0.2]}
    client = AsyncMock()
    client.post.return_value = response

    with patch.object(provider, "get_client", return_value=client):
        result = await provider.embed(
            EmbeddingRequest("source", "nomic-embed-text", 90)
        )

    assert result == [0.1, 0.2]
    assert client.post.await_args.args[0] == "/api/embeddings"
    assert client.post.await_args.kwargs["json"]["prompt"] == "source"


@pytest.mark.asyncio
async def test_openai_compatible_provider_normalizes_tool_arguments():
    provider = OpenAICompatibleProvider("https://cloud.example/v1", "key")
    response = AsyncMock()
    response.raise_for_status = lambda: None
    response.json = lambda: {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path":"src/app.py"}',
                            }
                        }
                    ],
                }
            }
        ]
    }
    client = AsyncMock()
    client.post.return_value = response

    with patch.object(provider, "get_client", return_value=client):
        message = await provider.chat(
            ChatRequest(
                messages=[{"role": "user", "content": "inspect"}],
                tools=[{"type": "function", "function": {"name": "read_file"}}],
                model="cloud-model",
                timeout=30,
            )
        )

    assert message["tool_calls"][0]["function"]["arguments"] == {
        "path": "src/app.py"
    }
    assert client.post.await_args.args[0] == "/chat/completions"
    assert client.post.await_args.kwargs["json"]["model"] == "cloud-model"


@pytest.mark.asyncio
async def test_openai_compatible_provider_translates_json_schema():
    provider = OpenAICompatibleProvider("https://cloud.example/v1", "key")
    response = AsyncMock()
    response.raise_for_status = lambda: None
    response.json = lambda: {
        "choices": [{"message": {"content": '{"passed":true}'}}]
    }
    client = AsyncMock()
    client.post.return_value = response
    schema = {
        "type": "object",
        "properties": {"passed": {"type": "boolean"}},
        "required": ["passed"],
    }

    with patch.object(provider, "get_client", return_value=client):
        await provider.chat(
            ChatRequest(
                messages=[{"role": "user", "content": "verify"}],
                model="cloud-model",
                timeout=30,
                response_schema=schema,
            )
        )

    response_format = client.post.await_args.kwargs["json"]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["schema"] == schema
    assert response_format["json_schema"]["strict"] is False


@pytest.mark.asyncio
async def test_providers_send_generation_schema_as_structured_output():
    schema = {"type": "object", "properties": {"summary": {"type": "string"}}}

    ollama = OllamaProvider("http://localhost:11434")
    ollama_response = AsyncMock()
    ollama_response.raise_for_status = lambda: None
    ollama_response.json = lambda: {"response": "{}"}
    ollama_client = AsyncMock()
    ollama_client.post.return_value = ollama_response
    with patch.object(ollama, "get_client", return_value=ollama_client):
        await ollama.generate(GenerationRequest("p", "m", 10, response_schema=schema))
    assert ollama_client.post.await_args.kwargs["json"]["format"] == schema

    with patch.object(ollama, "get_client", return_value=ollama_client):
        await ollama.generate(GenerationRequest("p", "m", 10))
    assert "format" not in ollama_client.post.await_args.kwargs["json"]

    openai = OpenAICompatibleProvider("https://cloud.example/v1", "key")
    openai_response = AsyncMock()
    openai_response.raise_for_status = lambda: None
    openai_response.json = lambda: {"choices": [{"message": {"content": "{}"}}]}
    openai_client = AsyncMock()
    openai_client.post.return_value = openai_response
    with patch.object(openai, "get_client", return_value=openai_client):
        await openai.generate(GenerationRequest("p", "m", 10, response_schema=schema))
    sent = openai_client.post.await_args.kwargs["json"]["response_format"]
    assert sent["json_schema"]["schema"] == schema


@pytest.mark.asyncio
async def test_answer_from_evidence_names_each_tool_call_and_keeps_all_evidence():
    service = InferenceService(settings())
    service.chat = AsyncMock(return_value={"content": "answer"})
    messages = [{"role": "system", "content": "SYSTEM PROMPT"}, {"role": "user", "content": "TASK-XYZ"}]
    for n in range(6):  # 12 messages: more than the old last-8 window
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "read_file", "arguments": {"file": f"owner/repo/f{n}.py"}}},
        ]})
        messages.append({"role": "tool", "content": f"body of f{n}"})

    await service.answer_from_evidence(messages)

    prompt = service.chat.await_args.args[0][1]["content"]
    assert 'called read_file {\\"file\\": \\"owner/repo/f0.py\\"}' in prompt
    assert "body of f0" in prompt and "body of f5" in prompt
    assert prompt.count("TASK-XYZ") == 1


@pytest.mark.asyncio
async def test_answer_from_evidence_drops_oldest_evidence_over_budget(monkeypatch):
    monkeypatch.setattr(config, "AGENT_EVIDENCE_MAX_CHARS", 300)
    service = InferenceService(settings())
    service.chat = AsyncMock(return_value={"content": "answer"})
    messages = [{"role": "user", "content": "task"}] + [
        {"role": "tool", "content": f"result-{n} " + "x" * 100} for n in range(5)
    ]

    await service.answer_from_evidence(messages)

    prompt = service.chat.await_args.args[0][1]["content"]
    assert "result-4" in prompt
    assert "result-0" not in prompt


# ── context budgeting ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_ollama_loaded_context_reads_api_ps():
    provider = OllamaProvider("http://localhost:11434")
    response = AsyncMock()
    response.status_code = 200
    response.json = lambda: {"models": [
        {"name": "nomic-embed-text:latest", "context_length": 2048},
        {"name": "ornith-1.5:9b", "context_length": 4096},
    ]}
    client = AsyncMock()
    client.get.return_value = response

    with patch.object(provider, "get_client", return_value=client):
        assert await provider.loaded_context("ornith-1.5:9b") == 4096
        assert await provider.loaded_context("nomic-embed-text") == 2048
        assert await provider.loaded_context("not-loaded") is None


@pytest.mark.asyncio
async def test_ollama_errors_keep_the_server_detail():
    provider = OllamaProvider("http://localhost:11434")
    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    body = {"error": "request (4435 tokens) exceeds the available context size (4096 tokens), try increasing it"}
    response = httpx.Response(400, json=body, request=request)
    client = AsyncMock()
    client.post.return_value = response

    with patch.object(provider, "get_client", return_value=client):
        with pytest.raises(httpx.HTTPStatusError) as excinfo:
            await provider.chat(ChatRequest(messages=[], model="m", timeout=5))

    assert "exceeds the available context size (4096 tokens)" in str(excinfo.value)


@pytest.mark.asyncio
async def test_prompt_budget_follows_the_loaded_context(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_NUM_CTX", 32768)
    service = InferenceService(settings())
    service.generation_provider.loaded_context = AsyncMock(return_value=4096)

    small = await service.prompt_budget_chars("select-model", max_tokens=200)
    service.generation_provider.loaded_context = AsyncMock(return_value=None)
    service._context_limits.clear()
    large = await service.prompt_budget_chars("select-model", max_tokens=200)

    assert small == int((4096 - 200 - 256) * 3.5)
    assert large == int((32768 - 200 - 256) * 3.5)


@pytest.mark.asyncio
async def test_chat_fitting_rebuilds_smaller_after_overflow():
    service = InferenceService(settings())
    overflow = {"error": "400 — request (4435 tokens) exceeds the available context size (4096 tokens)"}
    service.chat = AsyncMock(side_effect=[overflow, {"content": "ok"}])
    budgets = []

    def build(budget):
        budgets.append(budget)
        return [{"role": "user", "content": "x" * budget}]

    result = await service._chat_fitting(build, model="m", max_tokens=200)

    assert result == {"content": "ok"}
    assert len(budgets) == 2 and budgets[1] < budgets[0]
    # The retry must fit: sent chars per token times the allowed tokens.
    sent = len(__import__("json").dumps([{"role": "user", "content": "x" * budgets[0]}]))
    assert budgets[1] <= (4096 - 200 - 256) * (sent / 4435)


@pytest.mark.asyncio
async def test_chat_learns_the_context_limit_from_an_overflow_error(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_NUM_CTX", 32768)
    service = InferenceService(settings())
    service.generation_provider.chat = AsyncMock(side_effect=RuntimeError(
        "400 — request (5000 tokens) exceeds the available context size (4096 tokens)"
    ))

    await service.chat([{"role": "user", "content": "x"}], model="m")

    assert await service.context_tokens("m") == 4096


@pytest.mark.asyncio
async def test_selection_prompt_fits_a_4096_context_with_large_evidence():
    service = InferenceService(settings())
    service.generation_provider.loaded_context = AsyncMock(return_value=4096)
    service.chat = AsyncMock(return_value={"content": '{"action":"finish"}'})
    messages = [{"role": "system", "content": "S" * 1800}, {"role": "user", "content": "the task"}]
    for n in range(6):
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "read_file", "arguments": {"file": f"f{n}.py"}}}]})
        messages.append({"role": "tool", "content": f"result-{n} " + "y" * 3000})

    await service.select_tool_call(messages, _SELECT_TOOLS)

    sent = service.chat.await_args.args[0]
    prompt_chars = sum(len(m["content"]) for m in sent)
    assert prompt_chars / 3.5 + 200 + 256 <= 4096
    assert "the task" in sent[1]["content"]
    assert "result-5" in sent[1]["content"]


def test_fit_native_messages_keeps_task_and_drops_orphaned_tool_results():
    from app.inference.service import _fit_native_messages

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read_file"}}]},
        {"role": "tool", "content": "a" * 3000},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "grep"}}]},
        {"role": "tool", "content": "b" * 3000},
    ]

    # Room for the newest call and its result.
    roomy = _fit_native_messages(messages, budget=3300)
    assert [m["role"] for m in roomy] == ["system", "user", "assistant", "tool"]
    assert roomy[-1]["content"].startswith("b")

    # Room for the newest result but not its call: the orphan goes too.
    tight = _fit_native_messages(messages, budget=3120)
    assert [m["content"] for m in tight] == ["sys", "task"]


def test_fit_conversation_keeps_system_prompt_task_and_newest_evidence():
    from app.inference.service import _fit_conversation

    messages = [
        {"role": "system", "content": "Required source files: owner/repo/a.py"},
        {"role": "user", "content": "the task"},
    ] + [{"role": "tool", "content": f"r{n} " + "z" * 2000} for n in range(6)]

    fitted = _fit_conversation(messages, budget=7000)

    contents = [m["content"] for m in fitted]
    assert contents[0].startswith("Required source files")
    assert contents[1] == "the task"
    assert contents[-1].startswith("r5") and not any(c.startswith("r0") for c in contents)
    assert sum(len(c) + 32 for c in contents) <= 7000


@pytest.mark.asyncio
async def test_consecutive_selection_prompts_share_a_long_prefix():
    """Fixed text first so Ollama can reuse the cached prompt prefix."""
    service = InferenceService(settings())
    service.chat = AsyncMock(return_value={"content": '{"action":"finish"}'})
    history = [{"role": "system", "content": "agent rules"}, {"role": "user", "content": "the task"},
               {"role": "tool", "content": "first result"}]

    await service.select_tool_call(history, _SELECT_TOOLS)
    first = service.chat.await_args.args[0][1]["content"]
    await service.select_tool_call(history + [{"role": "tool", "content": "second result"}], _SELECT_TOOLS)
    second = service.chat.await_args.args[0][1]["content"]

    shared = len(__import__("os").path.commonprefix([first, second]))
    assert first.startswith("Enabled tools:")
    assert shared >= first.index("first result")


@pytest.mark.asyncio
async def test_openai_compatible_sends_reasoning_effort_only_when_configured():
    response = AsyncMock()
    response.raise_for_status = lambda: None
    response.json = lambda: {"choices": [{"message": {"content": "{}"}}]}
    client = AsyncMock()
    client.post.return_value = response
    request = ChatRequest(messages=[{"role": "user", "content": "x"}], model="m", timeout=5)

    configured = OpenAICompatibleProvider("https://cloud.example/v1", "key", reasoning_effort="none")
    with patch.object(configured, "get_client", return_value=client):
        await configured.chat(request)
    assert client.post.await_args.kwargs["json"]["reasoning_effort"] == "none"

    default = OpenAICompatibleProvider("https://cloud.example/v1", "key")
    with patch.object(default, "get_client", return_value=client):
        await default.chat(request)
    assert "reasoning_effort" not in client.post.await_args.kwargs["json"]


def test_reasoning_effort_is_read_for_generation_only(monkeypatch):
    monkeypatch.setenv("INFERENCE_GENERATION_PROVIDER", "openai_compatible")
    monkeypatch.setenv("INFERENCE_GENERATION_REASONING_EFFORT", " none ")

    loaded = load_inference_config()

    assert loaded.generation.reasoning_effort == "none"
    assert loaded.embedding.reasoning_effort == ""
    from app.inference.factory import create_provider
    assert create_provider(loaded.generation).reasoning_effort == "none"


@pytest.mark.asyncio
async def test_openai_compatible_errors_keep_the_server_detail():
    provider = OpenAICompatibleProvider("http://localhost:11434/v1")
    request = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    body = {"error": {"message": "request (4714 tokens) exceeds the available context size (4096 tokens)",
                      "type": "invalid_request_error"}}
    client = AsyncMock()
    client.post.return_value = httpx.Response(400, json=body, request=request)

    with patch.object(provider, "get_client", return_value=client):
        with pytest.raises(httpx.HTTPStatusError) as excinfo:
            await provider.chat(ChatRequest(messages=[], model="m", timeout=5))

    from app.inference import context_overflow
    assert context_overflow(excinfo.value) == (4714, 4096)


@pytest.mark.asyncio
async def test_selector_accepts_a_zero_argument_tool_call():
    service = InferenceService(settings())
    service.chat = AsyncMock(return_value={
        "content": '{"action":"call_tool","arguments":{},"name":"health_check"}',
    })
    tools = [{"type": "function", "function": {
        "name": "health_check", "parameters": {"type": "object", "properties": {}, "required": []}}}]

    result = await service.select_tool_call([{"role": "user", "content": "task"}], tools)

    assert result == {"function": {"name": "health_check", "arguments": {}}}


@pytest.mark.asyncio
async def test_json_generation_gets_the_json_output_cap(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_JSON_NUM_PREDICT", 800)
    service = InferenceService(settings())
    service.generation_provider.generate = AsyncMock(return_value="{}")

    await service.generate("p", response_schema={"type": "object"})
    assert service.generation_provider.generate.await_args.args[0].max_tokens == 800

    await service.generate("p")
    assert service.generation_provider.generate.await_args.args[0].max_tokens == config.OLLAMA_NUM_PREDICT


def test_json_endpoint_schemas_bound_every_list():
    from app.context_builder import _CONTEXT_SCHEMA
    from app.diff_reviewer import _REVIEW_SCHEMA
    from app.routes.repo import _SUMMARY_SCHEMA
    from app.scanner import _SCAN_SCHEMA

    def arrays(node):
        if isinstance(node, dict):
            if node.get("type") == "array":
                yield node
            for value in node.values():
                yield from arrays(value)
        elif isinstance(node, list):
            for value in node:
                yield from arrays(value)

    for schema in (_CONTEXT_SCHEMA, _REVIEW_SCHEMA, _SUMMARY_SCHEMA, _SCAN_SCHEMA):
        assert all("maxItems" in array for array in arrays(schema))


@pytest.mark.asyncio
async def test_generation_calls_queue_and_their_timeout_excludes_the_wait():
    service = InferenceService(settings())
    running = peak = 0

    async def slow(request):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return {"content": "ok"} if isinstance(request, ChatRequest) else "ok"

    service.generation_provider.chat = slow
    service.generation_provider.generate = slow
    recorded = []
    with patch("app.inference.service.metrics.record_inference",
               side_effect=lambda **sample: recorded.append(sample["duration_ms"])):
        await asyncio.gather(*(service.chat([]) for _ in range(5)), service.generate("p"))

    assert peak == 1
    assert max(recorded) < 40  # each call's own time, not the ~60 ms queue


@pytest.mark.asyncio
async def test_a_failed_generation_call_releases_its_slot():
    service = InferenceService(settings())
    service.generation_provider.chat = AsyncMock(side_effect=[httpx.ReadTimeout("slow"), {"content": "ok"}])

    assert "timeout" in (await service.chat([]))["error"]
    assert await asyncio.wait_for(service.chat([]), 1) == {"content": "ok"}


@pytest.mark.asyncio
async def test_embed_batch_keeps_order_and_rejects_a_short_reply():
    service = InferenceService(settings())
    client = AsyncMock()
    client.post.return_value = httpx.Response(
        200, json={"embeddings": [[1.0], [2.0]]}, request=httpx.Request("POST", "http://x")
    )
    with patch.object(service.embedding_provider, "get_client", return_value=client):
        assert await service.embed_batch(["a", "b"]) == [[1.0], [2.0]]
        assert client.post.await_args.args[0] == "/api/embed"
        assert client.post.await_args.kwargs["json"]["input"] == ["a", "b"]
        assert await service.embed_batch(["a", "b", "c"]) is None


def test_trimmed_history_keeps_the_same_start_for_several_steps():
    from app.inference.service import _newest_within

    items = [{"role": "tool", "content": f"{n:02d}" + "x" * 966} for n in range(40)]
    starts = []
    for steps in range(1, 41):
        kept = _newest_within(items[:steps], 10_000)
        assert sum(len(item["content"]) + 32 for item in kept) <= 10_000
        assert kept[-1] is items[steps - 1]
        assert len(kept) >= min(steps, 6)
        starts.append(kept[0]["content"][:2])

    moves = sum(a != b for a, b in zip(starts, starts[1:]))
    assert moves <= 8  # it was one per step: 30
