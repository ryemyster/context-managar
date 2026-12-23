# Inference Service

Context Engine uses an internal inference service. It does not add a process,
port, HTTP hop, REST endpoint, or MCP tool.

```text
Endpoints and agents
        |
        v
InferenceService
        |-- generation roles --> Ollama or OpenAI-compatible provider
        `-- embedding role ----> Ollama (default: nomic-embed-text)
```

The generation and embedding providers are configured independently. This
allows cloud-hosted generation while retaining the existing local embedding
model and the 768-dimensional vectors already stored in Supabase.

The service currently selects one generation provider and endpoint for every
generation role. Role-specific model names work only when that endpoint serves
those names. Different Runpod/public-provider URLs per role are not yet
supported.

## Configuration

Existing installations require no changes. When no `INFERENCE_*` variables are
set, all roles use the existing `OLLAMA_*` values.

For an OpenAI-compatible generation endpoint with local Ollama embeddings:

```env
INFERENCE_GENERATION_PROVIDER=openai_compatible
INFERENCE_GENERATION_ENDPOINT=https://provider.example/v1
INFERENCE_GENERATION_API_KEY=<secret>
INFERENCE_FAST_MODEL=<model>
INFERENCE_REASONING_MODEL=<model>
INFERENCE_AGENT_MODEL=<model>
INFERENCE_SELECTION_MODEL=<model>
INFERENCE_VERIFICATION_MODEL=<model>

INFERENCE_EMBEDDING_PROVIDER=ollama
INFERENCE_EMBEDDING_ENDPOINT=http://localhost:11434
INFERENCE_EMBEDDING_MODEL=nomic-embed-text
```

`openai`, `openrouter`, and `vllm` are accepted aliases for the
`openai_compatible` transport. The configured endpoint must expose:

- `POST /chat/completions`
- `GET /models`
- OpenAI-compatible tool calls
- JSON Schema response formatting for `/agents/run`

The provider may also expose `POST /embeddings`, but the recommended migration
keeps embeddings on Ollama.

Structured outputs used by the agent and the JSON endpoints:

- Next-step selection sends a JSON Schema whose root is `anyOf` (one branch per
  enabled tool). Ollama accepts it on both `/api/chat` and `/v1`. Servers that
  reject a root `anyOf` make selection fail over to native tool calling, which
  works but is slower. This has not been tested against OpenAI, OpenRouter, or vLLM.
- `/summarize`, `/scan`, `/context`, and `/diff-summary` send an object schema
  so the reply always parses.
- The Ollama provider sends `think: false`. Through the OpenAI-compatible
  provider, a thinking model can spend the whole output budget reasoning and
  return empty content (seen with `ornith-1.5:9b` through Ollama's `/v1`). Set
  `INFERENCE_GENERATION_REASONING_EFFORT=none` to send `reasoning_effort: "none"`,
  which fixes it on Ollama's `/v1`. It is off by default because some servers
  reject the field for models that do not reason.

Agent prompts are sized to the context the model actually has. The Ollama
provider reads the loaded context from `/api/ps`, because Ollama loads a smaller
context than `num_ctx` requests when the larger one does not fit in memory. If
the server still reports an overflow, the prompt is rebuilt smaller and retried
once. `/health` shows `num_ctx` (requested) and `loaded_context`.

The only implemented transports are Ollama and OpenAI-compatible HTTP. There
are no native Anthropic or Gemini providers.

`/health` and `/debug` retain legacy Ollama-named response fields for external
contract compatibility. In a cloud-generation configuration, those field names
do not imply that generation is still using Ollama; use the reported model and
provider configuration when diagnosing routing.

## Request sequences

Generation:

```mermaid
sequenceDiagram
    participant Caller
    participant Endpoint
    participant Service as Inference Service
    participant Cloud as OpenAI-compatible API
    Caller->>Endpoint: Existing REST or MCP request
    Endpoint->>Service: generate/chat with semantic role
    Service->>Cloud: POST /chat/completions
    Cloud-->>Service: normalized assistant message
    Service-->>Endpoint: existing internal return shape
    Endpoint-->>Caller: unchanged response contract
```

Vector search and indexing:

```mermaid
sequenceDiagram
    participant Endpoint
    participant Service as Inference Service
    participant Ollama
    participant Supabase
    Endpoint->>Service: embed(text)
    Service->>Ollama: POST /api/embeddings (nomic-embed-text)
    Ollama-->>Service: 768-dimensional vector
    Service-->>Endpoint: vector
    Endpoint->>Supabase: existing search/upsert
```

## Adding a provider

1. Implement every method in `app/inference/provider.py`.
2. Translate provider payloads in `app/inference/providers/`; do not leak
   provider response shapes into endpoints or agents.
3. Register the provider name in `app/inference/factory.py`.
4. Add provider translation and service-routing tests.
5. Do not change REST models, MCP tools, vector schema, or endpoint code.

Streaming, retries, failover, cost routing, and capability-based selection are
extension points, not active behavior. Add them in the service rather than in
callers.

For Runpod provisioning, security, and model recommendations, see
[Managing Runpod Ollama Infrastructure through MCP](runpod-mcp-ollama.md).

## Vector compatibility

The current Supabase schema expects 768 dimensions. Do not change
`INFERENCE_EMBEDDING_MODEL` or the embedding provider for an existing corpus
unless the replacement produces compatible vectors. A model change normally
requires a deliberate re-index into a compatible schema.
