# OpenHands with OneTriangle

This integration keeps OpenHands unmodified. OpenHands calls a local OpenAI-compatible gateway, and the gateway adapts its requests to either the repository's strict `kvt.serve` API or another OpenAI-compatible backend.

```text
OpenHands Agent SDK
  -> http://127.0.0.1:8010/v1/chat/completions
  -> integrations.openhands.gateway
  -> http://127.0.0.1:8000/v1/chat/completions
  -> kvt.serve
  -> small-model prefill -> KV map -> coding-model decode
```

## What is implemented

- OpenHands runs as the coding-agent harness with its local workspace and tools.
- `prompt_cache_key` is enabled and becomes the OneTriangle cache namespace. OpenHands creates one per conversation and shares the parent namespace with delegated child conversations.
- Project, role, and repository snapshot metadata travel in both `X-OneTriangle-*` headers and the `one_triangle` request body object.
- The gateway records exact prompt fingerprints and append-prefix diagnostics per namespace.
- Strict mode removes OpenHands-only fields, flattens text content parts, remaps the public model name, and rejects native tool payloads with an actionable error.
- JSON and streaming chat-completion responses are relayed unchanged.

The current `kvt.serve` path performs small-model prefill, KV mapping, and target-model decoding on every request. The namespace plumbing added here is the integration boundary for cross-turn tensor-cache storage and reuse. The gateway's prefix counters are diagnostics, not a claim that tensor caches were reused.

## 1. Install OpenHands

OpenHands currently requires Python 3.12 or newer. A separate environment keeps its dependencies away from the research environment:

```bash
uv venv --python 3.12 integrations/openhands/.venv
uv pip install \
  --python integrations/openhands/.venv/bin/python \
  -r integrations/openhands/requirements.txt
```

The pinned requirements are the OpenHands 1.62.0 packages used by the integration smoke test. The modules import OpenHands lazily, so gateway startup, `--help`, and unit tests do not require the optional packages.

## 2. Configure

From the repository root:

```bash
cp integrations/openhands/env.example integrations/openhands/.env
```

Edit the key and snapshot values, then load them:

```bash
set -a
. integrations/openhands/.env
set +a
```

Use an immutable Git SHA for `ONE_TRIANGLE_REPO_SNAPSHOT` when possible:

```bash
export ONE_TRIANGLE_REPO_SNAPSHOT="$(git rev-parse HEAD)"
```

Do not commit `.env` or real API keys. The launcher deliberately does not load dotenv files itself.

## 3. Start the inference server

Start `kvt.serve` with the mapper artifact and digest for the active experiment. Its default endpoint is `http://127.0.0.1:8000/v1/chat/completions` and its default model ID is `kvt-qwen3-1.7b-to-8b`.

```bash
python -m kvt.serve \
  --mapper /absolute/path/to/mapper.safetensors \
  --mapper-digest <64-character-semantic-sha256> \
  --device cuda:0 \
  --dtype bfloat16
```

Use the repository's existing run configuration for the real mapper path and digest. Do not substitute an unverified artifact.

## 4. Start the gateway

With the example environment loaded, no gateway arguments are required:

```bash
python -m integrations.openhands.gateway
```

The equivalent explicit command is:

```bash
python -m integrations.openhands.gateway \
  --bind 127.0.0.1 \
  --port 8010 \
  --upstream-url http://127.0.0.1:8000/v1/chat/completions \
  --upstream-model kvt-qwen3-1.7b-to-8b \
  --public-model onetriangle-coder \
  --gateway-api-key "$ONE_TRIANGLE_API_KEY" \
  --upstream-mode kvt_strict
```

Check the adapter before starting an agent:

```bash
curl -sS \
  -H "Authorization: Bearer $ONE_TRIANGLE_API_KEY" \
  http://127.0.0.1:8010/health
```

## 5. Run OpenHands

```bash
integrations/openhands/.venv/bin/python -m integrations.openhands.run_openhands \
  --workspace "$PWD" \
  "Inspect this repository and summarize its architecture."
```

All launcher configuration is also available as flags:

```bash
integrations/openhands/.venv/bin/python -m integrations.openhands.run_openhands \
  --base-url http://127.0.0.1:8010/v1 \
  --api-key local-development-key \
  --model openai/onetriangle-coder \
  --project kv_cache \
  --role implementation \
  --repo-snapshot "$(git rev-parse HEAD)" \
  --workspace "$PWD" \
  "Find the cause of the failing command and implement a tested fix."
```

LiteLLM uses the `openai/` prefix to select its OpenAI-compatible transport. The gateway exposes the corresponding bare public model name, `onetriangle-coder`.

## Compatibility settings

`build_llm_kwargs()` deliberately configures:

- `api_mode="chat"`
- `native_tool_calling=False`
- `caching_prompt=True`
- `supports_prompt_cache=True`
- `supports_prompt_cache_key=True`
- greedy decoding with `temperature=0`
- a 1,024-token output limit matching the default KVT service limit
- zero local token prices, which prevents irrelevant LiteLLM pricing warnings
- `cli_mode=True` for the default coding tools without browser automation
- temporary one-shot conversation state, so the launcher does not add persistence files to the repository

Strict KVT currently accepts text tool mode rather than OpenAI function-call payloads. Keep native tool calling disabled until the upstream server supports `tools`, `tool_choice`, tool-call assistant messages, and tool observations.

For a fully OpenAI-compatible upstream, launch the gateway with `--upstream-mode openai`. Add `--forward-prompt-cache-key` only if that upstream explicitly accepts the OpenAI `prompt_cache_key` parameter.

## Validation

Run the dependency-free integration suite:

```bash
pytest -q tests/test_openhands_gateway.py tests/test_openhands_launcher.py
```

The suite starts real local HTTP servers and covers authentication, model remapping, metadata forwarding, cache namespace tracking, streaming SSE relay, strict tool rejection, and upstream error relay.
