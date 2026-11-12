# tau2 exact mapped-cache service on Hannah GPUs 2-3

Use this only after the native tau2 campaign owner confirms GPUs 2 and 3 are released. The commands below do not stop, replace, or inspect any running GPU process.

## Pins

- Source: `qwen3.5-4b` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- Receiver: `qwen3.8-27b` at `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`
- Map: `maps/qwen3.5-4b__qwen3.8-27b/bde6c40991a72115/map.safetensors`
- Required SlotMap digest: `fedaf565543273da`

The service refuses startup if the configured model revisions, map digest, or map model identities differ.

## Start after GPU release

From the repository checkout on Hannah, enter the existing project environment and load the same KVT storage variables used by campaign jobs. Keep secrets outside the repository.

```bash
cd /path/to/kv_cache_qwen38_prefill
source .venv/bin/activate
# Source the site-specific KVT environment here so KVT_HOT and model caches are set.

export CUDA_VISIBLE_DEVICES=2,3
export KVT_SOURCE_DEVICE=cuda:0
export KVT_RECEIVER_DEVICE=cuda:1
export KVT_SERVICE_HOST=127.0.0.1
export KVT_SERVICE_PORT=8012
export TAU2_MAPPED_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"

# Optional only if the artifact is not under the standard KVT_HOT layout:
# export KVT_MAP_PATH=/absolute/path/to/map.safetensors

export KVT_NATIVE_TAIL_USER_TURNS=1
export KVT_SCHEMA_COERCE_STRINGS=1
export KVT_CALCULATE_TOOL_WRAPPERS=1
export KVT_USER_DETAILS_EXACT_HISTORY=1
export KVT_BOOK_RESERVATION_EXACT_HISTORY=1
export KVT_CONFIRMED_BOOK_RESERVATION_SYNTHESIS=1
export KVT_ACCOUNT_HANDLE_LOOKUP=1
export KVT_CONFIRMED_EXCHANGE_REPAIR=1
export KVT_HISTORY_ID_PREFIX_REPAIR=1
export KVT_PROFILE_FIELD_REPAIR_ATTEMPTS=1
export KVT_CONFIRMED_ROUTE_NORMALIZATION=1
export KVT_WEB_FLIGHT_EXACT_HISTORY=1
export KVT_PRODUCT_OPTION_COMPLETENESS=1
export KVT_EXACT_REFUND_HISTORY=1

python -m campaigns.tau2_mapped_service
```

`CUDA_VISIBLE_DEVICES=2,3` makes physical GPUs 2 and 3 appear to the process as `cuda:0` and `cuda:1`. The source is placed on the first visible GPU and the receiver on the second. Do not use physical GPU numbers in `KVT_SOURCE_DEVICE` or `KVT_RECEIVER_DEVICE` after setting `CUDA_VISIBLE_DEVICES`.

For a persistent process, place the same environment in the site's existing supervisor or tmux workflow. Do not put the API key in a committed unit file, shell script, report, or log.

## Probe before tau2

In another shell, using the same uncommitted key:

```bash
export TAU2_MAPPED_BASE_URL=http://127.0.0.1:8012
curl -fsS -H "Authorization: Bearer $TAU2_MAPPED_API_KEY" \
  "$TAU2_MAPPED_BASE_URL/v1/kvt/provenance" | python -m json.tool
curl -fsS -H "Authorization: Bearer $TAU2_MAPPED_API_KEY" \
  "$TAU2_MAPPED_BASE_URL/v1/models" | python -m json.tool
```

The provenance response must contain the exact pair, map, digest, run key, revisions, `generation_path=kvt_exact_mapped_cache`, and `multi_turn_tools=true` pins above. Then export `TAU2_MAPPED_BASE_URL` and `TAU2_MAPPED_API_KEY` in the tau2 campaign shell. `campaigns/tau2_mapped_agent.py` performs its own provenance check before execution.

## Behavior and operational limits

- The endpoint is synchronous and intentionally serializes generation. tau2 may submit concurrent HTTP requests, but only one mapped source-prefill and receiver decode executes at a time.
- The accepted deployment uses `KVT_NATIVE_TAIL_USER_TURNS=1`. Values from 1 through 4 are supported for controlled experiments, but wider tails did not project a winning TAU score and were not promoted.
- Every turn re-renders the complete receiver chat history with the pinned receiver tokenizer, tools, and `enable_thinking=False`. The mapper handles only prior context. The configured newest user-led exchange(s), including assistant calls and tool results that follow them, are prefetched receiver-native to match the `context_only` training boundary.
- Streaming, custom stop strings, multiple choices, unknown request fields, unsupported roles/content shapes, and non-function tools are rejected.
- Tool output is accepted only in the pinned Qwen XML tool-call format and is returned as OpenAI `message.tool_calls` with JSON-string arguments. Malformed or undeclared calls fail closed.
- `/v1/chat/completions` is authenticated when `TAU2_MAPPED_API_KEY` is set. Set it for campaign use.

## Preflight tests without GPUs

```bash
pytest -q tests/campaigns/test_tau2_mapped_service.py
ruff check campaigns/tau2_mapped_service.py tests/campaigns/test_tau2_mapped_service.py
```

The tokenizer integration test uses the pinned local Hugging Face tokenizer when cached and otherwise skips. No test loads model weights or touches a GPU.
