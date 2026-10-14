# Provider decoder reference integration

For the additional Llama8B → Qwen14B/Qwen72B profiles, model-specific images,
compose files and current validation results, see [MODEL_IMAGES.md](MODEL_IMAGES.md).
The V4 Qwen8B → Qwen32B example below remains the default profile.

This implements the second architecture's **cache-import boundary** with an
unmodified vLLM 0.31.0 engine and a custom consumer connector. The prefill service
loads Qwen3-8B and the existing V4 mapper, then delegates generation to Qwen3-32B
in a separate decoder process. It loads target configuration/RoPE, not target
language-model weights.

**This is not a Baseten BIS deployment or a production performance result.**
Baseten's public managed-disaggregation docs do not expose a third-party mapped
KV import contract. Baseten account/feature access and its receiver integration
interface are still required. No provider account, registry publication, or
provider-side deployment is configured by these files.

## What is implemented

- Exact pinned Qwen3-8B → Qwen3-32B V4 identities, BF16 and context/query rendering.
- Source-only prefill worker and HTTP coordinator (`service.py`).
- Actual vLLM V1 scheduler matching, allocated-page imports, registration checks,
  tensor-parallel head partitioning, and failed-import block reporting.
- Atomic, checksum-verified, request-scoped safetensors exchange; no pickle.
- Optional direct GPU handoff using CUDA IPC on one trusted GPU host. This uses
  packed BF16 buffers and explicit release receipts. The cross-family profiles
  support one, two or four decoder ranks with separate allocations per rank.
- Separate source-only and decoder Docker recipes. Weights are mounted; the
  image build context excludes weights, results, credentials and unrelated files.

The initial exchange is a **private shared filesystem**, not GPU-to-GPU network
transfer. Both services must see the same files at their configured exchange
paths. This works for a reference on one GPU host or an operator-provided shared
volume. It does not assume Baseten exposes such a volume. A production provider
integration needs the agreed transport (for example its GPU transfer channel)
and fresh end-to-end latency/quality validation.

## Optional same-host GPU handoff

Build the current recipes with tags `onetriangle-prefill:ipc-20261008` and
`onetriangle-decoder:ipc-20261008`. Use the launch commands below with those tags,
add `--ipc host --init` to **both** Docker commands, add `--allow-cuda-ipc` to the
decoder arguments, and add `--transport cuda-ipc` to the prefill arguments.
For a pair using physical GPUs 0 and 1, replace each Docker `--gpus` argument
with `--gpus '"device=0,1"'`: both peer device nodes must be accessible. Set
`-e CUDA_VISIBLE_DEVICES=GPU-<source-uuid>` on the prefill container and
`-e CUDA_VISIBLE_DEVICES=GPU-<decoder-uuid>` on the decoder container, using UUIDs
from `nvidia-smi --query-gpu=index,uuid --format=csv`. Each model still runs on its
one assigned GPU. Grant access only to the two GPUs reserved for this deployment.
The two services still use separate GPUs and the private exchange mount; only
small manifests/receipts use that mount. KV tensors stay in GPU memory until the
decoder copies them into its own allocation and paged attention cache.

This path requires Linux, compatible peer-accessible GPUs on the same physical
host, a shared IPC namespace, the same operator UID and a private exchange volume.
The legacy V4 producer uses decoder TP 1; the cross-family producer also supports
TP 2/4 with separate rank-local allocations and release receipts. The producer is pinned to PyTorch
2.7.0 and the tested vLLM 0.31.0 image uses PyTorch 2.13.0. Its serialization uses
PyTorch's internal CUDA IPC helpers, so runtime upgrades require fresh validation.
It is not a network transport or a claim that Baseten exposes this topology.
GPU device exposure and CUDA UUID selection follow the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)
and [CUDA environment-variable contract](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html).

CUDA IPC handles grant memory access. Keep them inside this trusted deployment;
never accept handles or manifests from customers. This mode validates identity,
tokens, geometry, single consumption and finite values, and relies on an immutable
owned GPU allocation rather than filesystem payload checksums. Filesystem mode
retains its SHA-256 checks. GPU mode rejects nonfinite data before writing pages.

The producer retains every shared allocation until the decoder records release.
Unacknowledged allocations never expire merely because time passed. Two unresolved
readers stop new work instead of allocating memory indefinitely. For recovery,
stop the decoder completely, then stop/restart the producer and clear only that
deployment's exchange. Stop the decoder first during operator shutdown. Consumer
crashes may otherwise leave producer memory retained; automatic crash recovery,
multi-host transport, batching and production request draining are not implemented.

Actual container results and latency measurements are recorded in the final
delivery report under `results/onetriangle-inference-endpoint-20261007/provider-integration/`.

## Request path

```text
application -> source-only API -> Qwen3-8B -> V4 mapper -> private cache exchange
                         |                                      |
                         +-> vLLM completion request + cache ID |
                                                |               |
                                        OneTriangleConnector <---+
                                                |
                                      Qwen3-32B target decoder
                                                |
application <------------- answer <---------------+
```

vLLM requires complete cache blocks. With block size 16, the decoder recomputes
0–15 remaining context tokens plus the question/assistant suffix. The API reports
`context_tail_tokens`, `imported_prefix_tokens`, and `target_prompt_tokens`; it
does not claim zero target-context tokens for this block-aligned implementation.

## Build (repository root)

```bash
docker build -f demos/onetriangle-transfer/provider/prefill.Dockerfile \
  -t onetriangle-prefill:integration-20261007 .
docker build -f demos/onetriangle-transfer/provider/decoder.Dockerfile \
  -t onetriangle-decoder:integration-20261007 .
```

The decoder image contains the stock vLLM runtime plus our connector; installing
that connector requires operator control of the decoder environment. Supplying
this image does not retrofit it into an existing managed provider endpoint.

## Run the reference on a Linux GPU host

Use separate available GPU allocations. The following example reserves one GPU
per service; VRAM/concurrency capacity must be verified for the intended traffic.
The model cache must contain both exact pinned snapshots in `cache_exchange.py`.
The checkpoint must match the hard-coded V4 SHA-256. Replace the host paths below.

```bash
docker run --rm --name onetriangle-decoder --network host --ipc host --gpus device=1 \
  --user "$(id -u):$(id -g)" \
  -e VLLM_CACHE_ROOT=/tmp/vllm-cache -e TRITON_CACHE_DIR=/tmp/triton-cache \
  -v /path/to/huggingface-cache:/model-cache:ro \
  -v /path/to/private-exchange:/exchange \
  onetriangle-decoder:integration-20261007 --exchange /exchange

docker run --rm --name onetriangle-prefill --network host --gpus device=0 \
  --user "$(id -u):$(id -g)" \
  -v /path/to/huggingface-cache:/model-cache:ro \
  -v /path/to/best.pt:/weights/mapper.pt:ro \
  -v /path/to/private-exchange:/exchange \
  onetriangle-prefill:integration-20261007 \
  --checkpoint /weights/mapper.pt --exchange /exchange \
  --decoder-url http://127.0.0.1:8791
```

The reference binds loopback: customer-facing API on 8781, internal decoder on
8791. Keep the decoder private. For a non-loopback prefill listener, the service
requires `ONETRIANGLE_PD_API_KEY`; clients send it as a bearer token. Set
`ONETRIANGLE_DECODER_API_KEY` if the operator's decoder requires authentication.
Managed HTTPS routing and account credentials are a separate deployment step.

```bash
curl http://127.0.0.1:8781/health
curl http://127.0.0.1:8781/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary @results/onetriangle-inference-endpoint-20261007/example-request.json
```

Requests retain the existing `context` plus one user message contract. Use
`mode=onetriangle` for mapped prefill and `mode=normal` for the same vLLM engine's
native control. One request at a time; overlap returns 429. No streaming or
general-chat mapping. Cache handles and prompt IDs remain internal.

## Limits and failure behavior

- Pin vLLM 0.31.0. Its connector interface is experimental.
- BF16 full-attention pinned Qwen3-32B, Qwen3-14B or Qwen2.5-72B profiles; reject weight/cache quantization, modified
  RoPE, sliding windows, pipeline parallelism and decode-context parallelism.
- Disable prefix caching to prevent native and approximate mapped caches from
  being mixed under the same token hash.
- TP 1/2/4 head partitioning is implemented; actual GPU verification status is
  recorded separately. A unit-tested partition is not a multi-GPU throughput claim.
- Validate all profile layers before writing pages. Filesystem mode can stage about
  4 GiB of host RAM at 16K context. IPC mode temporarily stages a full GPU buffer
  and reduces finite-value checks by layer to bound validation scratch memory.
- A payload failure zeros its prefix pages and reports their block IDs through
  vLLM's failure channel. `kv_load_failure_policy=fail` rejects that request.
  Fatal CUDA errors propagate; there is no silent native-prefill fallback.
- The internal vLLM API is trusted: malformed direct transfer metadata is not
  a supported public request contract. Customers use the validating source API.
- Successful requests remove their cache; uncertain failed requests retain it
  for readers and expire after an hour when another request arrives. This is a
  bounded reference lifecycle, not a distributed cache service.

## Validation commands

```bash
python -m pytest -q demos/onetriangle-transfer/provider
python -m ruff check demos/onetriangle-transfer/provider
# In the pinned vLLM environment, these tests exercise its real API types:
python demos/onetriangle-transfer/provider/test_connector.py
```

`prefill_worker.py`, `validate_decoder.py`, and `validate_failure.py` provide
reproducible GPU export, native/mapped HTTP comparison and failure-recovery
probes. Preserve their JSON outputs and decoder import/schedule logs. A single
synthetic request is an integration smoke test, not a new quality benchmark.

Completed container/API validation and operational state are recorded in
`results/onetriangle-inference-endpoint-20261007/provider-integration/STATUS.md`.
The October 8 CUDA IPC campaign passed 32/32 mapped cases, 208/208 quality/timing
HTTP requests, nonfinite/replay recovery, and a separate near-limit check at
16,243 context tokens. Median full-answer latency at about 14.7K context was
1,248 ms mapped versus 2,127 ms native (1.70×); short prompts were roughly tied.
These two-H100, single-request measurements do not establish cost savings.
The temporary services were stopped and the original port-8780 endpoint restored.
See `results/onetriangle-inference-endpoint-20261007/provider-integration/FINAL.md`
for the exact scope, raw evidence, tested image identities and provider blocker.

Provider references checked 2026-10-07:

- https://docs.baseten.co/engines/bis-llm/advanced-features
- https://docs.baseten.co/engines/bis-llm/bis-llm-config
- https://docs.vllm.ai/en/v0.31.0/features/disagg_prefill/
- vLLM upstream commit `db9527a46873454610df6dbedf79a36d6bf1a7f6`,
  `kv_connector/v1/base.py`, `example_connector.py`, and
  `v1/attention/backends/flash_attn.py`.
