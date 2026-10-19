# KV-transfer serving infrastructure plan

## Executive decision

Build this as **two colocated GPU serving cells behind one gateway**, not as a generic distributed prefill service first:

1. **Qwen3 1.7B → 8B** using the Lily canonical **G2n8-sup1k** mapper.
2. **Qwen2.5 3B → 72B** using the Round 5 **G2n8-XL + sink1 + 128-token target anchor** mapper.

Keep source prefill, fused mapping, target anchor, and target decode within one NVLink/NVSwitch node. Do not send the mapped cache over ordinary Ethernet in the first deployment.

## Validated artifacts

### 1.7B → 8B

- Deployment code baseline: `lily`.
- Exact models:
  - `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
  - `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`
- Recommended generic artifact: **G2n8-sup1k**, `rc-8660e1807241`.
- The fused mapper is about **0.6B parameters**, maps eight source layers into each target layer, and measured **1.7B prefill + map = 16.6 ms versus 8B prefill = 37.3 ms per 1k tokens on H200**, about **2.2× faster prefill**.
- Evidence: `reports/1016_canonical_generic_map.md`, `METHODS.md`, `kvt/arm.py`, and `kvt/map_fused.py`.

### 3B → 72B

This result is not on the Lily tip. It is on `origin/round4-g2n8` at `97085f30` and uses:

- `Qwen/Qwen2.5-3B-Instruct` at `aa8e72537993ba99e69dfaafa59ed015b17504d1`
- `Qwen/Qwen2.5-72B-Instruct` at `495f39366efef23836d0cfae4fbe635880d2be31`
- Best shipping artifact: **Round 5 G2n8-XL, anchor m=128, sink1**.
- Mapper size: about **336M parameters**.
- Final result: pooled quality advantage over the Qwen2.5 7B native of **+.078, CI [.042, .115]**, with measured 32k TTFT **1401.8 ms versus 1453 ms** for the 7B native.
- Evidence: `origin/round4-g2n8:results/round5-20261017/REPORT.md` and `ROUND5-3B.md`.

## Recommended GPU configurations

### Cheapest credible pilot: 4 × H200 SXM in one NVSwitch node

| GPU | Resident workload |
|---|---|
| GPU 0 | Complete 1.7B → 8B cell: 1.7B source, fused mapper, 8B target, KV pool |
| GPU 1 | Qwen2.5 3B source, fused 3B→72B mapper, source KV/cache workspace |
| GPUs 2–3 | Qwen2.5 72B target, tensor parallel 2, anchor recompute, decode KV pool |

H200 SXM has 141 GB HBM3e, 4.8 TB/s memory bandwidth, and 900 GB/s NVLink. This is the configuration to rent first. It matches the measured H200 path for 1.7B→8B and gives the 72B receiver enough aggregate HBM for BF16 weights, 32k KV caches, serving workspaces, and operating margin.

### H100 alternative: 5 × H100 80 GB minimum

| GPU | Resident workload |
|---|---|
| GPU 0 | Complete 1.7B → 8B cell |
| GPU 1 | 3B source and mapper |
| GPUs 2–4 | 72B target, tensor parallel 3 |

The repository records a 32k OOM when the 72B BF16 receiver was spread across only two 80 GB cards. The tested safe layout used three target GPUs. Use H100 only if H200 capacity is unavailable or the price difference is substantial.

### Initial production node: 8 × H200

Use two independent replicas of each path:

- GPUs 0 and 1: two single-GPU 1.7B→8B cells.
- GPUs 2–4: one 3B→72B cell.
- GPUs 5–7: a second 3B→72B cell.

This provides independent queueing and failure domains, avoids a shared 3B prefill bottleneck, and lets the gateway load-balance whole cells.

### B200 option

B200 has 180 GB per GPU and up to 8 TB/s memory bandwidth. A 72B BF16 receiver can technically fit on one B200, but start with **two B200s per 72B replica**. A single card leaves too little predictable headroom for 32k KV concurrency and serving workspaces. Moving the receiver to FP8 or another quantization is a new model configuration and must repeat the quality gates.

## Runtime architecture

```mermaid
flowchart LR
    C[OpenAI-compatible client] --> G[Gateway and admission controller]
    G -->|pair=1.7B→8B| A1[1.7B source prefill]
    A1 --> M1[Fused G2n8-sup1k map]
    M1 --> D1[8B target decode]
    G -->|pair=3B→72B| A2[3B source prefill]
    A2 --> M2[Fused G2n8-XL map]
    M2 --> R[72B sink1 and tail-128 recompute]
    R --> D2[72B TP decode]
    D1 --> S[SSE token stream]
    D2 --> S
```

## Request flow

1. The gateway validates and tokenizes using the pinned target-family tokenizer and chat template.
2. It selects an explicit deployment ID, mapper digest, context limit, anchor policy, and fallback policy.
3. The source worker prefills only the transferable prefix and produces a source cache.
4. The fused mapper converts the cache directly on GPU. The existing `bridge_cache` path already places target layers on each receiver layer's device.
5. For 3B→72B, the target recomputes the required sink token and final 128 prefix tokens. For 1.7B→8B, use the canonical full mapped-prefix path unless a later validated artifact declares an anchor.
6. The receiver consumes the question or suffix and streams decoding normally.
7. Cache memory is released only after stream completion or cancellation.

## Prefill switch design

The switch should be a small state machine, not a loose router:

- `TOKENIZED`
- `SOURCE_PREFILL_RUNNING`
- `SOURCE_CACHE_READY`
- `MAPPING_RUNNING`
- `TARGET_CACHE_READY`
- `ANCHOR_RUNNING` when configured
- `TARGET_DECODE_RUNNING`
- `COMPLETE`, `CANCELLED`, or `FAILED`

Every request must carry:

- deployment and model revision IDs
- tokenizer and chat-template digest
- mapper file digest
- transfer split and absolute positions
- source and target cache geometry
- sink and anchor policy
- request deadline and cancellation token

The switch must reject mismatched geometry or artifact digests before GPU execution. It must never silently use a different mapper.

## Serving stack

Use:

- A thin custom gateway with an OpenAI-compatible `/v1/chat/completions` streaming surface.
- Persistent Python/CUDA workers based initially on the existing `kvt` model, bridge, fused-map, and decode paths.
- NCCL/NVLink inside the node for the 72B target shards and direct per-layer cache placement.
- Prometheus/OpenTelemetry for request and phase metrics.
- Local NVMe model cache, immutable artifact manifests, and container images pinned by digest.

vLLM's disaggregated-prefill and KV-connector architecture is a useful future integration target. It should not be the first milestone because this system needs a connector that transforms cross-model KV tensors and executes target anchor recompute rather than merely transporting an existing cache.

## Why the components should be colocated

At 32k, the Qwen2.5-72B BF16 cache is roughly 10 GiB per request before allocator overhead. Sending that between machines would consume a meaningful fraction of TTFT even on a 400 Gb/s fabric. The first system should map directly into the receiver GPUs over NVLink/NVSwitch. Multi-node cache transport is a later scale-out optimization, not the baseline.

## Implementation phases

### Phase 0: freeze the two deployable artifacts

- Record exact model revisions, tokenizer hashes, map digests, map precision, fused packing mode, context limits, sink policy, and anchor policy.
- Bring the 3B→72B runtime commits from `origin/round4-g2n8` into a dedicated deployment branch without changing the learned artifact.
- Produce one manifest per deployment and one golden test bundle.

### Phase 1: single-request runtime

- Build one persistent runtime for each pair.
- Implement tokenize → source prefill → fused map → optional anchor → receiver decode → SSE.
- Preserve target absolute positions and target-device placement layer by layer.
- Add native target-prefill fallback as an explicit route, not an automatic hidden behavior.

### Phase 2: gateway and admission control

- Route by deployment ID and requested context/output limits.
- Maintain separate queues for source prefill, mapping/anchor, and decode.
- Start conservatively at one active 32k request per 72B replica, then raise concurrency only from measured HBM peaks.
- Apply backpressure before source prefill so completed source caches do not accumulate while the target is saturated.

### Phase 3: observability

Measure per request:

- queue delay
- tokenization time
- source prefill time
- map time
- cache handoff time
- anchor time
- target first-token time
- decode tokens/s
- peak and steady HBM per GPU
- cache bytes and context length
- cancellations and fallback reason
- deployment and mapper digest

### Phase 4: hardening and rollout

1. Offline replay against committed benchmark rows.
2. Long-context soak tests at 8k, 16k, and 32k.
3. Cancellation and client-disconnect tests during every state.
4. OOM and worker-restart tests.
5. Shadow traffic with outputs discarded.
6. Internal canary, then 5%, 25%, and 100% traffic gates.

## Acceptance gates

### 1.7B → 8B

- Exact artifact and tokenizer identity.
- No regression from committed quality rows beyond the stored confidence intervals.
- At least 2× target-native prefill speedup near the measured long-context operating point on H200.
- No cache geometry, RoPE, or absolute-position failures.

### 3B → 72B

- Reproduce the Round 5 m128+sink1 quality gate.
- Reproduce the transfer arm below the 7B-native TTFT reference on the same hardware class, or establish the corresponding H200 baseline before launch.
- Stable 32k execution without CPU offload.
- No hidden quantization or tokenizer change.

### Service-level

- Streaming starts only after target cache readiness.
- Cancellation frees both source and receiver cache allocations.
- Every response exposes deployment and artifact IDs in internal tracing.
- Native fallback, if used, is visible in metrics and response metadata.

## Validation status after the H200 1.7B → 8B pilot

- The 1.7B → 8B path now runs as a persistent OpenAI-compatible SSE service on one NVIDIA H200. The source and target models, canonical mapper, fused mapping path, and decode runtime are colocated on the GPU as planned.
- The deployed manifest pins both model revisions, mapper file SHA-256 `9cb42f6e83a5804c8e33966d579ffcd41b9ad4ab82df7f1d8efc5a5179e4fab6`, semantic digest `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`, BF16, and a 32,768-token context limit. See `results/serving-qwen3-1p7b-to-8b-h200-20261019/metadata.json`.
- The localhost service campaign completed **61/61** requests across chat, classification, fixed decode, reasoning, 13.35k-token retrieval, and long fixed-decode profiles with zero HTTP or SSE errors. Median TTFT was about **44–46 ms** for short prompts and **293–295 ms** at 13.35k tokens. Fixed-output decode was about **50–52 tokens/s**.
- The repository-native quality replay covers eight benchmarks using the same rows for native 1.7B, mapped 1.7B → 8B, and native 8B. The mapped arm is not quality-equivalent to native 8B, so the stored confidence intervals remain an active rollout gate rather than a completed equivalence claim.
- A second end-user-boundary campaign exercised the deployed service through an SSH tunnel with eight additional cache-busted requests: five short and three 13.4k-token requests. All eight produced valid 160-token streamed outputs. The higher median TTFT, **621 ms short and 1,225 ms long**, measures WAN and tunnel overhead rather than on-host GPU execution.
- Provider and SSE harness tests cover OpenAI-compatible and Anthropic event formats, usage accounting, cache busting, warmup exclusion, invalid outputs, and HTTP failures. The combined suite passes **10/10**.
- The original CLI still has no generic production `serve` subcommand. This pilot uses the dedicated persistent serving entry point and validates the 1.7B → 8B cell, not the gateway, multi-replica admission control, cancellation matrix, or the 3B → 72B cell.
- Full two-path infrastructure acceptance therefore remains blocked on deploying and validating 3B → 72B, then exercising cancellation, OOM recovery, restart, concurrency, and staged traffic gates on the planned multi-GPU node.

## Recommendation

Start with **one 4×H200 SXM/NVSwitch pilot node**. It is the cleanest way to host both pairs exactly as validated while leaving enough HBM for the 72B BF16 receiver. If the pilot meets the gates, move directly to **one 8×H200 production node with two complete replicas of each serving cell**. Do not quantize the targets or split source and target across machines until the exact BF16 deployment is stable.

## External hardware references

- NVIDIA H200 Tensor Core GPU product page: https://www.nvidia.com/en-us/data-center/h200/
- NVIDIA B200 Tensor Core GPU product information: https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/
- vLLM disaggregated prefill documentation: https://docs.vllm.ai/en/latest/features/disagg_prefill/
