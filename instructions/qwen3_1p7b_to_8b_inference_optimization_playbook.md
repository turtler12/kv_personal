# Qwen3 1.7B to 8B inference optimization playbook

**Branch:** `optimization/qwen3-1p7b-to-8b`

**Baseline:** `lily` at `cbe254cc` when this branch was created

**Hardware:** one NVIDIA H200 SXM, 141 GB HBM

**Scope:** production inference only. Use Lily's exact downloaded mapper. Do not train or alter the mapper.

This document is the execution contract for subagents improving the Qwen3 1.7B to 8B serving path. Work through one optimization card at a time. A subagent must first prove that its proposed bottleneck exists, then make one controlled change, then run the real acceptance path. Do not promote a change because the code looks faster.

---

## 1. Mission

Improve the latency, throughput, memory behavior, and production reliability of this exact path:

```text
OpenAI chat request
  -> pinned Qwen3 tokenizer and chat template
  -> Qwen3-1.7B source prefill
  -> exact Lily G2n8-sup1k KV mapper
  -> Qwen3-8B boundary token and autoregressive decode
  -> OpenAI-compatible JSON or SSE response
```

The primary product plot is **quality versus TTFT advantage**. Every promoted optimization must produce evidence that can be added to that plot.

### Non-goals

- Do not train, refit, finetune, distill, or otherwise modify the mapper.
- Do not change prompts, chat markup, tokenizer behavior, model revisions, or decoding semantics to manufacture speedups.
- Do not silently fall back to native 8B prefill.
- Do not mix H100, H200, B200, or consumer-GPU timings in one comparison.
- Do not claim that an optimization is faster based on a microbenchmark alone.
- Do not combine multiple optimization ideas in one experiment.
- Do not put API keys, provider credentials, or private endpoint credentials in git.

---

## 2. Frozen deployment identity

Every subagent must verify these values before GPU execution and copy them into its result JSON.

| Item | Frozen value |
|---|---|
| Source | `Qwen/Qwen3-1.7B` |
| Source revision | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Target | `Qwen/Qwen3-8B` |
| Target revision | `b968826d9c46dd6066d109eabc6255188de91218` |
| Service model ID | `kvt-qwen3-1.7b-to-8b` |
| Mapper | Lily canonical `G2n8-sup1k`, `rc-8660e1807241` |
| Mapper file SHA-256 | `9cb42f6e83a5804c8e33966d579ffcd41b9ad4ab82df7f1d8efc5a5179e4fab6` |
| Mapper semantic digest | `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a` |
| Tokenizer digest | `8f69e7e0b56b8bc284018da04d3536a7b76ed917acca2a72daebb7ff8d11a931` |
| Chat-template digest | `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8` |
| Baseline precision | BF16 |
| Maximum context | 32,768 tokens including requested completion |
| Mapper path | fused linear path in `kvt/map_fused.py` |
| Serving path | `kvt/serve.py` |

A digest mismatch blocks the run. Do not regenerate an artifact and assume it is equivalent.

---

## 3. Evidence already available

These numbers establish context. They do not replace a fresh same-process baseline for an optimization experiment.

### Repository H200 evidence

The committed H200 evidence records:

- The repository-native evaluator reproduces Lily's complete reasoning-off table at the published three-decimal precision: all 24 source, mapped, and target score cells match.
- The reproduction uses Lily's historical prompt formats, full item counts, ordering, context-only transfer for the long benchmarks, the pinned model revisions, and the exact canonical mapper.
- 61 of 61 successful localhost service requests across short chat, classification, fixed decode, reasoning, 13.35k-token retrieval, and long fixed decode.
- Approximately 44 to 46 ms median on-host TTFT for short prompts.
- Approximately 293 to 295 ms median on-host TTFT at 13.35k tokens.
- Approximately 50 to 52 output tokens per second.
- 10 of 10 provider and SSE harness tests passing.
- Canonical 1.7B prefill plus mapping at 16.6 ms per 1k tokens versus 37.3 ms for native 8B prefill on H200.

Read `reports/1019_h200_lily_reproduction.md`, `results/lily-reproduction-qwen3-1p7b-to-8b-h200-20261019/`, `docs/kv-transfer-serving-infrastructure-plan.md`, and the evidence they reference before changing the runtime. The smaller chat-format service quality pilot is not interchangeable with Lily's canonical evaluator. It is a service smoke test, while the 24-cell canonical reproduction is the quality baseline.

### Public-boundary acceptance run on 2026-10-21

The authenticated RunPod HTTP route was exercised through the real public interface:

- Valid non-streaming and streaming requests returned HTTP 200.
- Missing and invalid bearer tokens returned HTTP 401.
- Malformed JSON, missing messages, wrong model, and excessive `max_tokens` returned HTTP 400.
- Four concurrent requests all completed successfully.
- OpenAI Python SDK non-streaming and streaming calls both completed successfully.
- Cold proxy restart recovery returned to successful authenticated inference.

WAN-influenced measurements from that run were:

| Workload | Observed value |
|---|---:|
| Approx. 32-word prompt, one output token | 242.6 ms p50 TTFT |
| Approx. 256-word prompt, one output token | 333.8 ms p50 TTFT |
| Approx. 1,024-word prompt, one output token | 389.6 ms p50 TTFT |
| Four concurrent short requests | 965.2 ms wall time, TTFT up to 640.2 ms |
| 64-token streamed decode | 205.7 ms TTFT, 1,871.0 ms total |

These public numbers include network and proxy effects. They support investigating prompt-scaling, serialized scheduling, and decode overhead, but they are not the performance acceptance baseline.

### Honest current status

OPT-00 completed on one H200 on 2026-10-21. The request-correlated harness passed its interface, correlation, shape-soak, disconnect-cleanup, and less-than-1%-p50-overhead gates. It does not claim an inference speedup.

OPT-01 also completed on 2026-10-21 and was **REJECTED_BELOW_THRESHOLD**. Request-local decode input and position buffers preserved exact behavior and improved paired client decode-wall p50 by 1.07%, with a bootstrap 95% interval of 0.78% to 1.34%. That is repeatable but below the preregistered 5% promotion threshold, so the standalone production change was reverted. Two consecutive 1,000-request soaks passed, and steady-state HBM was flat in the second block.

OPT-02 completed on 2026-10-21 and was **REJECTED_SEMANTIC_MISMATCH**. The bounded StaticCache CUDA Graph path was substantially faster in eligible short-context buckets and passed 61 focused tests, but real H200 service requests at 1,713 and 3,814 prompt tokens produced different greedy continuations from the production DynamicCache baseline. The 1,713-token mismatch reproduced on a fresh first capture, and a mutable explicit attention-mask prototype also diverged. The candidate was reverted and the disposable graph service was stopped.

OPT-03 completed on 2026-10-21 and was **REJECTED_BELOW_THRESHOLD**. The guarded ByteLevel incremental decoder preserved exact tokenizer deltas, final text, ordered SSE events, API behavior, cancellation, and recovery. Isolated tokenizer work was 10.24x to 60.45x faster, but real H200 `text_sse` CPU fell only 24.06% at 512 tokens and 34.75% at 1,024, below the preregistered 50% gate, while 128-token p50 wall regressed 3.11%. The candidate was reverted and production remained on OPT-00.

The measured bottleneck order and next actions are now evidence-based:

1. Target decode forward still dominates 128-token completions. OPT-02 proved that fixed-capacity graph replay can be fast, but its StaticCache computation is not exact for all valid prompts. Route target decode work to OPT-04 rather than retrying this graph design without a new numerical-equivalence hypothesis.
2. OPT-03 proved exact incremental streaming is feasible, but its real-service CPU reduction and short-output wall behavior missed the production gates. Do not reintroduce it as a standalone card.
3. For long-context TTFT, source prefill is largest and mapping is second, so OPT-09 and then OPT-05/OPT-06 are the leading TTFT cards.
4. For short prompts, target boundary and source prefill dominate while mapping is only about 6.6 ms. The mapped path is slower than native 8B at 10 to 35 tokens and becomes beneficial by the measured 3,114-token point.
5. The service remains globally GPU-serialized, so OPT-11 is the throughput path rather than a single-request latency card.

Read the `OPT-00/RESULT.md`, `OPT-01/RESULT.md`, `OPT-02/RESULT.md`, and `OPT-03/RESULT.md` evidence before starting the next card.

---

## 4. Repository and collaboration rules

1. Read `CLAUDE.md` before editing. Its hard rules remain binding except for the branch destination explicitly authorized here by the user.
2. The user authorized work on `optimization/qwen3-1p7b-to-8b`. Do not push optimization commits to `lily` and do not merge this branch into `lily` until a promotion decision.
3. Work in the main checkout. Do not create a git worktree.
4. Start every task with `git status --short --branch`.
5. There are pre-existing user modifications in:
   - `results/qwen72b-source-sweep-20261015/make_yarn_plot.py`
   - `results/qwen72b-source-sweep-20261015/yarn-long-context.png`
6. Do not edit, restore, stash, stage, or commit those unrelated files.
7. One subagent owns one optimization card. Do not opportunistically implement later cards.
8. Make implementation and evidence commits small and explicit.
9. Preserve failed results. A rejection is useful evidence.
10. Use this remote-GPU workflow: run CPU tests locally, commit only the owned change, push this optimization branch, manually switch or pull this branch on the pod, then run the mandatory two-example H200 smoke. If the smoke fails, preserve its evidence and repair in a new commit.
11. Do not deploy to the public endpoint or merge to `lily` until all card gates pass.
12. Do not benchmark through the WAN when deciding whether a kernel or runtime change is faster.

---

## 5. How a subagent chooses work

Take the first `READY` card in the priority table whose dependencies are complete.

Before implementing, answer these questions in the task result document:

1. What exact metric is bad?
2. Which profiler observation attributes that metric to this component?
3. What is the smallest code change that tests the hypothesis?
4. Is the proposed change semantics-preserving or quality-changing?
5. What result would cause immediate rejection?
6. What production path will be exercised after the microbenchmark?

If profiling contradicts the card's hypothesis, do not implement it. Mark the card `REJECTED_BY_PROFILE`, preserve the evidence, and recommend the next card.

---

## 6. Required workflow for every optimization

### Step A: freeze the experiment

Create:

```text
results/serving-qwen3-1p7b-to-8b-h200-20261019/optimizations/<CARD-ID>/
  PLAN.md
  environment.json
  baseline.json
  candidate.json
  comparison.json
  raw/
```

`environment.json` must include:

- git commit and dirty paths
- GPU name and UUID
- driver and CUDA versions
- PyTorch, Transformers, Triton, FlashInfer, FlashAttention, and CUTLASS versions when applicable
- all frozen deployment identifiers from section 2
- relevant environment variables
- exact commands

### Step B: establish an in-process baseline

- Load source, mapper, and target once.
- Warm up every measured shape at least five times.
- Run baseline and candidate in the same process when technically possible.
- Rotate baseline and candidate order.
- Use identical token IDs and output limits.
- Use CUDA events for GPU phase timing and wall time for end-to-end timing.
- Synchronize only at declared timing boundaries.
- Record allocator peaks and steady HBM.
- Keep raw samples. Do not report only an average.

### Step C: prove correctness before speed

The minimum sequence is:

1. CPU exactness or reference test for the new code path.
2. Existing relevant unit tests.
3. Two-example H200 smoke, one short and one long.
4. Golden service replay through the actual `kvt.serve` HTTP/SSE interface.
5. Representative benchmark replay if the changed component can affect logits, cache values, positions, or generated tokens.
6. Before promotion, rerun the exact Lily canonical evaluator and preserve the 24-cell three-decimal reproduction. A reduced diagnostic subset may be used during development, but it cannot promote the change.
7. For changes touching attention, mapping, cache layout, positions, allocation, or scheduling, run successful 8k, 16k, and 32k context soaks and record peak HBM.
8. Exercise cancellation or client disconnect while queued, after source prefill, after mapping, after target-cache readiness, and during decode or SSE delivery. Record any uninterruptible GPU region honestly. Every path must release request-owned source and target cache allocations.
9. For changes touching memory ownership or scheduling, inject an OOM or equivalent bounded allocation failure and exercise worker or proxy restart recovery before promotion.

### Step D: benchmark the real path

At minimum, measure these prompt and output shapes locally:

| Prompt tokens | Output tokens | Purpose |
|---:|---:|---|
| 32 | 1 | short TTFT and launch overhead |
| 256 | 1 | short prefill scaling |
| 1,024 | 1 | mapper crossover |
| 4,096 | 1 | medium-context TTFT |
| 8,192 | 1 | long-context mapper behavior |
| 13,350 | 1 | comparison with committed service evidence |
| 32 | 128 | decode throughput |
| 1,024 | 128 | mixed prefill and decode |
| 13,350 | 128 | long-context decode stability |

Use at least 30 measured repetitions for short shapes and at least 10 for long shapes unless GPU cost requires a declared reduction. Report p50, p95, bootstrap confidence intervals, and raw counts.

For scheduling changes, additionally run concurrency 1, 2, 4, and 8 with a fixed arrival trace. Report throughput, per-request TTFT, queue delay, p95 latency, errors, cancellations, and peak HBM.

### Step E: decide

A card may be `PROMOTED` only when:

- all required quality and interface gates pass
- the exact Lily 24-cell reproduction remains intact at published three-decimal precision
- 8k, 16k, and 32k context soaks pass when the changed component participates in those paths
- cancellation, disconnect, and failure cleanup release all request-owned cache allocations
- the mapped path retains at least a 2x prefill advantage over the same-process native-8B baseline near the validated long-context operating point, unless the user explicitly accepts a different tradeoff
- the real serving path improves the metric the card targets
- the improvement is repeatable
- p95 does not materially regress without an explicit accepted tradeoff
- memory does not introduce a lower safe context or concurrency limit
- failure and cancellation cleanup still work

As a default decision threshold, require at least a 5% improvement in the targeted end-to-end metric and a bootstrap interval that does not straddle zero. A smaller change may be retained only if it unlocks a later card and is disabled by default until that later card is validated.

---

## 7. Correctness and quality gates

### Semantics-preserving track

Cards marked `EXACT` must preserve:

- rendered prompt token IDs
- absolute positions and cache geometry
- stop-token handling
- generated token IDs on the golden deterministic suite
- finish reason
- usage accounting
- JSON and SSE event ordering
- cancellation cleanup
- mapper and model identity metadata

For mapper kernels, compare against the existing fused PyTorch implementation and the per-head reference. Store:

- K and V maximum absolute error
- K and V mean absolute error
- first-logit maximum absolute error
- FP32 KL from reference to candidate
- generated token IDs

Use existing repository tolerances when a bound already exists. If no bound applies, do not invent a permissive one after seeing results. Pre-register it in `PLAN.md` from the baseline's observed numerical noise and the repository's closest validated kernel test.

### Quality-changing track

FP8, reduced precision, approximate attention, or altered decoding belongs to a separate `QUALITY_CHANGING` track. It must not replace the BF16 exact path until it passes the committed benchmark suite and receives an explicit promotion decision.

The quality versus TTFT plot must visually distinguish exact-path optimizations from quality-changing variants.

---

## 8. Observability required before optimization

Every request must expose or log these phases separately:

- request validation
- tokenization and chat rendering
- queue delay
- source prefill
- source RoPE removal and feature packing
- key mapper GEMM
- value mapper GEMM
- target RoPE application and cache materialization
- target boundary forward
- first-token selection
- per-token target decode
- token-to-text conversion and SSE emission
- cleanup

Add NVTX ranges for the GPU phases. Collect:

1. Nsight Systems for CPU launch gaps, synchronization, stream overlap, and kernel chronology.
2. Nsight Compute on the dominant kernels for achieved bandwidth, tensor-core utilization, occupancy, register pressure, and roofline position.
3. PyTorch memory snapshots or equivalent allocator statistics around source prefill, mapping, boundary, steady decode, cancellation, and completion.

Instrumentation overhead must be disabled by default or shown to be negligible.

---

## 9. Priority queue

| Order | Card | Track | Status | Primary target |
|---:|---|---|---|---|
| 0 | OPT-00 phase benchmark and profiler harness | EXACT | COMPLETE | trustworthy evidence |
| 1 | OPT-01 allocation-free decode step | EXACT | REJECTED_BELOW_THRESHOLD, 1.07% | decode latency |
| 2 | OPT-02 CUDA Graph decode buckets | EXACT | REJECTED_SEMANTIC_MISMATCH | launch overhead and TPOT |
| 3 | OPT-03 incremental text streaming | EXACT | REJECTED_BELOW_THRESHOLD | CPU and SSE overhead |
| 4 | OPT-04 FlashInfer or XQA decode backend | EXACT | READY, install and profile first | decode attention |
| 5 | OPT-05 fused source-feature and inverse-RoPE kernel | EXACT | READY | mapper TTFT |
| 6 | OPT-06 persistent dual K/V mapper GEMM | EXACT | BLOCKED on OPT-05 | mapper TTFT |
| 7 | OPT-07 direct target-cache write and target RoPE fusion | EXACT | BLOCKED on OPT-06 | copies and HBM traffic |
| 8 | OPT-08 prefill-map overlap | EXACT | BLOCKED on OPT-07 | long-context TTFT |
| 9 | OPT-09 FlashAttention-3 source prefill | EXACT | READY, verify backend first | long-context prefill |
| 10 | OPT-10 fused target transformer decode primitives | EXACT | BLOCKED on OPT-02 profiling | TPOT |
| 11 | OPT-11 paged KV and continuous batching | EXACT | READY as separate throughput track | production throughput |
| 12 | OPT-12 mapped-prefix cache reuse | EXACT | BLOCKED on OPT-11 | repeated-prefix TTFT |
| 13 | OPT-13 1.7B draft and 8B speculative verification | EXACT semantics | BLOCKED on OPT-04 | decode throughput |
| 14 | OPT-14 memory pools and workspace reuse | EXACT | READY | allocator stability |
| 15 | OPT-15 FP8 mapper, model, or KV cache | QUALITY_CHANGING | HOLD | HBM and throughput |

The ordering is a default, not permission to skip profiling. OPT-11 may move earlier if queueing and concurrency are the product bottleneck. Mapper cards should move earlier if long-prompt TTFT dominates the product workload.

---

# Optimization cards

## OPT-00: phase benchmark and profiler harness

**Goal:** establish the trusted local baseline and identify the top three bottlenecks.

### Required work

- Extend or wrap `kvt/serve.py` so phase timings are emitted as structured JSON without changing the response contract.
- Separate the current `mapped_prefill_boundary` aggregate into source prefill, map, cache handoff, and target boundary.
- Add NVTX ranges around every phase in section 8.
- Add a local HTTP/SSE benchmark that uses the real server, not a copied model loop.
- Add cache-busting and warmup controls.
- Add a profiler launch mode that runs a bounded, fixed request inventory.
- Produce the full shape matrix from section 6.
- Collect a same-process native-8B prefill baseline on identical token IDs and output limits so the quality-versus-TTFT plot measures an actual TTFT advantage rather than absolute mapped-service latency.

### Likely files

- `kvt/serve.py`
- `kvt/arm.py`
- `kvt/map_fused.py`
- `kvt/benchmarks/evidence_inference.py`
- `tests/kvt/test_serve.py`
- a new benchmark tool under `tools/`

### Acceptance

- Timing fields reconcile with end-to-end wall time within documented overhead.
- Instrumentation-off performance differs from the original path by less than 1% p50.
- Local JSON, SSE, cancellation, malformed request, and over-limit paths still pass.
- The result identifies the largest wall-time phase for short TTFT, long TTFT, and 128-token decode.
- The result includes same-process mapped-path and native-8B TTFT samples for every primary plot length.

---

## OPT-01: allocation-free decode step

**Outcome:** `REJECTED_BELOW_THRESHOLD` on 2026-10-21. Exact behavior and API gates passed, but paired real-service client decode-wall p50 improved only 1.07% against a 5% threshold. See `optimizations/OPT-01/RESULT.md`. Reintroduce this buffer reuse only as an internal prerequisite of a later validated card.

**Hypothesis:** repeated creation of token and position tensors plus Python object churn contributes measurable per-token overhead.

The current loop constructs new `torch.tensor` objects for the token and position every step in `KVTChatRuntime.generate`.

### Candidate work

- Preallocate one-token input, position, and position-ID buffers at request start.
- Update them in place.
- Reuse stable model kwargs and cache references where safe.
- Avoid unnecessary slicing or temporary logits tensors.
- Preserve cancellation checks and per-token streaming.

### Do not do

- Do not introduce CUDA Graphs in this card.
- Do not change the attention backend.
- Do not alter token selection.

### Acceptance

- Exact generated token IDs and SSE deltas on the golden suite.
- At least 5% improvement in 128-token decode wall time or clear profiler evidence that this card is below the decision threshold.
- No allocator growth across a 1,000-request soak.

---

## OPT-02: CUDA Graph decode buckets

**Final status:** `REJECTED_SEMANTIC_MISMATCH`. See `results/serving-qwen3-1p7b-to-8b-h200-20261019/optimizations/OPT-02/RESULT.md`. The bounded StaticCache graph path was fast but changed generated tokens on valid 1,713-token and 3,814-token real-service requests. Do not reimplement this design without a new exactness hypothesis and DynamicCache reference checks across prompt lengths.

**Hypothesis:** the one-token target decode is launch-bound enough that graph replay reduces TPOT.

### Candidate work

- Capture target decode for fixed cache-capacity buckets.
- Use stable input, position, logits, and cache addresses.
- Preallocate bucket workspaces.
- Select the smallest safe bucket for each request.
- Keep eager fallback explicit for unsupported shapes.
- Report graph-capture cost separately from steady-state replay.

### Risks

- Dynamic cache growth invalidating addresses.
- Incorrect absolute positions.
- Cancellation delayed by overly large replay groups.
- Hidden recapture costs.

### Acceptance

- Exact deterministic output and position traces.
- No graph recapture during the measured steady-state requests.
- At least 5% better p50 TPOT and no more than 5% p95 TTFT regression.
- Eager fallback covered by tests.

---

## OPT-03: incremental text streaming

**Final status:** `REJECTED_BELOW_THRESHOLD`. See `results/serving-qwen3-1p7b-to-8b-h200-20261019/optimizations/OPT-03/RESULT.md`. Exact tokenizer, SSE, API, concurrency, cancellation, and recovery gates passed, but real H200 `text_sse` CPU reductions of 24.06% at 512 output tokens and 34.75% at 1,024 missed the 50% gate, and 128-token p50 wall regressed 3.11%. The candidate was reverted. Retain it only as a tested internal component of a later end-to-end winning card.

**Hypothesis:** decoding the full generated token list after every token causes increasing CPU work and avoidable SSE latency.

`StreamDecoder.push` currently calls `tokenizer.decode(self.ids)` over the complete generated sequence each time.

### Candidate work

- Use the tokenizer's incremental decoder if available and behaviorally identical.
- Otherwise maintain a bounded byte/token suffix sufficient for UTF-8 and tokenizer merge stability.
- Move non-critical text assembly away from the GPU request lock if ordering can remain exact.

### Acceptance

- Byte-identical final text and event-concatenated text for multilingual, emoji, partial UTF-8, special-token, and ordinary prompts.
- Exact stop behavior.
- Lower CPU time in streaming for 128, 512, and 1,024 output tokens.
- No increase in time from GPU token readiness to SSE write.

---

## OPT-04: FlashInfer or XQA decode backend

**Final status:** `REJECTED_BY_PROFILE`. See `results/serving-qwen3-1p7b-to-8b-h200-20261019/optimizations/OPT-04/RESULT.md`. The production path already uses PyTorch FlashAttention through SDPA. An isolated FlashInfer 0.3.1 HND probe passed the numerical gate and accelerated the attention microkernel at medium and long cache lengths, but attention was only 2.49% of short-context target kernel time and FlashInfer was slower at 32 cached tokens. Even eliminating short-context attention entirely cannot meet the required 5% 128-token service-wall improvement, so no serving integration was attempted and production remains on OPT-00.

**Hypothesis:** a decode-specialized paged attention kernel outperforms the generic Transformers attention path for one-token Qwen3 decoding.

### Decision work before implementation

- Confirm the dominant target decode kernel in Nsight Systems and Nsight Compute.
- Determine whether attention, GEMM, launch overhead, or CPU synchronization dominates.
- Verify Qwen3 geometry, GQA layout, RoPE convention, and cache format support.

### Candidate work

- Add an optional backend adapter behind an explicit flag.
- Convert or directly maintain the KV cache in the backend's required layout.
- Keep the current eager backend as reference and fallback.

### Acceptance

- Exact deterministic generated tokens on the golden suite.
- First-logit numerical comparison pre-registered before the GPU run.
- At least 5% better 128-token decode wall time on the real service path.
- No regression at 13.35k prompt tokens.

---

## OPT-05: fused source-feature and inverse-RoPE kernel

**Hypothesis:** `_source_features` is HBM-traffic and allocation heavy because it concatenates source layers, removes RoPE, writes `X`, and later rereads `X` for GEMM.

### Candidate work

Implement a Triton or CUTLASS/CuTe prototype that:

- reads selected source key layers once
- removes source RoPE in registers
- writes a mapper-ready tiled feature layout
- packs values through the same selected-layer schedule
- eliminates `torch.cat`, Python layer loops, and unnecessary permutations

Start with the exact canonical shared-mode G2n8-sup1k geometry. Do not generalize until the production shape wins.

### Acceptance

- Compare K and V features against `_source_features` over multiple lengths and position offsets.
- Preserve full mapper outputs and generated tokens within the exact-path gate.
- Demonstrate lower feature-preparation time and lower peak temporary memory in the real mapped request.

---

## OPT-06: persistent dual K/V mapper GEMM

**Hypothesis:** separate Python chunk loops and separate K/V GEMM launches leave Hopper tensor-core and memory-pipeline performance unused.

### Candidate work

- Prepack mapper weights into the chosen kernel's native tiled layout at startup.
- Use Hopper TMA for asynchronous weight and activation movement.
- Use WGMMA tensor-core operations with warp-specialized producer and consumer groups.
- Process key and value work in one persistent launch or one grouped launch.
- Autotune token tile, K tile, warp count, stages, and residency for the canonical mapper.
- Keep a reference PyTorch path behind a flag.

### Required profiler evidence

- achieved HBM bandwidth
- tensor-core utilization
- occupancy
- register and shared-memory pressure
- launch count
- time split between packing, key GEMM, and value GEMM

### Acceptance

- Full mapper numerical and generation gates pass.
- At least 10% improvement in mapper wall time at 1k, 8k, and 13.35k tokens, or a documented reason the kernel is not the limiting phase.
- Startup packing cost is amortized and excluded only when the production worker also packs once.

---

## OPT-07: direct target-cache write and target-RoPE fusion

**Hypothesis:** materializing `keys`, `values`, permutations, and final `CacheLayer` views creates avoidable HBM traffic and allocations.

### Candidate work

- Make the mapper epilogue write directly into the target decoder's production KV layout.
- Apply target RoPE in the key epilogue.
- Avoid an intermediate `[B, target_layers, heads, T, dim]` tensor when possible.
- Preserve per-layer target-device placement.
- Add explicit cache-layout metadata and assertions.

### Acceptance

- Cache geometry and absolute-position tests across lengths and nonzero offsets.
- Exact service output on the golden deterministic suite.
- Lower map plus handoff wall time and lower peak HBM.
- Cancellation and exception cleanup release the direct-write cache.

---

## OPT-08: overlap source prefill and mapping

**Hypothesis:** layerwise or chunkwise mapping can begin before all source prefill and feature preparation has completed.

### Candidate work

- Determine whether the source cache becomes safely consumable layerwise or token-chunkwise.
- Use dedicated CUDA streams and events for producer and mapper stages.
- Bound in-flight temporary memory.
- Preserve deterministic dependency ordering.

### Reject early if

- the Transformers source forward exposes the cache only after a global synchronization
- overlap lowers isolated phase time but increases end-to-end TTFT
- register, HBM, or SM contention slows source prefill more than mapping gains

### Acceptance

- Nsight Systems visibly demonstrates overlap.
- End-to-end long-prompt TTFT improves at least 5%.
- Output and cache gates pass.

---

## OPT-09: FlashAttention-3 source prefill

**Hypothesis:** the 1.7B source prefill for long prompts benefits from a Hopper-specialized attention backend.

### Candidate work

- Verify which attention backend the pinned source currently uses.
- Add an explicit FlashAttention-3 configuration without changing model weights or tokenizer behavior.
- Validate attention masks, causal semantics, Qwen3 RoPE, GQA geometry, and cache output.

### Acceptance

- Source cache numerical comparison before mapping.
- Full mapped output comparison after mapping.
- Long-prompt source-prefill and TTFT improvement.
- No short-prompt regression large enough to outweigh the long-prompt gain.

---

## OPT-10: fused target transformer decode primitives

**Hypothesis:** target decode remains limited by launch count and HBM traffic outside attention.

### Candidate candidates, chosen one at a time

- RMSNorm plus QKV projection
- RoPE plus KV append
- gate/up projection plus SiLU multiply
- down projection plus residual
- residual plus next RMSNorm
- LM head plus greedy argmax

A subagent must select only the top profiler-supported fusion. Each fusion is its own experiment and commit.

### Acceptance

- Layer-output and final-logit comparison against the pinned target.
- Exact generated tokens.
- Reduced launch count and improved real decode wall time.

---

## OPT-11: paged KV cache and continuous batching

**Hypothesis:** the current global GPU lock is the primary production-throughput bottleneck under concurrent load.

The service currently reports `gpu_serialized: true` and processes one GPU request at a time.

### Candidate work

- Introduce request state objects and iteration-level scheduling.
- Use paged target KV allocation with deterministic block ownership.
- Separate source prefill, mapping, boundary, and decode queues.
- Apply backpressure before source prefill.
- Prevent completed mapped caches from accumulating while decode is saturated.
- Preserve per-request SSE order and cancellation.

### Acceptance

- Concurrency 1 remains within 5% of the best single-request latency unless an explicit tradeoff is accepted.
- Throughput improves at concurrency 2, 4, and 8.
- No cross-request KV contamination.
- Cancellation and failures release all blocks.
- A long soak has zero allocation leaks and zero incorrect responses.

---

## OPT-12: mapped-prefix cache reuse

**Hypothesis:** repeated system prompts or shared document prefixes can skip source prefill and mapping.

### Candidate work

- Key entries by all deployment identities, exact token IDs, positions, mapper digest, precision, and cache layout.
- Use tenant isolation or tenant salt.
- Add bounded LRU eviction based on bytes, not entry count.
- Never cache private prompts across tenants.
- Emit an explicit cache-hit metric.

### Acceptance

- Hit and miss outputs are identical.
- Digest, tokenizer, position, or tenant mismatch forces a miss.
- Repeated-prefix TTFT improves materially.
- Eviction and cancellation do not leak HBM.

---

## OPT-13: 1.7B draft and 8B speculative verification

**Hypothesis:** the resident 1.7B source can draft multiple output tokens while the 8B target verifies them in fewer sequential steps.

### Important distinction

The source model has already prefetched the prompt, but its output distribution is not the target distribution. Only a correct verifier may preserve target decoding semantics. Do not report ordinary source continuation as speculative decoding.

### Candidate work

- Start with deterministic greedy target decoding.
- Pre-register the verification and rejection algorithm.
- Measure acceptance length and verifier cost by prompt regime.
- Keep ordinary target decode as fallback.

### Acceptance

- Token-for-token equality with ordinary greedy 8B decoding.
- Better output tokens per second on the real service path.
- No TTFT or memory regression that invalidates the target use case.
- Report acceptance-rate distributions, not only an average.

---

## OPT-14: memory pools and workspace reuse

**Hypothesis:** stable source, mapper, boundary, and decode workspaces reduce allocator overhead and fragmentation.

### Candidate work

- Preallocate bounded workspaces by context bucket.
- Reuse mapper feature and output storage where it does not conflict with direct-cache work.
- Use explicit ownership and cleanup on success, error, and cancellation.
- Record reserved versus allocated memory.

### Acceptance

- No output changes.
- Lower allocator calls or fragmentation in profiler evidence.
- Stable HBM across a 1,000-request mixed-length soak.
- No retained request data after completion.

---

## OPT-15: FP8 mapper, model, or KV cache

**Track:** `QUALITY_CHANGING`. Keep on hold until the exact BF16 path is stable.

Treat these as three separate experiments:

1. FP8 mapper inputs and weights
2. FP8 target weights or GEMMs
3. FP8 KV cache

Do not combine them. Each must produce its own quality versus TTFT point.

### Acceptance

- Full committed quality replay with paired confidence intervals.
- Long-context stability and overflow checks.
- A real TTFT, throughput, or capacity win.
- Explicit deployment ID that cannot be confused with BF16.
- No promotion without user approval after reviewing the quality tradeoff.

---

## 10. Result document template

Every card must end with a `RESULT.md` containing:

```markdown
# <CARD-ID> result

Status: PROMOTED | REJECTED | BLOCKED | REJECTED_BY_PROFILE
Commit: <sha>
Baseline commit: <sha>
GPU: <exact model and UUID>

## Hypothesis

## Frozen identities

## Profile evidence before implementation

## Change made

## Correctness evidence

## Real service benchmark

| Shape | Baseline p50 | Candidate p50 | Delta | 95% CI |
|---|---:|---:|---:|---:|

## p95, throughput, and memory

## Quality versus TTFT point

## Failures and limitations

## Decision and next card
```

`comparison.json` must contain machine-readable status, metrics, confidence intervals, digests, and artifact paths.

---

## 11. Quality versus TTFT plot contract

The final plot should have one point per validated configuration:

- **X-axis:** p50 TTFT or TTFT advantage versus native 8B, with separate panels for short, 1k, 8k, and 13.35k prompts.
- **Y-axis:** mapped quality or quality retention on the fixed Lily benchmark rows.
- **Error bars:** TTFT bootstrap interval and quality paired confidence interval.
- **Marker family:** exact BF16, exact scheduling/runtime, speculative verification, and quality-changing precision variants.
- **Labels:** card ID and git commit.

Do not use WAN timings for the primary plot. A separate end-user-boundary plot may include public proxy latency.

---

## 12. Suggested subagent assignments

Use specialists sequentially, not as an uncoordinated broad swarm:

1. **Profiler agent:** OPT-00 only. Produces the bottleneck ranking.
2. **Decode-runtime agent:** OPT-01, then OPT-02 if OPT-01 is promoted or shown insufficient.
3. **Streaming/CPU agent:** OPT-03.
4. **Decode-kernel agent:** OPT-04 and profiler-selected portions of OPT-10.
5. **Mapper-kernel agent:** OPT-05, OPT-06, and OPT-07 one at a time.
6. **Pipeline-overlap agent:** OPT-08 only after direct-cache mapping is stable.
7. **Prefill agent:** OPT-09.
8. **Scheduler agent:** OPT-11, then OPT-12.
9. **Speculative-decoding agent:** OPT-13.
10. **Memory agent:** OPT-14.
11. **Quantization agent:** OPT-15 only after explicit approval.
12. **Independent reviewer:** reviews correctness evidence and benchmark methodology before each promotion.

The coordinator must not assign two agents to edit the same hot-path files concurrently.

---

## 13. First action

Start with **OPT-01**. Preserve OPT-00 as the frozen measurement harness. Do not combine buffer reuse with CUDA Graph capture in the same card. If OPT-01 does not clear the five-percent real-service threshold, preserve the result and use its updated trace to decide between OPT-02 and OPT-10.

For a workload dominated by long prompts with one or very few output tokens, the coordinator may instead assign OPT-09 first, but must document that product workload assumption and keep the same quality-versus-TTFT protocol.

---

## 14. External primary references for subagents

These are starting points, not evidence that a card will work in this repository. Recheck the current upstream documentation before implementation, pin versions, and validate the real KVT path.

- PyTorch CUDA semantics and graph capture: <https://docs.pytorch.org/docs/stable/notes/cuda.html>
- PyTorch `torch.compile` modes and CUDA-graph options: <https://docs.pytorch.org/docs/stable/generated/torch.compile.html>
- FlashInfer attention and single/batch decode APIs: <https://docs.flashinfer.ai/api/attention.html>
- Official FlashAttention repository and Hopper FlashAttention-3 implementation: <https://github.com/Dao-AILab/flash-attention>
- Triton tutorials for fused attention, grouped GEMM, and persistent matmul: <https://triton-lang.org/main/getting-started/tutorials/>
- NVIDIA Hopper tuning guide for TMA, occupancy, and asynchronous execution: <https://docs.nvidia.com/cuda/hopper-tuning-guide/>
- NVIDIA CUTLASS 3.x GEMM API and Hopper warp-specialized persistent schedules: <https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html>
- NVIDIA CUTLASS Hopper build and integration quickstart: <https://docs.nvidia.com/cutlass/latest/media/docs/cpp/quickstart.html>
- vLLM automatic prefix caching and tenant cache salts: <https://docs.vllm.ai/en/latest/design/prefix_caching/>
- TensorRT-LLM KV-cache reuse: <https://nvidia.github.io/TensorRT-LLM/0.18.2/advanced/kv-cache-reuse.html>
- NVIDIA Transformer Engine FP8 inference overview: <https://docs.nvidia.com/deeplearning/transformer-engine/index.html>

When upstream guidance conflicts with the frozen KVT correctness contract, preserve KVT semantics and reject the optimization.
