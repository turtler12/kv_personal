# OPT-02: CUDA Graph decode buckets

Status: `REJECTED_SEMANTIC_MISMATCH`
Date: 2026-10-21
Branch: `optimization/qwen3-1p7b-to-8b`
Production baseline: OPT-00 at `c274ca3c` runtime behavior, exact Lily mapper
Candidate commit: `38abbcfb`
Rollback commit: `961f8e2e`
Result: `RESULT.md`

## Final decision

The production-shaped candidate failed the exact-output gate on the real H200 service path. Valid 1,713-token and 3,814-token prompts produced different greedy continuations from the production `DynamicCache` baseline even though status, usage, finish reason, and candidate health remained normal. The 1,713-token mismatch reproduced on the first request after a fresh candidate restart. A mutable explicit attention-mask prototype also diverged.

The candidate was reverted and the disposable graph service was stopped. Production remains on the verified OPT-00 baseline. See `RESULT.md` and the `raw/opt02-*.json` evidence.

## Decision question

Can a bounded Transformers `StaticCache` plus reusable CUDA Graph runner reduce real 128-token target decode latency by at least 5% without changing generated tokens, SSE behavior, cancellation, API behavior, or p95 TTFT by more than 5%?

## Feasibility evidence already observed

The exact Qwen3-1.7B to Qwen3-8B mapped boundary was exercised on the production H200 and pinned model revisions.

- DynamicCache changed K/V storage pointers in all 36 target layers on every measured decode step.
- DynamicCache and bounded StaticCache produced identical 8-token greedy traces.
- StaticCache K/V pointers remained unchanged across every step.
- A raw `torch.cuda.CUDAGraph` capture and repeated replay succeeded.
- CUDA Graph, StaticCache eager, and DynamicCache eager produced the identical token trace:
  `3966, 8760, 315, 9252, 47430, 374, 429, 432`.
- Six steady replays measured about 8.01 ms each on the H200 in the small-capacity feasibility shape.
- A 128-token capacity sweep preserved exact tokens at every measured capacity. Against DynamicCache p50 23.48 ms/token, graph replay measured 8.29 ms at capacity 256, 9.97 ms at 1,024, 16.56 ms at 4,096, 43.23 ms at 16,384, and 77.63 ms at 32,768.
- StaticCache therefore wins strongly through capacity 4,096 but loses badly at 16,384 and above because full-capacity attention work dominates.
- The feasibility process peaked at about 22,465 MiB allocated and 22,482 MiB reserved.

Primary evidence: `raw/feasibility-v2.json`, `raw/opt02_feasibility_probe.py`, `raw/bucket-scaling.json`, `raw/opt02_bucket_scaling.py`, `raw/opt02-service-parity.json`, `raw/opt02-fresh-semantic-failure.json`, and `raw/opt02-mask-reuse.json`. Final decision: `RESULT.md`.

This proved feasibility only. The later authenticated HTTP/SSE acceptance run established that the fixed-capacity StaticCache graph path is not semantically equivalent to the production DynamicCache path for all valid prompts, so it was rejected and reverted.

## Frozen behavior

Do not change any of the following in this card:

- source, target, tokenizer, chat template, mapper file, mapper digest, model revisions, dtype, or context limit
- greedy token selection semantics
- stop-token handling
- one SSE delta sequence per request
- cancellation check frequency
- serialized GPU request behavior
- mapped prefix construction or boundary forward
- public OpenAI-compatible request and response schemas

## Candidate architecture

Implement an optional, default-off target decode backend in `kvt/serve.py` or a small dedicated module.

1. Replace target `DynamicCache` only on the graph-enabled path with a Transformers 4.57.3 `StaticCache` sized to a fixed capacity bucket.
2. Seed the persistent static cache from the exact mapped boundary cache using absolute positions `[0, prompt_tokens)`.
3. Maintain stable CUDA buffers for:
   - one-token `input_ids`
   - one-element `cache_position`
   - one-row `position_ids` view
   - selected next token
   - output logits or the minimum retained output needed for exact greedy selection
4. Capture one single-token target forward for each lazily initialized bucket.
5. Reuse the captured graph across requests in that bucket. Do not recapture per request.
6. Select the smallest bucket satisfying `prompt_tokens + max_tokens <= bucket_capacity`.
7. Keep explicit eager fallback for disabled mode, unsupported devices, capture failure, bucket overflow, instrumentation mode, and any runtime invariant failure.
8. Keep cancellation and SSE emission in the Python per-token loop. Do not replay multiple tokens as one uncancellable group.
9. Report one-time cache allocation and capture cost separately from steady replay timing.

Initial production candidates: `256, 512, 1024, 2048, 4096`. Buckets must be lazy so unused caches and graph pools are not allocated. Requests requiring capacity above 4,096 must use the unchanged eager DynamicCache path because measured StaticCache graph replay regressed sharply at 16,384 and 32,768.

## Required implementation sequence

Subagents must follow this order and stop when a gate fails.

### Phase A: exact cache adapter

- Add a helper that creates and seeds a StaticCache from the exact target-geometry boundary cache.
- Add tests for K/V values, absolute positions, cache capacity, stable pointers, and no source-geometry leakage.
- Differentially compare DynamicCache and StaticCache on tiny pinned Qwen3 models for multiple prompt lengths and generation budgets.

### Phase B: reusable graph runner

- Add a bucket-owned runner with stable buffers and a persistent StaticCache.
- Capture only after side-stream warmup and explicit stream synchronization.
- Replay once before reading captured outputs.
- Assert cache object and tensor addresses are unchanged after capture.
- Expose capture count and replay count for tests and health/debug evidence.

### Phase C: service integration

- Add an explicit environment or CLI flag. Default must remain eager/off until H200 acceptance passes.
- Integrate graph replay into the existing per-token cancellation and streaming loop.
- Preserve stop handling so a selected stop token is not emitted or forwarded.
- Preserve final decoder flush, usage accounting, finish reason, lock cleanup, and cancellation cleanup.
- Fall back to eager before a request begins if its graph bucket cannot be used. Do not silently switch cache implementations midway through generation.

### Phase D: validation and benchmarking

Run the local focused suites, exact H200 model checks, and the real authenticated HTTP/SSE workflow described below.

## Correctness gates

All are mandatory.

1. Exact generated token IDs against eager for prompt/output combinations including:
   - short prompt with caps 1, 8, 128
   - immediate stop and later stop
   - 1k prompt with cap 128
   - approximately 13.35k prompt with cap 128
   - bucket-edge and bucket-overflow cases
2. Byte-identical final text and ordered SSE deltas.
3. Identical finish reason, usage, model, and fingerprint fields.
4. Exact absolute position trace and correct cache write slot per step.
5. Stable cache, input, position, selected-token, and retained-output addresses after warmup.
6. Exactly one capture per initialized bucket and zero recaptures during measured steady state.
7. Explicit eager fallback tests for disabled mode, CPU, profiling enabled, capture exception, unsupported bucket, and over-limit request.
8. Cancellation before decode and during early, middle, and late streaming leaves `busy=false`, increments cancellation exactly once, and permits the next request.
9. Authenticated public API matrix remains correct: health, missing/bad/valid auth, JSON, SSE, malformed JSON, missing messages, wrong model, over-limit request, wrong method, and concurrent clients.

## Performance protocol

Use the verified OPT-00 baseline and the candidate as separate real services on the same H200 when possible.

- Freeze clocks or record them and reject unstable runs.
- Instrumentation off.
- Cache-busted prompts.
- Concurrency 1 for the primary latency decision.
- At least 10 warmups per service.
- Alternating or ABBA order with at least 30 measured requests per arm, preferably 50 to 100.
- Primary workload: fixed decode, output cap 128.
- Primary metric: client decode wall, `wall_ms - ttft_ms`.
- Diagnostics: TPOT, full wall, server `decode_total`, server `decode_forward`, capture count, replay count.
- TTFT guards: short prompt and approximately 13.35k prompt.
- Report one-time first-bucket capture latency separately and exclude it from steady-state promotion data.

## Promotion rule

Promote only if all correctness gates pass and:

- candidate p50 client decode wall is at least 5% better than OPT-00
- bootstrap confidence interval supports a positive improvement
- p95 TTFT regression is no more than 5% for short and 13.35k prompts
- no graph recapture occurs in steady-state measurements
- a 1,000-request warm soak has no monotonic allocated, reserved, or process-HBM growth

If the candidate is below 5%, commit the evidence and revert runtime code exactly as OPT-01 did.

## Stop conditions and routing

- If StaticCache is slower because full-capacity masked attention dominates, keep that capacity on the eager path. The measured cutoff for this candidate is above 4,096 tokens. Record future cutoff changes explicitly and route longer-context decode optimization to OPT-04.
- The measured candidate is intentionally limited to buckets at or below 4,096. Promotion still requires the primary 128-token service benchmark on an eligible short prompt plus unchanged eager behavior and TTFT guards on the approximately 13.35k-token fallback path.
- If graph replay is fast but `.item()` or SSE CPU synchronization dominates, record that evidence and route next to OPT-03.
- If graph capture or reset cannot safely reuse one bucket across requests, reject per-request capture because it violates the no-recapture gate.

## Likely files

- `kvt/serve.py`
- a new `kvt/decode_graph.py` if isolation improves reviewability
- `kvt/cache_adapter.py` only if a generic StaticCache helper is justified
- `tests/kvt/test_serve.py`
- new focused graph/cache unit tests under `tests/kvt/`
- HTTP/SSE benchmark and evidence tooling already used by OPT-00 and OPT-01

## Subagent reporting contract

Every implementation or review subagent must report:

- exact files and invariants inspected
- cache and graph ownership model
- fallback behavior
- correctness tests run and observed outputs
- H200 measurements, if any
- unresolved semantic or memory risks
- a clear recommendation: `PROMOTE`, `REJECT_BELOW_THRESHOLD`, `REJECT_SEMANTIC_MISMATCH`, or `BLOCKED`

No subagent may modify the two unrelated dirty Qwen72B result files.
