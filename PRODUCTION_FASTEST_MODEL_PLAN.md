# Fastest Relevant Production Model Plan

**Status:** planning only, no GPU work authorized yet
**Prepared:** 2026-09-03
**Primary model:** `Qwen/Qwen3.6-35B-A3B-FP8`
**Freshness lane:** `Qwen/Qwen3.8-27B-FP8` after the primary speed claim
**Primary competitor:** Wafer's public Qwen3.6-35B-A3B endpoint and published 8x MI355X ATOM result

## 0. Interpretation and assumptions

The original request left several terms implicit. This plan uses the following interpretations and keeps them visible so they can be changed without silently changing the goal:

1. **“KB Cache repository” means this `kv_cache` repository.** The match is based on its DFlash, speculative-decoding, KV-transfer, LMCache, and production-comparison work. No separate repository named literally `KB Cache` was present in the requested parent folder.
2. **“Wafer” means Wafer AI at `wafer.ai`.** Its official Qwen3.6 and GLM inference posts match the request's inference-competition context.
3. **“Make the fastest model” means build the fastest production inference endpoint for an existing commercially useful open-weight model.** It does not mean pretrain a new foundation model. The technologies named in the request are inference techniques, and the request asks for production.
4. **“Beat Wafer” means an apples-to-apples same-model result first, followed by an ordinary public-endpoint result from an independent evaluator.** It does not mean using more expensive hardware, a smaller model, a hidden quantization, or a cache-only workload and calling that an unconditional victory.
5. **“Relevant” means demonstrated adoption plus current task quality and a commercially usable license.** The primary evidence is monthly Hugging Face usage, ecosystem artifacts, Apache-2.0 licensing, and agentic/coding capability.
6. **The GPU type and quantity are unresolved inputs.** The plan specifies the preferred allocation and a limited two-H100 fallback, but no hardware-dependent speed result is claimed before access is provided.

The model recommendation and implementation order remain valid under these interpretations. If the intended competitor was not Wafer AI, or if “model” meant training a new base model, the selection and benchmark contract must be reopened before GPU execution.

## 1. Decision

Build the first production endpoint around **Qwen3.6-35B-A3B-FP8**.

This is the best initial target because it combines:

- **Demand:** the official Hugging Face checkpoint reports 4.56 million downloads in the last month, 240 adapters, and 785 quantizations as of 2026-09-03.
- **Commercial usability:** Apache-2.0 weights and production support in vLLM, SGLang, KTransformers, and ATOM.
- **Useful quality:** 35B total parameters, only 3B active per token, strong coding/tool-use results, multimodal input, and 262K native context.
- **Speed-friendly architecture:** sparse MoE, only ten full-attention layers, GQA, official FP8 weights, FP8 KV support, and a target-trained multi-token-prediction (MTP) head.
- **A measurable opponent:** Wafer publishes a reproducible configuration and explicit Qwen3.6 targets. We can make an apples-to-apples claim instead of declaring victory on an obscure model or incomparable workload.
- **Fit with this repository:** the repository already has working speculative-decoding, DFlash, LMCache, KV-transfer, exactness, and paired-latency harnesses. Qwen3.6 needs a new backend and new target-native draft work, but the measurement and state-machine lessons transfer.

Do **not** make Qwen3-8B the product flagship. It is the fastest proven repository control, with DFlash reaching 2.154x geometric-mean speedup, but it is no longer differentiated enough in quality or freshness. Use it only as a systems canary.

Do **not** start with Qwen3.8-27B despite its stronger freshness signal, 5.25 million monthly downloads, and excellent agentic quality. It is a dense 27B model, so every decode step reads far more active weight than Qwen3.6's 3B-active MoE. It should become the second endpoint after the platform wins a public benchmark. The same MTP, caching, scheduler, and serving work can then be carried forward.

## 2. What “fastest” means

There is no honest single fastest number. We will publish a scorecard with three independent contracts.

### Contract A: direct Wafer challenge

Run two explicitly separate comparisons.

**A1, Wafer configuration reproduction:** match Wafer's published internal workload and node:

- model: Qwen3.6-35B-A3B official FP8 checkpoint
- workload: 10,000 input tokens and 1,500 forced output tokens
- streaming with server-authoritative usage counting
- full OpenAI-compatible production request path
- 128K available context
- `ignore_eos` for the fixed-length decode test
- same 8x MI355X node and ATOM TP=4, DP=2 starting point

**A2, independent Artificial Analysis:** expose the ordinary public endpoint and comply with methodology version 2.2.0:

- unique approximately 10K-input prompts with at least 1,500 answer tokens
- `temperature=0.6` for the reasoning model and `top_p=1`
- output speed measured after the first token using standardized `o200k_base` token counts
- TTFT includes public-network latency from Artificial Analysis in `us-central1-a`
- the published number is the rolling p50 across repeated measurements over 72 hours
- no traffic detection, special routing, dedicated benchmark capacity, or benchmark-only configuration

**Public targets to beat with 95% confidence in A1, then confirm through A2:**

| Metric | Wafer published result | Our promotion gate |
|---|---:|---:|
| Single-stream output speed | 430 tok/s | **>= 452 tok/s** p50, a 5% margin |
| Single-stream TTFT | 337 ms | **<= 320 ms** p50 |
| Saturated aggregate output | 14,986 tok/s/node at 10 RPS | **>= 15,735 tok/s/node** at equal or lower RPS |
| Saturated TTFT | 1,904 ms p50 / 3,636 ms p95 | **<= 1,904 / 3,636 ms** |
| Success rate | 100% | **100%** |
| Quality | FP8, reported GSM8K 96.7% | no statistically meaningful regression from our frozen FP8 target baseline |

A result on H100, H200, B200, or B300 is useful engineering evidence but is **not** a same-hardware victory over Wafer. It must report tokens/s/GPU, tokens/s/node, power when available, and GPU cost separately.

### Contract B: interactive agent endpoint

This is the user-facing latency contract, not a 1,500-token synthetic decode:

- prompt strata: 256, 2K, 10K, 32K, and 128K tokens
- outputs: 128, 512, 1,500, and 8K tokens
- concurrency: 1, 4, 8, 16, 32, then saturation
- traffic mix: 50% coding/agent, 20% tool calling, 15% document/VLM, 15% general chat
- report p50/p95/p99 TTFT, time per output token, inter-token latency, end-to-end latency, goodput under SLO, and failure rate

Initial SLOs:

- p95 TTFT under 500 ms at 10K input and moderate load
- p95 inter-token latency under 3 ms in the single-stream speed tier
- p99 server error rate below 0.1%
- no queue starvation for long-context requests

### Contract C: repeated-prefix and agent-loop workload

This is where KB Cache can be a differentiated product rather than another tuned engine:

- shared system/repository prefix: 8K, 32K, and 128K tokens
- cache hit rates: 0%, 25%, 60% (Wafer's GLM workload), and 90%
- multi-turn append lengths: 128 to 2K tokens
- report cold TTFT, warm TTFT, cache lookup/transfer time, bytes transferred, hit rate, eviction rate, and dollar cost per completed task

The launch claim can be “fastest Qwen3.6 for cached agent workloads” only if the cold path remains competitive and the exact cache-hit path wins end to end.

## 3. Honest interpretation of existing repository evidence

The repository already proves several useful components, but not this product:

1. **DFlash works when trained for the exact target.** Qwen3-8B DFlash achieved 2.136x paired-median and 2.154x geometric-mean speedup with exact canonical outputs on 12/12 confirmation runs (`DFLASH_KV_CAMPAIGN.md`).
2. **Conventional exact speculation is dependable.** Qwen3-8B to Qwen3-32B-AWQ reached 1.251x paired-median speedup with 12/12 exact outputs. A Llama-3.1-8B-AWQ draft against Llama-3.3-70B BF16 has already produced a 1.268x paired-median speedup on the first four-prompt screen (`LARGE_MODEL_LATENCY_CAMPAIGN.md`).
3. **Cross-model KV mapping is not an exact production path.** The confirmed 4B to mapped-32B arm improved 8K TTFT by 2.636x and total latency by 1.177x, but matched native 32B on 0/8 prompts. It is an approximate model variant, not accelerated native 32B.
4. **Static learned maps are insufficient.** Cross-scale held-out value-cache cosine topped out near 0.70, and even 0.998 cosine for same-architecture FP8 to BF16 transfer did not preserve autoregressive behavior (`OUTPUTS.md`).
5. **Stock DFlash plus LMCache is currently unsafe.** LMCache 0.5.4 mixed DFlash draft layers into the target cache and changed cache-hit output. This must be corrected before production.
6. **The present live servers are demos, not production.** They serialize requests behind a Python lock and use custom Transformers loops. The product needs an optimized async engine, continuous batching, admission control, and production observability.

Therefore:

- Use **same-model exact KV movement** and exact prefix reuse on the authoritative production path.
- Keep cross-model mapped KV behind an explicitly named experimental model ID and never describe it as native Qwen3.6.
- Treat target-native MTP/DFlash as the main decode lever.
- Reuse repository state-machine invariants and test methodology, not its current Python serving loop.

## 4. Target production architecture

```mermaid
graph LR
    C[OpenAI-compatible client] --> G[Global router and admission control]
    G --> R[Workload classifier]
    R -->|cache hit| K[Exact distributed prefix/KV index]
    R -->|prefill heavy| P[Prefill pool]
    R -->|decode heavy| D[Decode pool]
    R -->|short cold request| M[Monolithic fast path]
    K --> P
    K --> D
    P -->|same-model FP8 KV + recurrent state| D
    M --> S[MTP / target-native DFlash scheduler]
    D --> S
    S --> Q[Qwen3.6 authoritative verifier]
    Q --> O[Streaming response]
    O --> T[Metrics, traces, billing, quality sampling]
```

### Runtime choices

Maintain two benchmarkable engines until one wins:

1. **AMD lane:** ATOM on 8x MI355X, beginning from Wafer's published TP=4, DP=2, FP8 weights/KV, MTP=2 configuration.
2. **NVIDIA lane:** latest stable SGLang and vLLM on 8x B200/B300, with TensorRT-LLM only if its Qwen3.6 path is feature-complete. Start with official FP8, then evaluate NVIDIA's NVFP4 checkpoint as a separately named quality tier.

The production engine must provide:

- OpenAI-compatible chat/completions, streaming, usage, tool calls, reasoning content, and multimodal requests
- continuous batching and chunked prefill
- prefix/radix cache with tenant-safe cache keys
- prefill/decode disaggregation with same-model state transfer
- MTP and a pluggable target-native DFlash proposer
- request-level routing among cold, warm-cache, long-prefill, and long-decode paths
- metrics and distributed traces for every phase

### Exact cache-transfer payload

Qwen3.6 has ten full-attention layers with two KV heads of width 256. At FP8, attention KV alone is approximately:

`10 layers x 2 (K,V) x 2 heads x 256 elements/head x 1 byte/element = 10,240 bytes/token`

A 10K-token prompt is therefore roughly 102 MB of attention KV before metadata and Gated DeltaNet recurrent state. At 400 Gbit/s, the wire floor is about 2 ms. This makes high-bandwidth fabric transfer plausible, but it must be measured, not inferred. The implementation must serialize all authoritative attention KV, recurrent state, positions, and multimodal state required for bitwise-equivalent continuation.

## 5. Optimization ladder

Change one lever at a time. Every arm is compared with the immediately preceding promoted arm and the frozen native baseline.

### L0: reproducible baselines

- Pin model revision, tokenizer, engine commit, container digest, driver/ROCm/CUDA version, firmware, clocks, power mode, and topology.
- Reproduce native FP8 without MTP.
- Reproduce official MTP=2.
- Reproduce Wafer's TP=4, DP=2 topology on MI355X if that hardware is supplied.
- Run each condition after warmup with at least 30 paired single-stream trials and a 10-minute steady-state saturation window.

**Gate:** numbers are stable within 3% coefficient of variation and token accounting matches client, server, and tokenizer counts.

### L1: engine and topology search

Sweep:

- engine: ATOM, SGLang, vLLM
- TP/DP: 1x8, 2x4, 4x2, 8x1 where supported
- context caps: 16K, 32K, 128K, 262K
- chunked-prefill sizes
- continuous-batch token budget and scheduler quantum
- FP8 KV block size, page size, graph-capture sizes, and memory utilization
- expert parallelism versus replicated experts where supported

Select a Pareto frontier for single stream, saturated goodput, and TTFT. Do not optimize only average tokens/s.

**Gate:** at least 5% end-to-end improvement with no SLO or quality regression.

### L2: target-native speculative decoding

First exhaust the built-in MTP head:

- speculative tokens 1, 2, 3, and 4
- fixed versus acceptance- and cost-aware adaptive width
- stratify acceptance by prompt length, reasoning mode, task type, and decode position
- optimize for `verified tokens / (draft + verify + rollback time)`, not acceptance alone
- preserve exact target sampling distribution, including temperature/top-p paths, rather than only greedy equality

Then build **Qwen3.6-native DFlash** only if profiling shows a likely gain beyond MTP:

- port the proposer to `qwen3_5_moe` Gated DeltaNet/MoE state
- train it against the exact official Qwen3.6 FP8 target features and tokenizer
- candidate widths 4, 8, and 16
- distill on real coding, tool-use, long-context, and reasoning traces, not only generic text
- run DFlash and MTP as competing routes, not a forced cascade
- train a calibrated route predictor using prompt features, recent accepted length, target margin, and measured cycle costs

The public Qwen3-8B DFlash checkpoint is not architecture-compatible and must not be represented as reusable for Qwen3.6.

**Gate:** >= 10% single-stream improvement over the strongest MTP baseline, exact target distribution, and wins in at least 80% of prompt strata.

### L3: exact prefix caching and state transfer

Implement in this order:

1. in-process radix/prefix cache
2. same-GPU persisted cache
3. same-node cross-GPU transfer over NVLink/Infinity Fabric
4. cross-node transfer over RDMA using NIXL/UCX or the best supported connector
5. disaggregated prefill/decode pools

Correctness comes before timing:

- cold and hit requests must emit identical greedy token IDs for 1,000 randomized cases
- sampled decoding must use identical target logits and random seeds after reconstruction
- validate positions, Gated DeltaNet recurrent state, attention KV, vision state, MTP/DFlash draft state, and cache eviction/reload
- bypass speculation after a cache hit until proposer state is reconstructed safely

**Gate:** at 10K input, exact 60%-hit workload improves p95 TTFT and GPU goodput by >= 20% over the best cold monolith. Cache overhead on a miss must stay below 3%.

### L4: prefill/decode disaggregation

- Route long prefills to throughput-optimized prefill replicas and decodes to MTP/DFlash-optimized replicas.
- Batch selected-layer/state transfers and overlap transfer with boundary verification.
- Use workload-aware replica ratios and autoscale from queued prefill tokens, queued decode tokens, and cache locality.
- Compare monolithic, disaggregated, and hybrid routing on identical traces.

**Gate:** wins total goodput under the production mix without regressing p95 TTFT or wasting more GPU-seconds per successful request.

### L5: kernel and communication work

Profile first, then target the top three costs:

- Gated DeltaNet recurrent scan/update
- routed MoE grouped GEMMs, routing, permute/unpermute
- MTP/DFlash verify and rollback path
- FP8 quant/dequant and KV reads
- TP/EP collectives and host launch gaps

Candidate work includes operator fusion, persistent kernels, grouped GEMM tuning, topology-aware collectives, CUDA/HIP graphs, asynchronous weight/KV movement, and reducing CPU scheduler bubbles. Each kernel needs numerical, determinism, bounds, and adversarial correctness tests. The repository's record of benchmark-timing and cache-shape bugs makes this non-negotiable.

**Gate:** >= 3% end-to-end improvement per merged kernel or a clear cross-workload simplification. Microbenchmark-only wins are not promoted.

### L6: optional lower-precision tier

On B200/B300, evaluate the official NVIDIA Qwen3.6 NVFP4 checkpoint. Report it as a distinct model ID unless it passes the frozen FP8 quality suite within the declared equivalence margins. Never compare NVFP4 speed against Wafer FP8 without labeling the precision difference.

## 6. Experiment matrix

| ID | Arm | Purpose | Required hardware | Promotion criterion |
|---|---|---|---|---|
| E00 | native FP8, no MTP | frozen correctness/quality baseline | first available node | stable and fully reproducible |
| E01 | official MTP=2 | reproduce current standard | same | exact/distribution-preserving and faster |
| E02 | MTP width sweep | best single-stream decode | same | Pareto improvement |
| E03 | TP/DP/layout sweep | maximize per-node goodput | 8-GPU node | goodput gain within TTFT SLO |
| E04 | engine sweep | select runtime | same node | end-to-end winner, not kernel proxy |
| E05 | radix/prefix cache | exploit repeated prefixes | same | exact, miss overhead <3% |
| E06 | P/D disaggregation | long-input throughput | >=8 GPUs, fast fabric | >=20% goodput/TTFT gain at 60% hits |
| E07 | Qwen3.6-native DFlash | exceed built-in MTP | training plus inference GPUs | >=10% over E02, exact distribution |
| E08 | adaptive route policy | avoid prompt-dependent regressions | same | wins >=80% strata on held-out data |
| E09 | top kernel 1–3 | remove measured bottlenecks | target platform | >=3% end-to-end each |
| E10 | 30-minute soak | reliability | production-shaped cluster | SLO and 0 crashes/corruptions |
| E11 | Wafer blind comparison | external claim | competitor endpoint + our endpoint | confidence interval clears targets |
| E12 | Artificial Analysis submission | independent validation | public endpoint | listed result beats incumbent |

Every artifact must include raw per-request records, exact commands, environment manifest, model hashes, prompt hashes, phase timings, token IDs for deterministic runs, server logs, GPU telemetry, and an analysis script.

## 7. Quality and correctness gates

### Target-authoritative acceleration

- Greedy: 100% token-ID equality to the same target engine on at least 1,000 diverse requests.
- Sampling: exact speculative acceptance math and no statistically detectable distribution shift on a preregistered test.
- Logits after cache restore: agreed absolute/relative tolerance with zero unexplained outliers.
- Long context: RULER/needle tests at 4K, 16K, 32K, 64K, 128K, and 262K.
- Multimodal: images and video state survive routing or are explicitly pinned to monolithic workers.

### Model quality

Freeze before optimization:

- coding/agent: SWE-bench subset, Terminal-Bench subset, HumanEval+/LiveCodeBench
- tool use and JSON-schema adherence
- reasoning: GSM8K/AIME subset and GPQA subset
- general: MMLU-Pro and IFEval
- long context: RULER plus repository-retrieval tasks
- multimodal: MMMU/DocVQA subset if the launch exposes vision
- safety/refusal and language-mixing regression set

Quantized or approximate variants need bootstrap confidence intervals and explicit non-inferiority margins. Cross-model KV output can ship only under a separate model name after task-quality validation. It cannot be the default Qwen3.6 endpoint.

## 8. Production workstream

The public endpoint is part of the benchmark. Build:

- stateless OpenAI-compatible gateway with streaming-aware load balancing
- API keys, tenant isolation, quotas, rate limits, idempotency, and request-size controls
- admission control based on prompt tokens, expected output, cache locality, and deadline
- per-tenant cache namespaces and content-addressed keys including model/tokenizer/template revisions
- encrypted transport, no cross-tenant cache disclosure, configurable zero retention
- structured logs with prompt content disabled by default
- Prometheus/OpenTelemetry metrics: queue, TTFT, inter-token latency, cache, proposal acceptance, GPU utilization/power, errors, and cost
- health/readiness probes, canary releases, automatic rollback, load shedding, and chaos tests
- deterministic model/container manifests and one-command deployment
- billing counters reconciled with authoritative server token counts

Do not expose the repository's current `ThreadingHTTPServer` demos or Python-locked generation loop to production traffic.

## 9. Schedule after GPU access

### Days 0–2: hardware and reproducibility

- Inventory topology, bandwidth, clocks, drivers, storage, and network.
- Download and hash official FP8/MTP weights.
- Build pinned ATOM/SGLang/vLLM containers.
- Freeze workloads and metric schema.
- Produce E00/E01 baselines.

**Deliverable:** signed baseline report and machine-readable artifact bundle.

### Days 3–7: fastest configuration without new training

- Run E02–E04 topology/engine/MTP sweeps.
- Add continuous batching, chunked prefill, graph capture, and scheduler tuning.
- Profile winning arms and select kernel targets.

**Decision:** if we are within 10% of 430 tok/s, prioritize kernels and DFlash. If more than 20% behind on equal MI355X, stop feature work and fix engine/config parity first.

### Week 2: cache-native production path

- Implement E05 exact radix cache and E06 same-model P/D state transfer.
- Validate all Qwen3.6 attention, DeltaNet, position, vision, and draft states.
- Replay synthetic and anonymized production-shaped traces.

**Deliverable:** exact cached agent endpoint with cold/warm benchmark report.

### Weeks 3–4: target-native parallel drafter

- Collect target traces and train Qwen3.6-native DFlash candidates.
- Integrate into the winning engine.
- Train the held-out route predictor.
- Run E07/E08 and distributional correctness gates.

**Deliverable:** decode frontier report. Abort DFlash if it does not beat MTP by 10% end to end.

### Week 4: kernels and serving hardening

- Implement only profile-selected kernels.
- Deploy async gateway, observability, autoscaling, and failure handling.
- Run concurrency, soak, cache-eviction, worker-loss, and malformed-input tests.

### Week 5: independent benchmark and launch

- Freeze a release candidate before looking at confirmation prompts.
- Run 30+ paired trials and steady-state load tests.
- Blind-test public Wafer and our endpoint from the same regions and clients.
- Publish exact claim boundaries, costs, hardware, artifacts, and negative results.
- Submit the endpoint to Artificial Analysis.

## 10. GPU request

For the definitive plan, request in this order:

1. **One dedicated 8x MI355X node for 7–10 days.** This is the only clean direct comparison with Wafer's published result.
2. **One dedicated 8x B200 or B300 node for 7–10 days.** This tests the NVIDIA/NVFP4 and production-economics lane.
3. **Training capacity:** at least 8x H100/H200 or equivalent for several days for a target-native DFlash head and route model.
4. **Fast fabric:** NVLink/Infinity Fabric within node and at least 400 Gbit/s RDMA if cross-node P/D transfer is in scope.
5. **Local NVMe:** at least 4 TB and enough host RAM to stage weights and benchmark traces.

If only two H100s are initially available, use them to build the harness, exact state-transfer tests, production gateway, and Qwen3-8B canary. Do not infer that a two-H100 result can beat Wafer's eight-MI355X public endpoint.

## 11. Stop and pivot rules

- If official MTP already saturates the decode bottleneck and DFlash adds under 10%, stop training and invest in cache/P-D scheduling and kernels.
- If P/D state transfer does not beat monolithic service at 10K input after overlap, keep a monolithic short-request tier and restrict disaggregation to longer prefixes.
- If exact cache reconstruction for Gated DeltaNet is not achieved, do not time or market the path.
- If the MI355X baseline cannot come within 20% of Wafer after exact config parity, profile and close parity before inventing new techniques.
- If Qwen3.6 traffic/adoption falls materially after launch, port the proven stack to Qwen3.8-27B. Do not split initial optimization effort across both models.
- If an optimization wins only one hand-selected prompt or only a microbenchmark, reject it.

## 12. Immediate next actions, once GPUs are granted

1. Record GPU model, count, topology, access method, time budget, and whether the node is exclusive.
2. Select the matching lane and create immutable environment manifests.
3. Pin `Qwen/Qwen3.6-35B-A3B-FP8`, tokenizer, and vision processor revisions.
4. Materialize the Wafer-compatible 10K/1.5K workload and the production trace suite.
5. Run E00 and E01 before changing code.
6. Publish a baseline checkpoint, then execute the ladder without skipping correctness gates.

## 13. Sources

Accessed 2026-09-03:

1. Wafer, [Qwen3.6-35B-A3B on AMD MI355X: Being The Fastest With ATOM on AMD](https://www.wafer.ai/blog/qwen36-mi355x). Source of the 430 tok/s, 14,986 tok/s/node, TTFT, topology, MTP, and FP8 comparison targets.
2. Qwen, [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B). Source of architecture, Apache-2.0 license, framework support, context, MTP, quality, and adoption facts.
3. Qwen, [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B). Source of the freshness-lane architecture, MTP, license, adoption, and quality facts.
4. Artificial Analysis, [performance benchmarking methodology](https://artificialanalysis.ai/methodology/performance-benchmarking). External benchmark contract referenced by Wafer.
5. Repository evidence: `DFLASH_KV_CAMPAIGN.md`, `LARGE_MODEL_LATENCY_CAMPAIGN.md`, `OUTPUTS.md`, and `results/kv-transfer-speculative-20260830/high-tps-b2/final-report/RESULTS.md`.

## 14. Requirement traceability and present evidence state

| User requirement | Concrete plan evidence | Validation state |
|---|---|---|
| Work in the KB Cache repository | This file is stored and committed at the root of `kv_cache`; Section 0 records the repository-name interpretation. | satisfied for planning |
| Recommend one model | Section 1 selects `Qwen3.6-35B-A3B-FP8` and explains why Qwen3-8B and Qwen3.8-27B are not the first launch. | satisfied |
| Keep the model relevant | Section 1 cites 4.56M monthly downloads, Apache-2.0, ecosystem support, multimodality, 262K context, and coding/tool quality. | source-validated |
| Use DF, speculative decoding, KV transfer, and related technology | Sections 4–6 specify MTP, target-native DFlash, exact prefix caching, same-model state transfer, P/D disaggregation, topology search, and kernels with promotion gates. | implementation planned, not yet executed |
| Make it production-ready | Section 8 specifies gateway, streaming, tenancy, security, admission control, observability, autoscaling, rollback, billing, and reliability tests. | implementation planned, not yet executed |
| Beat Wafer | Section 2 separates a same-node reproduction from independent Artificial Analysis and freezes 452 tok/s and 15,735 tok/s/node promotion targets. | target is concrete; victory is GPU-blocked and unproven |
| Be very specific | Sections 5–12 provide an ordered optimization ladder, twelve experiment arms, quality gates, stop rules, deliverables, a five-week schedule, and an exact GPU request. | satisfied for planning |
| Plan only for now | The status says planning only; no GPU workload or deployment was started. | satisfied |

`research/kv-transfer/validate_production_fastest_model_plan.py` performs the executable requirement check and writes a machine-readable result. Passing that validator proves the planning artifact covers the request. It does **not** prove that the future system beats Wafer. Only E11 plus E12 on supplied GPUs and the ordinary public endpoint can close that performance outcome.

`research/kv-transfer/validate_production_fastest_model_integrations.py` exercises the complete planning workflow through its public boundaries: repository tracking, the validator CLI from outside the repository, accepted and rejected plan inputs, output-file serialization, Hugging Face model APIs, Wafer's official benchmark page, and Artificial Analysis methodology. Its retained result is `results/production-fastest-model-integration-validation.json`.
