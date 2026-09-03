# Fastest Relevant Production Model Plan

**Status:** planning only, no GPU work authorized yet
**Prepared:** 2026-09-03
**Revised flagship:** `deepseek-ai/DeepSeek-V4-Flash-0731`
**Fast systems canary:** `Qwen/Qwen3.6-35B-A3B-FP8`
**Primary competitor:** Wafer's public DeepSeek V4 Flash 0731 endpoint, measured through OpenRouter

## 0. Interpretation and assumptions

The request is to productionize the fastest endpoint for a widely used, consequential open-weight model. It does not mean pretrain a new foundation model. The technologies named in the request, including DFlash, speculative decoding, exact KV/prefix-cache transfer, and prefill/decode disaggregation, are inference techniques.

The plan uses these explicit interpretations:

1. **“KB Cache repository” means this `kv_cache` repository.** It contains the relevant DFlash, speculative-decoding, KV-transfer, LMCache, and production-comparison work.
2. **“Wafer” means Wafer AI.** Wafer is a live provider of this exact model through OpenRouter, so the comparison can use the same public client path and model rather than unrelated internal microbenchmarks.
3. **“Fastest” means end-to-end production performance.** We will separately report single-stream output speed, TTFT, saturated goodput, cached-prefix TTFT, reliability, and cost. No single cherry-picked number is sufficient.
4. **“Beat Wafer” means blind, paired, same-model requests against Wafer's ordinary public endpoint and our ordinary public endpoint.** Hardware efficiency is a separate claim because Wafer's current provider page does not disclose hardware.
5. **“Commonly used and impactful” means demonstrated production traffic, broad provider support, a commercially usable license, current agent/coding quality, and a model large enough that meaningful acceleration matters.** OpenRouter traffic is the main usage signal and Hugging Face activity is the secondary ecosystem signal.
6. **GPU type and quantity are unresolved inputs.** The plan requests the configurations needed to serve a roughly 304B-parameter checkpoint. No hardware-dependent result is claimed before access is provided.

If “Wafer” refers to a different company, or if the intended goal changes to training a base model, reopen the model and benchmark decision before GPU execution.

## 1. Revised decision

Build the flagship endpoint around **DeepSeek-V4-Flash-0731**.

This replaces Qwen3.6-35B-A3B as the flagship because it better satisfies the revised requirement for a bigger, more commonly used, more impactful model while retaining a realistic speed path.

### Why this model

- **Real production adoption:** OpenRouter ranked it number 3 by weekly usage with **11.4 trillion tokens processed** through 2026-09-02. Its largest visible applications included Hermes Agent, Cline, and pi.
- **Broad market support:** OpenRouter listed **29 providers**, including Wafer, and 99.76% routed availability over the preceding three days.
- **Strong open ecosystem:** the official Hugging Face checkpoint had **4.43 million monthly downloads**, 3,875 likes, 193 quantizations, and 50 Spaces on 2026-09-03.
- **Substantially bigger impact surface:** OpenRouter reports 284B main-model parameters with 13B active per token. The complete Hugging Face checkpoint contains about 304B parameters including attached modules. This is much larger and more consequential than the previous 35B/3B-active choice, without activating hundreds of billions of parameters on each token.
- **Production-friendly legal and API boundary:** official MIT-licensed, ungated weights, an OpenAI-compatible serving path, tool calling, structured output, and approximately 1M context through providers.
- **Excellent systems fit:** sparse MoE, DeepSeek Sparse Attention, FP8 weights, FP4 indexer-cache support, and an attached **DSpark speculative-decoding module**. Official vLLM and SGLang recipes already expose the native speculation path.
- **Strong current utility:** the official card reports 82.7 on Terminal Bench 2.1 and strong coding, reasoning, and agent results. This is not an obscure speed-demo model.
- **A direct incumbent:** Wafer publicly serves this exact model. Two live OpenRouter snapshots minutes apart showed Wafer moving from 133 to 151 output tok/s and from 1.58 to 0.89 seconds latency on 2026-09-03. This volatility is why E12 refreshes the incumbent immediately before confirmation.

### Why not the alternatives

| Candidate | Why it is not the first flagship |
|---|---|
| Qwen3.6-35B-A3B | Extremely fast and popular, but only 35B total and 3B active. Keep it as the systems canary and fallback launch, not the impact flagship. |
| Qwen3.8-27B | Popular and capable, but dense 27B decode is less speed-friendly while still not materially bigger in total parameters. |
| Qwen3.5-397B-A17B | Large, Apache-2.0, multimodal, and technically attractive, but current observable traffic is much weaker than DeepSeek V4 Flash. |
| Qwen3.8-2.4T-A95B | Frontier-impactful but only about 43K monthly official-checkpoint downloads, 95B active parameters, a custom license, and a much larger serving bill. It is a later frontier lane, not the fastest first product. |
| Llama 3.3 70B | Famous but older, manually gated, dense, and lacks a target-native speculative module comparable to DSpark. |
| GLM-5.3-Flash | Number 2 on OpenRouter and technically strong, but it launched only days ago. Its usage signal may include a launch spike and discounted/free traffic, so it needs a stability window before replacing the flagship. |

The model decision is frozen until the first baseline unless a seven-day OpenRouter window shows DeepSeek V4 Flash leaving the top ten or an incompatible license/runtime change occurs.

## 2. What “fastest” means

There is no honest single fastest number. Publish one scorecard with three contracts.

### Contract A: direct public Wafer challenge

Use paired requests through the same OpenRouter client and region, pinning Wafer for the competitor arm and pinning our endpoint for our arm. Also hit both providers directly when equivalent public credentials and request formats are available.

Freeze before testing:

- exact model ID: `deepseek/deepseek-v4-flash-0731`
- reasoning effort, sampling parameters, output cap, tools, response format, and stop conditions
- unique prompt set, request order randomization, region, network path, and client implementation
- streaming enabled, server-authoritative usage retained, and client-side `o200k_base` token counts reported separately
- cold and warm-prefix arms separated
- at least 100 paired requests per latency stratum and a 30-minute saturation run per concurrency level
- no benchmark detection, dedicated benchmark-only routing, or unpublished precision change

OpenRouter's provider table is a moving production measurement, not a permanent vendor specification. Snapshot it at E00 and refresh immediately before E12.

| Metric | Wafer public observation on 2026-09-03 | Our promotion gate |
|---|---:|---:|
| Single-stream output speed | 151 tok/s p50 in the latest snapshot | **>= max(159 tok/s, refreshed Wafer p50 x 1.05)** |
| Provider latency | 0.89 s p50 in the latest snapshot | **<= min(0.85 s, refreshed Wafer p50 x 0.95)** |
| Provider uptime | 95.61% in the latest displayed window | **>= 99.5%** over our 72-hour candidate window |
| Public list price | $0.10/M input, $0.25/M output | no higher at launch, absent a separately priced premium tier |
| Controlled success rate | establish with E00 paired probes | **>= 99.9%** excluding documented client faults |
| Quality and protocol | same named model | no statistically meaningful quality regression and no protocol incompatibility |

OpenRouter did not publish Wafer's node hardware or saturated per-node goodput. Therefore:

- a public endpoint win is a provider-performance claim, not a same-hardware claim;
- publish our GPU type, count, precision, cost, and power separately;
- do not invent a Wafer per-node throughput denominator;
- report p50, p95, confidence intervals, request failures, and raw paired records.

### Contract B: independent benchmark

Expose the ordinary public endpoint and comply with Artificial Analysis methodology version 2.2.0 or the current version at submission time:

- unique approximately 10K-input prompts with at least 1,500 answer tokens
- output speed measured after the first token using standardized `o200k_base` counts
- public-network TTFT included
- rolling p50 across repeated measurements over 72 hours
- the same publicly available configuration used for normal traffic
- no dedicated, reserved, or non-public benchmark resources

The launch is not called independently fastest until an external listing confirms it.

### Contract C: interactive and cached agent workloads

This is the product differentiation contract:

- prompt strata: 256, 2K, 10K, 32K, 128K, 256K, and 1M where the engine supports it
- output strata: 128, 512, 1,500, 8K, and long-reasoning outputs
- concurrency: 1, 4, 8, 16, 32, then saturation
- traffic mix: 60% coding/agent/tool use, 15% repository retrieval, 10% long document, 10% structured output, 5% general chat
- shared-prefix lengths: 8K, 32K, 128K, and 256K
- cache hit rates: 0%, 25%, 60%, and 90%
- report p50/p95/p99 TTFT, inter-token latency, total latency, goodput under SLO, exact cache hit rate, transfer bytes/time, DSpark acceptance, failures, GPU-seconds, and dollars per completed task

Initial SLOs:

- p95 TTFT below 750 ms at 10K input and moderate load
- p95 inter-token latency below 8 ms in the single-stream tier
- p99 server error rate below 0.1%
- no starvation for long-context or cache-miss requests
- cache miss overhead below 3%

The launch claim may be “fastest DeepSeek V4 Flash endpoint for cached coding-agent workloads” only if the cold public path is competitive and the exact cache-hit path wins end to end.

## 3. Honest interpretation of existing repository evidence

The repository proves useful components, not this DeepSeek product:

1. Qwen3-8B DFlash achieved 2.136x paired-median and 2.154x geometric-mean speedup with exact canonical outputs on 12/12 confirmation runs.
2. Exact conventional speculation achieved 1.251x paired-median on Qwen3 and an early 1.268x on a Llama 70B target.
3. Cross-model mapped KV improved TTFT but failed native-output equality. It is not an authoritative production path.
4. Static cache maps and even high cosine similarity did not preserve autoregressive behavior.
5. Stock DFlash plus LMCache mixed draft and target cache layers in prior testing and changed cache-hit output.
6. Current live repository servers serialize requests behind Python locks and are demos, not production runtimes.

Therefore:

- use same-model exact prefix/KV movement on the authoritative path;
- keep cross-model mapped KV behind a separately named experimental model ID;
- exhaust the checkpoint's native DSpark module before training another proposer;
- train DeepSeek-V4-native DFlash only if profiling predicts an end-to-end win over DSpark;
- reuse the repository's exactness invariants and paired benchmark methodology, not its current Python generation loop.

## 4. Target production architecture

```mermaid
graph LR
    C[OpenAI-compatible client] --> G[Global router and admission control]
    G --> R[Workload and cache-locality classifier]
    R -->|cache hit| K[Exact distributed prefix and state index]
    R -->|prefill heavy| P[Prefill pool]
    R -->|decode heavy| D[Decode pool]
    R -->|short cold request| M[Monolithic fast path]
    K --> P
    K --> D
    P -->|same-model exact state over RDMA| D
    M --> S[DSpark or target-native DFlash scheduler]
    D --> S
    S --> V[DeepSeek V4 authoritative verifier]
    V --> O[Streaming response]
    O --> T[Metrics, traces, billing, quality sampling]
```

### Runtime lanes

Maintain two NVIDIA engines until measurements select one:

1. **Official baseline lane:** latest pinned vLLM on one 4x GB300 node, following the official recipe with data parallel 4, expert parallelism, `deep_gemm_mega_moe`, FP8 KV, FP4 indexer cache, and DSpark.
2. **Independent engine lane:** latest pinned SGLang on equivalent hardware using its DeepSeek V4 cookbook, FlashInfer MXFP4 MoE backend, DSpark, chunked prefill, and the documented sparse-attention settings.
3. **Fallback hardware lane:** 8x B200/B300, then H200 only if memory and supported kernels permit a production-shaped baseline. AMD is evaluated only after a supported DeepSeek V4 engine and full feature parity are demonstrated.

The production engine must provide:

- OpenAI-compatible chat/completions, streaming, usage, reasoning content, tool calls, and structured output
- continuous batching, chunked prefill, admission control, and backpressure
- prefix/radix caching with tenant-safe content-addressed keys
- prefill/decode disaggregation with exact same-model state transfer
- DSpark plus a pluggable DeepSeek-V4-native DFlash proposer
- routing among cold, warm-cache, long-prefill, and long-decode paths
- Prometheus/OpenTelemetry metrics and distributed traces for every phase

### Exact transfer payload

Do not estimate transfer viability from a generic transformer KV formula. DeepSeek V4 includes sparse-attention indexer state, compressed attention state, positions, and attached speculation state whose engine representation matters.

For each supported engine:

1. enumerate every tensor and scalar required to resume bitwise-equivalent continuation;
2. record bytes per token and fixed per-sequence bytes from actual allocations;
3. serialize attention/cache state, sparse indexer cache, positions, RNG state, and DSpark state with versioned schemas;
4. measure packing, network, unpacking, and verification separately;
5. reject disaggregation unless total transfer is hidden or amortized on the relevant prompt stratum.

## 5. Optimization ladder

Change one lever at a time. Compare every arm with the immediately preceding promoted arm and the frozen native baseline.

### L0: reproducible native baselines

- Pin model revision, tokenizer/encoding code, engine commit, container digest, driver/CUDA, firmware, clocks, power, and topology.
- Reproduce official FP8 service with DSpark disabled.
- Reproduce the official DSpark setting at seven speculative tokens.
- Validate the OpenAI-compatible encoding/parser against the official test vectors.
- Run at least 30 paired single-stream trials and a 30-minute steady-state saturation window.

**Gate:** stable within 3% coefficient of variation, correct token accounting, protocol conformance, and reproducible outputs.

### L1: engine and topology search

Sweep:

- engine: vLLM and SGLang
- DP/TP/EP layouts supported on 4x and 8x nodes
- context caps: 32K, 128K, 256K, and 1M
- chunked-prefill size, batch token budget, scheduler quantum, and memory utilization
- FP8 KV block/page size and graph-capture sizes
- expert parallelism, expert placement, and load balancing
- FP4 indexer-cache setting and sparse-attention parameters

**Gate:** at least 5% end-to-end improvement with no SLO, protocol, or quality regression.

### L2: target-native speculative decoding

Exhaust **DSpark** first:

- speculative widths 1, 3, 5, 7, and 9
- greedy and supported sampled-decoding paths
- fixed width versus acceptance/cost-aware adaptive width
- acceptance stratified by prompt length, reasoning effort, task type, and decode position
- objective: verified tokens divided by draft, verify, rollback, and synchronization time

Build **DeepSeek-V4-native DFlash** only if profiling shows a likely gain beyond DSpark:

- target the exact `deepseek_v4` revision, tokenizer, FP8 features, and production trace distribution
- candidate parallel widths 4, 8, and 16
- distill on coding agents, tools, long context, structured output, and reasoning traces
- treat DSpark and DFlash as competing routes rather than forcing a cascade
- train a held-out route predictor from prompt features, recent acceptance, target margin, and measured cycle cost

Existing Qwen DFlash checkpoints are not architecture-compatible.

**Gate:** at least 10% single-stream gain over the strongest DSpark baseline, exact target distribution, and wins in at least 80% of held-out prompt strata.

### L3: exact prefix caching and state transfer

Implement in this order:

1. in-process radix/prefix cache
2. same-GPU persisted cache
3. same-node cross-GPU transfer over NVLink
4. cross-node transfer over RDMA with NIXL/UCX or the best engine connector
5. disaggregated prefill/decode pools

Correctness precedes timing:

- cold and hit requests emit identical greedy token IDs for at least 1,000 randomized cases
- sampled decoding preserves target logits, RNG state, and target distribution
- validate positions, attention state, sparse indexer cache, DSpark/DFlash state, eviction, reload, cancellation, and worker loss
- bypass speculation after a hit until proposer state is safely reconstructed
- tenant boundaries and model/template revisions are included in every cache key

**Gate:** the 10K-input, 60%-hit workload improves p95 TTFT and GPU goodput by at least 20%; miss overhead stays below 3%.

### L4: prefill/decode disaggregation

- Route long prefills to throughput-optimized replicas and decodes to speculation-optimized replicas.
- Overlap state packing and transfer with boundary verification.
- Autoscale from queued prefill tokens, queued decode tokens, cache locality, and observed transfer cost.
- Compare monolithic, disaggregated, and hybrid routing on identical traces.

**Gate:** higher goodput under the production mix without p95 TTFT regression or higher GPU-seconds per successful task.

### L5: kernel and communication work

Profile first, then address only dominant costs:

- sparse-attention indexer and cache reads
- routed MoE grouped GEMMs, routing, permute/unpermute, and expert imbalance
- DSpark/DFlash proposal, verification, and rollback
- FP8/FP4 quantization boundaries
- DP/EP/TP collectives, graph breaks, and host scheduler gaps

Candidates include persistent kernels, fused routing and grouped GEMMs, topology-aware collectives, CUDA graphs, asynchronous state movement, expert replication for hot experts, and scheduler-bubble removal.

**Gate:** at least 3% end-to-end improvement per merged kernel or a measurable cross-workload simplification. Microbenchmark-only wins do not ship.

### L6: lower-precision production tier

Evaluate FP4/MXFP4 only as a named tier. Compare against the frozen official FP8 quality baseline with predeclared non-inferiority margins. Never present a lower-precision result as an unlabeled same-model speed win.

## 6. Experiment matrix

| ID | Arm | Purpose | Required hardware | Promotion criterion |
|---|---|---|---|---|
| E00 | official FP8, no speculation | frozen quality and protocol baseline | 4x GB300 preferred | stable and reproducible |
| E01 | official DSpark width 7 | reproduce native acceleration | same | exact/distribution-preserving and faster |
| E02 | DSpark width and routing sweep | maximize single-stream decode | same | Pareto improvement |
| E03 | vLLM versus SGLang | select runtime | equivalent node | end-to-end winner |
| E04 | DP/TP/EP and scheduler sweep | maximize per-node goodput | 4x and 8x topology | goodput gain within SLO |
| E05 | exact radix/prefix cache | repeated-prefix acceleration | same | exact; miss overhead below 3% |
| E06 | P/D disaggregation | long-input throughput | at least two fast-fabric pools | at least 20% gain on gated workload |
| E07 | DeepSeek-V4-native DFlash | exceed DSpark | training plus inference GPUs | at least 10% over E02 |
| E08 | adaptive speculation router | remove prompt regressions | same | wins at least 80% held-out strata |
| E09 | profile-selected kernels | remove measured bottlenecks | target platform | at least 3% end-to-end each |
| E10 | named lower-precision tier | improve cost and speed | B300/B200 | quality gate plus Pareto gain |
| E11 | 72-hour soak and chaos | production reliability | production-shaped cluster | SLOs, no corruption, rollback proven |
| E12 | blind paired Wafer comparison | public incumbent claim | Wafer plus our endpoints | confidence interval clears public gates |
| E13 | Artificial Analysis submission | independent validation | ordinary public endpoint | externally listed result wins |

Every artifact includes raw request records, exact commands, manifests, model/container hashes, prompt hashes, phase timings, token IDs for deterministic cases, logs, GPU telemetry, power where available, and the analysis code.

## 7. Quality and correctness gates

### Target-authoritative acceleration

- Greedy: 100% token-ID equality with the same target engine on at least 1,000 diverse requests.
- Sampling: exact speculative acceptance math and no statistically detectable distribution shift on a preregistered test.
- Cache restore: target logits within declared tolerances with zero unexplained outliers.
- Long context: RULER/needle and repository-retrieval tests at 4K, 16K, 32K, 128K, 256K, and 1M when exposed.
- API: official encoding/parser vectors plus adversarial tool, reasoning, streaming, cancellation, and malformed-request tests.

### Model quality

Freeze before optimization:

- coding/agent: Terminal Bench subset, SWE-bench subset, DeepSWE, and repository tasks
- tools and structured output: Toolathlon subset and JSON-schema adherence
- reasoning: GPQA and AIME subsets
- general: MMLU-Pro and IFEval
- long context: RULER, needle, and repository retrieval
- safety, refusal, language mixing, and prompt injection regression sets

Quantized or approximate variants need bootstrap confidence intervals and explicit non-inferiority margins. Cross-model KV output can ship only under a different model name after task-quality validation.

## 8. Production workstream

Build the benchmarkable product path, not a demo:

- stateless OpenAI-compatible gateway with streaming-aware load balancing
- API keys, tenant isolation, quotas, rate limits, idempotency, and request-size controls
- prompt-token and deadline-aware admission control
- per-tenant cache namespaces and revision-complete cache keys
- encrypted transport, no cross-tenant cache disclosure, and configurable zero retention
- content-disabled structured logging by default
- Prometheus/OpenTelemetry for queueing, TTFT, inter-token latency, cache, transfer, speculation, GPU, power, errors, and cost
- health/readiness probes, canaries, automatic rollback, load shedding, and chaos tests
- deterministic manifests and one-command deployment
- billing counters reconciled with authoritative usage

Do not expose the repository's current `ThreadingHTTPServer` demos or Python-locked generation loop to production traffic.

## 9. Schedule after GPU access

### Days 0–2: reproducibility

- inventory hardware, topology, bandwidth, clocks, storage, and network;
- download and hash the exact official checkpoint and encoding code;
- build pinned vLLM and SGLang containers;
- freeze workloads, quality set, metric schema, and public comparison client;
- produce E00/E01.

**Deliverable:** signed baseline report and machine-readable artifact bundle.

### Days 3–7: fastest no-training configuration

- execute E02–E04;
- tune batching, chunked prefill, graphs, expert parallelism, sparse attention, and scheduling;
- profile winning arms and select kernel targets;
- compare current public Wafer probes without tuning on held-out confirmation prompts.

**Decision:** if we are within 10% of Wafer's refreshed output speed, prioritize kernels and routing. If more than 20% behind, stop new feature work and close engine/config parity first.

### Week 2: cache-native path

- execute E05/E06;
- enumerate and validate exact DeepSeek V4 and DSpark state;
- replay synthetic and anonymized production-shaped agent traces;
- prove tenant isolation, cancellation, eviction, reload, and worker-loss behavior.

**Deliverable:** exact cold/warm endpoint and state-transfer report.

### Weeks 3–4: DeepSeek-V4-native DFlash

- proceed only if the E02 profile predicts at least 10% headroom over DSpark;
- collect target traces and train DFlash candidates;
- integrate the proposer into the winning engine;
- train the held-out route policy and execute E07/E08.

**Deliverable:** decode-frontier report. Abort DFlash if it fails the end-to-end gate.

### Week 4: kernels and serving hardening

- execute E09/E10 only for measured bottlenecks;
- finish gateway, observability, autoscaling, and failure handling;
- run concurrency, cache-eviction, malformed-input, chaos, and E11 soak tests.

### Week 5: public confirmation and launch

- freeze the release candidate before confirmation;
- run blind E12 paired trials from identical regions and clients;
- publish claim boundaries, hardware, precision, cost, artifacts, confidence intervals, and negative results;
- submit the ordinary endpoint for E13 independent measurement.

## 10. GPU request

Request in this order:

1. **One dedicated 4x GB300 node for 7–10 days.** This matches the official vLLM deployment recipe and is the shortest path to a valid baseline.
2. **One additional equivalent node for 7–10 days.** Required for realistic prefill/decode disaggregation, failover, and saturation testing.
3. **One 8x B300 or B200 node for 7–10 days.** Required to evaluate topology, mature kernels, and per-node economics.
4. **Training capacity:** at least 8x H200/B200 or equivalent for several days if E02 justifies DeepSeek-V4-native DFlash.
5. **Fabric and storage:** NVLink within node, at least 400 Gbit/s RDMA across nodes, at least 8 TB local NVMe, and enough host RAM to stage the approximately 167 GB checkpoint plus caches and traces.
6. **Public benchmark capacity:** stable public IPs, ordinary production routing, and sufficient quota for a 72-hour external measurement window.

If only two H100s are initially available, use Qwen3.6 as the canary to build the gateway, benchmark client, cache protocol, and observability. Two H100s are not a credible DeepSeek V4 Flash performance platform and cannot close the Wafer comparison.

## 11. Stop and pivot rules

- If DSpark already saturates decode and DFlash adds less than 10%, stop training and invest in caching, scheduling, and kernels.
- If disaggregated state transfer loses at 10K input after overlap, retain a monolithic short-request tier and raise the routing threshold.
- If exact sparse-attention or speculation state reconstruction is not proven, do not time or market the cached/disaggregated path.
- If the baseline remains more than 20% behind Wafer after engine parity, close parity before adding novel techniques.
- If seven-day OpenRouter production use falls outside the top ten for two consecutive weeks, reopen the flagship selection.
- If GLM-5.3-Flash sustains top-three traffic after its launch period and offers a materially better speed frontier, run it as the next same-stack port.
- Reject any optimization that wins only a selected prompt, microbenchmark, or undisclosed lower-precision condition.

## 12. Immediate actions when GPUs are granted

1. Record GPU model, count, memory, topology, access method, exclusivity, and time budget.
2. Choose the matching official runtime recipe and create immutable manifests.
3. Pin `deepseek-ai/DeepSeek-V4-Flash-0731` revision `7872f01b1d1fe23eabc4c98b48bffcef5a386062` or revalidate a newer revision before use.
4. Materialize the paired Wafer client, interactive-agent suite, and repeated-prefix trace suite.
5. Execute E00 and E01 before changing code.
6. Publish the baseline checkpoint, then follow the ladder without skipping correctness gates.

## 13. Sources

Accessed 2026-09-03:

1. OpenRouter, [AI Model Rankings](https://openrouter.ai/rankings). Source for number 3 rank and 11.4T weekly tokens through 2026-09-02.
2. OpenRouter, [DeepSeek V4 Flash 0731](https://openrouter.ai/deepseek/deepseek-v4-flash-0731). Source for 284B/13B-active architecture summary, 1M context, 29 providers, dynamic provider speed/latency/uptime/pricing, and Wafer availability.
3. DeepSeek, [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731). Source for MIT license, adoption, official quality results, attached DSpark module, vLLM/SGLang commands, and revision.
4. Artificial Analysis, [performance benchmarking methodology](https://artificialanalysis.ai/methodology/performance-benchmarking). Independent endpoint benchmark contract.
5. Repository evidence: `DFLASH_KV_CAMPAIGN.md`, `LARGE_MODEL_LATENCY_CAMPAIGN.md`, `OUTPUTS.md`, and `results/kv-transfer-speculative-20260830/high-tps-b2/final-report/RESULTS.md`.

## 14. Requirement traceability and present evidence state

| User requirement | Concrete plan evidence | Validation state |
|---|---|---|
| Work in the KB Cache repository | This committed file is at the `kv_cache` root and Section 0 records the name interpretation. | satisfied for planning |
| Use a bigger, more common, impactful model | Section 1 selects DeepSeek V4 Flash using 11.4T weekly OpenRouter tokens, 4.43M monthly downloads, 29 providers, 284B/13B-active scale, MIT weights, and current agent quality. | live-source validated |
| Make the fastest endpoint | Section 2 defines public, interactive, cached, reliability, cost, and independent contracts. | targets concrete; execution GPU-blocked |
| Use DF, speculation, and KV transfer | Sections 4–6 specify DSpark, DeepSeek-V4-native DFlash, exact prefix/state transfer, P/D disaggregation, topology search, and kernels. | implementation planned |
| Make it production-ready | Section 8 covers gateway, streaming, tenancy, security, observability, rollback, billing, and chaos testing. | implementation planned |
| Beat Wafer | Contract A compares the same model through the ordinary public provider path and sets floors of 159 tok/s and 0.85 s plus a 5% contemporaneous margin against the refreshed Wafer observation. | victory is GPU-blocked and unproven |
| Be specific | Sections 5–12 provide ordered experiments, quantitative gates, stop rules, schedule, deliverables, and hardware requests. | satisfied for planning |
| Plan only for now | The status is planning only and no GPU workload or deployment was started. | satisfied |

`research/kv-transfer/validate_production_fastest_model_plan.py` checks requirement coverage and writes machine-readable results. Passing it proves that the plan covers the current request. It does not prove runtime superiority.

`research/kv-transfer/validate_production_fastest_model_integrations.py` exercises repository tracking, the public validator CLI, accepted and rejected inputs, output serialization, Hugging Face model metadata/card interfaces, OpenRouter rankings and provider interfaces, and Artificial Analysis methodology. Only E12 plus E13 on supplied GPUs and the ordinary public endpoint can close the performance outcome.
