# DeepSeek V4 Flash Latency Campaign

**Started:** 2026-09-04  
**Experiment host:** `209.20.157.40`, 8 × NVIDIA H100 80 GB HBM3 with full NVLink  
**Selected target:** `deepseek-ai/DeepSeek-V4-Flash-0731`  
**Goal:** reduce real end-to-end latency for a widely used large model while preserving target-authoritative output and production API behavior.

## Why this model

The existing [`PRODUCTION_FASTEST_MODEL_PLAN.md`](PRODUCTION_FASTEST_MODEL_PLAN.md) was re-audited before GPU work. It recorded the following live signals on 2026-09-03:

- number 3 on OpenRouter by weekly use, with 11.4 trillion weekly tokens;
- 4.43 million monthly downloads for the official Hugging Face checkpoint;
- 29 public providers;
- 284B main-model parameters, 13B active per token, and about 304B including attached modules;
- MIT-licensed official weights and a native DSpark speculative module.

This is a better cost/complexity balance than Kimi K2-class models for the supplied node. Kimi is compelling but its roughly trillion-parameter resident footprint makes a clean 8 × 80 GB experiment materially harder and more expensive. DeepSeek V4 Flash is already large, highly used, and resident on the provided node, so iterations can focus on latency rather than model staging.

Fresh public-interface validation on 2026-09-04 strengthened the choice:

- OpenRouter's trailing-month standard-model data placed DeepSeek V4 Flash 0731 first at 48.62T tokens. Its weekly page placed it third at 11.3T tokens through September 3.
- The official Hugging Face API reported 4,425,868 rolling downloads and 304,180,418,494 total parameters across its files.
- A separate candidate audit found GLM-5.3-Flash to be the strongest near-term challenger, but with much lower Hugging Face adoption and launch-spiked traffic.
- Current Kimi K3-class weights are about 1.56 TB, while Kimi K2.6 is about 595 GB with little H100 runtime headroom. Neither has DeepSeek's attached, production-integrated draft layer.

Popularity is not treated as quality. It is used only to establish that optimizing this target has real deployment relevance.

## Correctness policy

- DeepSeek V4 remains authoritative for every promoted exact arm.
- Greedy comparisons must preserve emitted token IDs for matched requests.
- Cross-model KV regression remains experimental and cannot be presented as exact.
- Existing Qwen DFlash checkpoints are architecture-incompatible.
- Native DSpark is exhausted before considering a DeepSeek-specific parallel drafter.
- Every promoted arm must beat both the frozen no-speculation baseline and the preceding promoted arm on representative end-to-end measurements.

## Measurement contract

For every arm record:

- exact model/runtime/service configuration;
- prompt and output profile;
- TTFT, first visible answer, wall time, output tokens per second, aggregate goodput, and failures;
- GPU topology, memory, and contention state;
- raw per-request records and a summary;
- correctness or quality comparison against the frozen target baseline;
- interpretation and the next experiment.

Primary profiles:

1. short interactive, 128 output-token cap;
2. decode-heavy, 512 output-token cap;
3. long-prefill, approximately 10K repeated input tokens and a 64 output-token cap;
4. repeated-prefix cold versus warm;
5. concurrency 1, 8, and 16, plus a mixed long/short fairness arm.

## Host audit

Observed before the first new benchmark:

- all eight GPUs are H100 80 GB and connected by NV18 links;
- `DeepSeek-V4-Flash-0731` is resident with roughly 74–77 GiB used per GPU;
- the service is vLLM `v0.25.0`, model endpoint on loopback port 8000;
- layout is DP4 × TP2 with expert parallelism;
- FP8 KV cache and block size 256 are enabled;
- current speculation is native DSpark, fixed width 7, greedy proposals;
- maximum model length is 131,072 and maximum batched tokens is 16,384;
- gateway and Cloudflare tunnel are active;
- the node was idle at the audit point, with 0% reported GPU utilization.

## Experiment log

### E00-current: existing DSpark width 7 service

**Status:** completed on the live loopback OpenAI-compatible endpoint, with no request failures.

Purpose: freeze the performance of the already hosted configuration before any restart or tuning. This is not the no-speculation control. It is the current production-shaped accelerated baseline.

The availability watcher observed four consecutive idle samples before launch. The run used cache-busting requests and the service's existing greedy DSpark width-7 configuration.

| Profile | Concurrency | TTFT P50 / P95 | Aggregate rate | Wall P50 |
|---|---:|---:|---:|---:|
| short, 128 output cap | 1 | 0.104 / 0.160 s | 152.8 output tok/s | 0.811 s |
| 10K prefill, 64 output cap | 1 | 0.567 / 0.597 s | 12,462.8 prompt tok/s | 0.784 s |
| 10K prefill, 64 output cap | 8 | 1.950 / 2.478 s | 28,583.2 prompt tok/s | 2.733 s |
| 10K prefill, 64 output cap | 16 | 2.892 / 4.754 s | 29,018.2 prompt tok/s | 5.408 s |
| decode, 512 output cap | 8 | 0.083 / 0.214 s | 1,576.3 output tok/s | 2.246 s |
| decode, 512 output cap | 16 | 0.142 / 0.221 s | 3,138.3 output tok/s | 2.296 s |
| mixed 10K-prefill half, 64 output cap | 16 total | 2.132 / 2.919 s | 133.0 output tok/s | 3.398 s |
| mixed short half, 128 output cap | 16 total | 1.680 / 2.728 s | 266.0 output tok/s | 3.763 s |

The lifetime DSpark counters expose a useful tuning signal: 3,859,030 accepted tokens from 12,253,031 drafted tokens, or 31.49% token acceptance. That is 2.205 accepted tokens per proposal cycle at configured width 7. These are lifetime rather than run-isolated counters, so they are not used as a causal result. They do show that narrower widths deserve a matched test.

Raw artifact: [`results/deepseek-v4-latency-20260904/e00-current-dspark-w7/e00-current-dspark-w7.json`](results/deepseek-v4-latency-20260904/e00-current-dspark-w7/e00-current-dspark-w7.json).

**Interpretation:** the current service is already strong. It exceeds the roughly 151 output tok/s direct-provider comparison noted in the plan on the serial short aggregate rate, although network, request shape, and hardware are not matched. The clean promotion target is therefore not a marketing throughput number. It is a lower paired client-boundary TTFT and wall time at identical outputs.

**Next:** use the new production-shaped SSE harness to establish exact output hashes and post-first-token rate. Then measure an otherwise identical no-speculation control and greedy DSpark widths 3 and 5. Width 9 is attempted only if width 7 is not already over-wide.

### Re-audit of earlier sweeps

The repository contains a prior live campaign from 2026-08-21 through 2026-08-23. It already rejected TP4/DP2, probabilistic DSpark widths 5 and 7, unsupported DeepGEMM MegaMoE on H100, broken EPLB, and batched-token budgets 24,576 and 32,768. It retained TP2/DP4, greedy DSpark width 7, automatic MoE backend selection, memory utilization 0.81, and 16,384 batched tokens after 591/591 requests per scheduler setting plus final public-interface health checks.

Those results reduce the new search space. The campaign will not blindly rerun known failures. The fresh work focuses on greedy width efficiency, client-visible streaming latency, prefix reuse, and any newly available runtime features in the pinned v0.25.0 image.

### E01: production-shaped SSE instrumentation on width 7

**Status:** completed, 32/32 requests successful.

A new dependency-free client measures the actual streaming boundary: time to first streamed token, first visible answer, wall time, post-first-token rate, usage, errors, and response/reasoning hashes. Focused mock-server validation passed 4/4 tests. This closes a gap in E00, whose aggregate throughput did not retain exact response identity.

| Profile | Requests | TTFT P50 | Wall P50 | Post-first-token P50 |
|---|---:|---:|---:|---:|
| chat, serial | 8 | 103.2 ms | 219.0 ms | 185.7 tok/s |
| simple reasoning, serial | 8 | 102.2 ms | 157.9 ms | 359.5 tok/s |
| classification, concurrency 8 | 16 | 269.7 ms | 338.0 ms | 14.1 tok/s |

The classification output was identical across 16 concurrent requests. Chat and reasoning intentionally used unique cache-busting suffixes, so their multiple hash groups are expected and are not an exactness failure. The width sweep switches to identical matched prompts for cross-configuration hash comparison.

Raw artifacts: [`results/deepseek-v4-latency-20260904/e01-sse-dspark-w7/`](results/deepseek-v4-latency-20260904/e01-sse-dspark-w7/).

### E02: no-speculation versus greedy DSpark widths 3, 5, and 7

**Status:** completed with automatic rollback. The original width-7 unit was restored byte-for-byte and both engine and gateway health checks passed.

Each candidate restarted the same model/runtime/topology and changed only the speculative configuration. The SSE suite used identical prompts, seed 20260904, temperature zero, and the same client. All 248 measured SSE requests succeeded.

| Candidate | Chat C1 TTFT / wall | Chat C1 decode | Chat C16 TTFT / wall | Classification C1 wall | Reasoning C1 wall |
|---|---:|---:|---:|---:|---:|
| no speculation | 67.5 / 360.0 ms | 98.2 tok/s | 166.1 / 579.3 ms | 87.6 ms | 107.5 ms |
| **DSpark width 3** | **86.1 / 232.7 ms** | **200.5 tok/s** | **230.0 / 557.4 ms** | **103.9 ms** | **116.0 ms** |
| DSpark width 5 | 87.6 / 241.6 ms | 187.2 tok/s | 326.5 / 1,021.0 ms | 109.1 ms | 205.2 ms |
| restored width 7 | 83.3 / 414.4 ms | 87.3 tok/s | 283.1 / 707.3 ms | 112.8 ms | 124.8 ms |

Width 3 cut serial chat wall time by 35.4% versus no speculation and 43.8% versus the freshly restored width-7 run. Its post-first-token rate was 2.04× no speculation and 2.30× width 7. At concurrency 16 it reduced wall time by 3.8% versus no speculation and 21.2% versus width 7. Width 5 was rejected because its concurrent chat wall time was 83.2% worse than width 3.

The isolated width-3 counters accepted 724 of 1,707 drafted tokens, or 42.4%, with 1.27 accepted tokens per proposal cycle. Width 5 accepted 790 of 2,715, or 29.1%, with 1.45 accepted per cycle. The wider candidate gained few committed tokens while paying substantially more verification cost.

**Correctness observation:** all 40 classification responses were exactly `READ` under every candidate. Chat and reasoning exhibited a small set of output hashes even within one unchanged candidate, consistent with DP/MoE numerical nondeterminism rather than a width-specific semantic branch. At least one chat hash and two reasoning hashes were shared by all four candidates. The next confirmation therefore uses repeated rounds and fixed-length output accounting rather than claiming bitwise determinism the runtime does not provide.

**Harness failure caught:** the legacy aggregate suite was accidentally given a base URL already ending in `/v1`, causing requests to `/v1/v1/chat/completions` and HTTP 404. Those zero-throughput records are retained as failed evidence but excluded from all performance comparisons above. The SSE records are valid and successful.

Raw artifacts: [`results/deepseek-v4-latency-20260904/e02-width-sweep/`](results/deepseek-v4-latency-20260904/e02-width-sweep/).

**Next:** screen widths 2 and 4 around the width-3 optimum, then run repeated held-out width-3 versus width-7 rounds after warmup. Promote width 3 only if it retains the client-boundary win without regressing the long-prefill or high-concurrency workloads that motivated the prior width-7 setting.

### E03: fine screen of greedy DSpark widths 2 and 4

**Status:** completed, with the original width-7 unit restored and healthy.

Width 2 and width 4 were screened with the same SSE workload plus the corrected aggregate suite. All requests succeeded. Neither displaced width 3 on the client-boundary screen:

| Candidate | Chat C1 TTFT / wall | Chat C1 decode | Chat C16 TTFT / wall | Classification C1 wall | Reasoning C1 wall |
|---|---:|---:|---:|---:|---:|
| width 2 | 78.4 / 246.0 ms | 174.8 tok/s | 487.8 / 943.0 ms | 106.9 ms | 114.6 ms |
| **width 3 from E02** | 86.1 / **232.7 ms** | **200.5 tok/s** | 230.0 / **557.4 ms** | **103.9 ms** | 116.0 ms |
| width 4 | **80.3** / 240.0 ms | 185.5 tok/s | 325.1 / 666.9 ms | 242.5 ms | 284.0 ms |

The corrected aggregate suite showed an important tradeoff. Width 4 reached 185.6 output tok/s on serial short requests and 199.8 output tok/s on concurrency-16 long-prefill requests. Against the long-running E00 width-7 control, however, it lost 54.1% of concurrency-8 decode throughput and 65.6% of concurrency-16 decode throughput. Width 2 was slower still on decode-heavy load. The isolated proposal counters were 82.0% acceptance and 1.64 accepted tokens/cycle for width 2, versus 68.4% and 2.74 for width 4.

**Decision:** reject widths 2 and 4. Width 3 remains the low-latency candidate, while width 7 remains the high-throughput control. The next run measures both after equal warmup with the corrected aggregate suite and repeated disjoint client-boundary rounds.

Raw artifacts: [`results/deepseek-v4-latency-20260904/e03-fine-width-sweep/`](results/deepseek-v4-latency-20260904/e03-fine-width-sweep/).

## Planned iteration order

1. Benchmark the current DSpark width-7 configuration without restarting it.
2. Freeze an identical no-speculation baseline.
3. Sweep DSpark widths 1, 3, 5, 7, and 9 with matched prompts.
4. Sweep block size, batched-token budget, chunked prefill, scheduler/graph settings, and DP/TP/EP layouts one lever at a time.
5. Measure exact prefix caching with cold/warm paired requests and cache-miss overhead.
6. Compare vLLM and SGLang only if a compatible pinned image can load the same checkpoint and parser contract.
7. Profile proposal, verification, MoE, attention, and collective costs. Consider DeepSeek-native DFlash only if the measured profile leaves at least 10% end-to-end headroom beyond DSpark.
8. Run held-out confirmation and compare against current public providers with explicit hardware and network boundaries.

## Open risks

- The host appears to back a public preview endpoint. Restarts will be brief and only occur after saving the exact service definition and installing a tested rollback path.
- A width change may alter sampled distributions even when target-authoritative acceptance is mathematically valid. Greedy exactness is checked first.
- Cross-model KV transfer is not expected to preserve target behavior and is not on the exact promotion path.
- Eight H100s are enough for this resident model, but leave little memory headroom per GPU. Co-resident draft models are unlikely to fit without changing precision or layout.
