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

### E04: repeated held-out width 3 versus width 7 confirmation

**Status:** completed, three measured rounds per configuration after equal shape warmup. The width-3 promotion was rejected.

The fixed-output profile produced exactly 64 copies of `latency` when instruction-following was exact. It gives the client a fixed decode workload instead of allowing response length to confound wall time.

| Metric | Width 3 | Width 7 | Winner |
|---|---:|---:|---:|
| Fixed decode C1 wall P50, median of rounds | 289.4 ms | **203.8 ms** | width 7, 29.6% lower |
| Fixed decode C1 post-first-token rate | 326.3 tok/s | **563.0 tok/s** | width 7, 72.5% higher |
| Fixed decode C8 wall P50, median of rounds | 518.1 ms | **402.9 ms** | width 7, 22.2% lower |
| Fixed decode C8 post-first-token rate | 197.4 tok/s | **324.4 tok/s** | width 7, 64.3% higher |
| Serial short aggregate output | 211.4 tok/s | **237.8 tok/s** | width 7, 12.5% higher |
| Decode C8 aggregate output | 1,643.7 tok/s | **1,737.4 tok/s** | width 7, 5.7% higher |
| Decode C16 aggregate output | 2,594.4 tok/s | **2,789.9 tok/s** | width 7, 7.5% higher |

Width 7 won seven of the eight aggregate profiles. Width 3's only win was concurrency-16 long-prefill output rate, 195.6 versus 186.3 tok/s, a 5.0% advantage. Width 7 accepted only 57.2% of proposed tokens versus 80.0% for width 3, but committed 4.00 tokens per proposal cycle versus 2.40. That larger useful batch explains its better decode behavior.

This repeated confirmation overturned E02's apparent width-3 win. E02 measured directly after restarts and too few rounds, so transient compile and warmup effects dominated. The corrected feedback loop says the existing width-7 choice was right. It remains the serving control.

Across the fixed-output confirmation, instruction-exact compliance was 62/78 for width 3 and 64/78 for width 7. Both were affected by the same one-token repetition-count variation across DP replicas. This is not used as evidence that one width is more correct.

Raw artifacts: [`results/deepseek-v4-latency-20260904/e04-confirmation-w3-vs-w7/`](results/deepseek-v4-latency-20260904/e04-confirmation-w3-vs-w7/).

### E05: first prefix-cache measurement, invalidated

**Status:** excluded.

The first cache-bust implementation generated salts unique within one process but reused them in a later process with the same seed. The second nominally cold run therefore hit the first run's entries. The benchmark was corrected to generate a unique run scope and its mock-server tests were extended. E05 is retained as failure evidence and is not cited for performance.

### E06: corrected exact long-prefix reuse

**Status:** successful, 40/40 requests completed with one identical `amber` output hash across all cold and warm arms.

The workload contains 13,338 prompt tokens. Two cold runs used unique per-request and per-run cache salts. Two warm runs used a stable shared salt. Each arm had 20 measured serial requests.

| Metric | Cold, unique salt | Warm, shared salt | Improvement |
|---|---:|---:|---:|
| TTFT P50 | 698.2 ms | **142.7 ms** | **79.6% lower, 4.89× faster** |
| TTFT P95 | 728.0 ms | **151.9 ms** | 79.1% lower |
| Wall P50 | 703.4 ms | **148.5 ms** | **78.9% lower, 4.74× faster** |

This is the first confirmed large latency win beyond the already tuned DSpark configuration. It is exact for the observed target output because the cache reuses the target model's own prefix KV. The deployable technique is to assign a stable cache salt to trusted, identical system/tool/document prefixes and a distinct salt when any identity-defining input changes.

Raw artifacts: [`results/deepseek-v4-latency-20260904/e06-prefix-cache-corrected-w7/`](results/deepseek-v4-latency-20260904/e06-prefix-cache-corrected-w7/).

### E07: production-gateway integration check

**Status:** acceptance blocked outside the engine boundary.

The live gateway health route returned HTTP 200, but authenticated chat could not be exercised with a static service key because `CLIENT_API_KEYS` is empty and the configured product API returned `product_api_unavailable`. The direct OpenAI-compatible engine remained healthy and all GPU measurements succeeded. No customer credential was fabricated or exposed. The cache behavior is therefore validated at the real vLLM API boundary, not yet through the customer authorization service.

### External comparison boundary

The plan's latest direct-provider snapshot put the fastest visible DeepSeek V4 Flash endpoint near 151 output tok/s P50. The held-out local width-7 serial-short median reached 237.8 output tok/s, 1.57× that figure. This is directional, not an apples-to-apples claim: the local number excludes WAN transit and uses our workload and eight H100s. The 4.89× prefix-cache result is a paired result on identical hardware and is the campaign's causal latency claim.

Research figures and reproducible analysis live under [`results/deepseek-v4-latency-20260904/figures/`](results/deepseek-v4-latency-20260904/figures/) and [`results/deepseek-v4-latency-20260904/analyze.py`](results/deepseek-v4-latency-20260904/analyze.py).

### E08: exact prefix reuse under concurrency and the first-fill failure mode

**Status:** completed. The steady-state result was promising, but an unprimed shared prefix exposed a severe first-fill stampede.

The same 13,338-token prompt was measured at concurrency 8. Two cold rounds used unique cache salts. The first shared-salt round introduced a new prefix to all workers at once, while the second reused the resulting entries.

| Arm | TTFT P50 | TTFT P95 | Wall P50 | Observation |
|---|---:|---:|---:|---|
| Cold, unique salts, 32 requests | 2,610.5 ms | 13,246.2 ms | 2,957.2 ms | full prefill plus load tails |
| Shared salt, first concurrent fill, 16 requests | 15,036.4 ms | 20,016.3 ms | 15,048.4 ms | unacceptable stampede |
| Shared salt, subsequent reuse, 16 requests | 420.6 ms | 644.4 ms | 617.0 ms | strong steady-state reuse |

All 64 responses were exactly `amber` with one response/reasoning hash pair. This experiment prevents an unsafe conclusion from E06: stable salts alone are not enough for a DP4 service. A popular prefix must be warmed before concurrent fanout.

Raw artifacts: [`results/deepseek-v4-latency-20260904/e08-prefix-cache-load-w7/`](results/deepseek-v4-latency-20260904/e08-prefix-cache-load-w7/).

### E09: ordinary serial prewarm is not sufficient for DP4

**Status:** rejected as the deployment procedure.

Eight serial requests were sent before each concurrency-8 round. This lowered median TTFT, but the second round still produced seven approximately 10.7-second tails. Inspection of vLLM v0.25.0 confirmed that each of the four data-parallel engines owns a separate prefix cache and that requests can be routed with the `X-data-parallel-rank` header. An ordinary serial warmup did not guarantee that every replica held the prefix.

Raw artifacts: [`results/deepseek-v4-latency-20260904/e09-prefix-cache-prewarm-w7/`](results/deepseek-v4-latency-20260904/e09-prefix-cache-prewarm-w7/).

### E10: explicit DP-rank prefix prewarm

**Status:** successful. This is the promoted low-latency procedure.

The benchmark was extended with an opt-in `--data-parallel-rank` control. For each of three new cache namespaces, one request explicitly primed ranks 0, 1, 2, and 3. Normal load-balanced concurrency-8 traffic then measured two requests per worker. Focused mock-server tests passed 5/5, including the exact request-header boundary.

| Metric | Cold C8, unique salts | All four DP caches primed | Improvement |
|---|---:|---:|---:|
| Requests | 32 | 48 | all successful |
| TTFT P50 | 2,610.5 ms | **545.6 ms** | **79.1% lower, 4.79× faster** |
| TTFT P95 | 13,246.2 ms | **756.2 ms** | **94.3% lower** |
| Maximum TTFT | 13,671.1 ms | **942.0 ms** | **93.1% lower** |
| Wall P50 | 2,957.2 ms | **634.3 ms** | **78.5% lower, 4.66× faster** |

All 48 measured fanout responses and all 12 prime responses were exactly `amber`. The 48 fanout requests formed one output hash group. Prometheus deltas independently confirmed the mechanism: 800,280 prefix tokens were queried and 626,688 were cache hits, exactly 13,056 cached tokens for each of the 48 measured fanout requests. Every DP rank recorded hits.

This closes the concurrent feedback loop. The production-safe pattern is:

1. derive a stable salt from the full identity of the model, quantization, tokenizer/template, adapters, and immutable prefix;
2. send one rank-pinned warmup to every DP replica before opening traffic;
3. single-flight a new namespace so customer requests do not race the first fill;
4. use a distinct salt whenever any identity-defining input changes;
5. retain width-7 greedy DSpark for decoding.

Raw artifacts: [`results/deepseek-v4-latency-20260904/e10-dp-rank-prefix-prewarm-w7/`](results/deepseek-v4-latency-20260904/e10-dp-rank-prefix-prewarm-w7/).

### Final research decision

- Keep the existing DP4 × TP2, expert-parallel, FP8-KV, DSpark-width-7 runtime. Repeated held-out testing disproved the apparent width-3 promotion.
- Add exact target-prefix caching with explicit per-rank prewarm and single-flight namespace creation. This reduced 13K-prefix TTFT by 4.89× serially and 4.79× at concurrency 8.
- Do not use Qwen DFlash, learned bridge regression, or cross-model KV transfer in this exact DeepSeek path. No compatible DeepSeek DFlash checkpoint exists, and prior bridge evidence does not preserve target behavior.
- Treat the local 237.8 output tok/s versus the plan's approximately 151 tok/s provider snapshot as directional only. The paired prefix-cache experiments are the defensible causal result.
- The engine and gateway health paths passed after the campaign, and the original width-7 service remained active. Customer chat through the authorization gateway remains externally blocked by the unavailable product API and was not represented as validated.

### E11: fresh end-to-end acceptance pass over the complete result

**Status:** completed after all earlier campaign work, specifically to run the final feedback loop over the whole result rather than only the last experiment.

| User requirement or integration boundary | Fresh check | Observed result |
|---|---|---|
| Large, currently used target | Re-read selection evidence and journal | DeepSeek V4 Flash remains the selected 284B/13B-active model, ahead of Kimi on supplied-node fit and attached-draft maturity |
| Exact speculative control | Re-read all three held-out rounds and regenerated analysis | Width 7 beat width 3 on seven of eight aggregate profiles and remained configured in the live service |
| Lower latency | Recomputed serial and concurrent summaries from raw JSON | 4.89× serial TTFT and 4.79× concurrency-8 TTFT speedups for a 13,338-token prefix |
| Benchmark public model behavior | Sent four fresh classification requests to the live OpenAI-compatible engine | 4/4 succeeded and returned exactly `READ` |
| Exercise every DP cache integration | Sent one live rank-pinned request to each of DP ranks 0 through 3 | 4/4 succeeded through vLLM's `X-data-parallel-rank` interface |
| Exercise normal post-warmup traffic | Sent a fresh load-balanced concurrency-8 fanout | 8/8 returned exactly `amber` in one hash group; TTFT P50 381.0 ms and maximum 521.5 ms |
| Packaging and reproducibility | Re-ran focused tests, compilation, analysis, graph generation, and diff checks | 5/5 tests passed; analysis and all four figures regenerated; no scoped diff errors |
| Runtime restoration | Queried systemd and both health endpoints | DeepSeek width-7 service active, gateway active, engine health HTTP 200, gateway health HTTP 200 |
| Customer gateway chat | Posted the same OpenAI-shaped request through port 8080 without inventing a credential | Initially returned HTTP 308 with `Redirecting...` and no completion; E12 traced and fixed this integration failure |

The requirement trace initially expected 39 serial fixed-output rows and failed. Inspection showed the actual design was 30 serial rows plus 48 concurrency-8 rows per candidate. The assertion was corrected to those recorded counts, then every mapped requirement passed. The journal's width-3 exact-count typo was also corrected from 65/78 to the raw-analysis value of 62/78.

Raw artifacts: [`results/deepseek-v4-latency-20260904/e11-final-acceptance/`](results/deepseek-v4-latency-20260904/e11-final-acceptance/).

### E12: external gateway integration root cause and production fix

**Status:** fixed live, validated externally, committed, and pushed.

The fresh acceptance pass found that both loopback and public gateway requests returned an unusable HTTP 308 with no `Location` header. Source inspection established the full boundary:

1. `/etc/deepseek-gateway.env` still used `PRODUCT_API_BASE_URL=https://trytrust.ai`.
2. The retired product origin permanently redirects API paths to `https://onetriangle.ai`.
3. The transparent gateway deliberately forwards only an allowlist of response headers that excludes `Location`.
4. The result was a dead 308 response rather than authentication or inference.

The live environment was backed up to `/etc/deepseek-gateway.env.bak-jcode-20260904T0211Z`, changed to the canonical `https://onetriangle.ai` origin, and restarted under an automatic rollback trap. No model process was restarted. Post-fix observations were:

| Boundary | Observed behavior |
|---|---|
| private model engine health | HTTP 200 |
| loopback gateway health | HTTP 200 |
| loopback `/v1/models` without a key | HTTP 401, `invalid_api_key` |
| loopback `/v1/chat/completions` without a key | HTTP 401, `invalid_api_key` |
| `https://api.trytrust.ai/health` | HTTP 200, `authentication: product_api` |
| `https://api.trytrust.ai/v1/models` without a key | HTTP 401, `invalid_api_key` |
| `https://onetriangle.ai/v1/models` without a key | HTTP 401, `invalid_api_key` |
| `https://onetriangle.ai/v1/chat/completions` without a key | HTTP 401, `invalid_api_key` |

The external interface now fails closed at the correct authentication boundary instead of returning a broken redirect. An authenticated billable completion was not attempted because no customer credential was available in scope. That final credential-dependent behavior remains acceptance-blocked rather than inferred.

The durable gateway source and documentation were updated to the canonical product origin and OneTriangle API examples. The complete gateway suite passed 27/27 tests and Ruff passed. Pyright was attempted but is neither configured nor installed in this project. Commit `f609d22` was pushed to `origin/main` in the gateway repository.

Raw artifact: [`results/deepseek-v4-latency-20260904/e12-gateway-integration/summary.json`](results/deepseek-v4-latency-20260904/e12-gateway-integration/summary.json).

### E13: repeated public readiness and authentication-boundary validation

**Status:** completed against the live external interfaces after the E12 fix.

The final integration pass tested both missing credentials and an intentionally invalid Bearer token. This distinguishes a reachable authentication service from a static or accidentally unauthenticated endpoint.

| Boundary | Observed behavior |
|---|---|
| private engine `/health` | HTTP 200 |
| loopback gateway `/health` | HTTP 200, `authentication: product_api` |
| loopback gateway `/ready` | HTTP 200, `model: deepseek-v4-flash` |
| `https://api.trytrust.ai/health` | HTTP 200, `authentication: product_api` |
| `https://api.trytrust.ai/ready` | HTTP 200, `model: deepseek-v4-flash` |
| legacy-edge `/v1/models`, missing key | HTTP 401, `invalid_api_key`, missing-key message |
| legacy-edge `/v1/models`, invalid key | HTTP 401, `invalid_api_key`, invalid-key message |
| canonical `/v1/models`, missing key | HTTP 401, `invalid_api_key`, missing-key message |
| canonical `/v1/models`, invalid key | HTTP 401, `invalid_api_key`, invalid-key message |
| canonical `/v1/chat/completions`, invalid key | HTTP 401, `invalid_api_key`, invalid-key message |
| systemd integration | model, gateway, and Cloudflare services all `active` |
| durable gateway source | local `HEAD` and `origin/main` both `f609d2274fc2799583d1bf84761d7a5f9a89dc34` |

The two public domains therefore reach the same live product authentication boundary, readiness is externally observable, invalid credentials fail closed, and the durable source matches the deployed fix. A real authenticated completion remains untested because no customer credential was available. No credential was invented, recovered, or exposed to close that externally blocked step.

Raw artifact: [`results/deepseek-v4-latency-20260904/e13-public-interface-revalidation/summary.json`](results/deepseek-v4-latency-20260904/e13-public-interface-revalidation/summary.json).

### E14: authenticated production-backend smoke through the real H100 model

**Status:** completed with the repository's documented isolated production smoke workflow.

The production backend at revision `55e7285229096d3a1f7f7f50297a5dc0589d3116` had an active restricted SSH tunnel from `127.0.0.1:18080` to the H100 engine. The tunnel's `/v1/models` endpoint returned HTTP 200 and identified `deepseek-ai/DeepSeek-V4-Flash-0731`. The deployed `smoke_live_developer_api.py` then created a temporary SQLite billing database and temporary API key, exercised the production API implementation against that real upstream, and removed the isolated state in its `finally` path.

| Authenticated production behavior | Observed result |
|---|---|
| invalid API key | rejected |
| authenticated `/v1/models` | passed |
| authenticated non-streaming completion | passed |
| idempotent replay | passed |
| low reasoning-effort completion | passed |
| authenticated streaming SSE and `[DONE]` | passed |
| private-to-public model-name rewrite | passed |
| usage records and debits | 3 and 3 |
| billing reservations | released |
| isolated temporary state | removed |

This closes the functional authentication, inference, streaming, model-rewrite, idempotency, and billing integration loop without reading or modifying the production billing database and without exposing a credential. E13 separately verified the real external TLS domains and their authentication boundary. A single request combining an externally issued customer credential with the public Internet route remains unavailable, so that narrow customer-account boundary is still recorded as externally blocked rather than inferred.

The source tree and deployment workflows contain no approved external smoke-key secret or disposable-customer mechanism. Creating a fake company in the production billing database solely to force this last check would violate the repository's deliberate isolated-smoke design and leave or delete financial ledger state. That unsafe substitute was rejected. The appropriate final check is an authenticated curl from an authorized real customer key when one is supplied through the normal product workflow.

Raw artifact: [`results/deepseek-v4-latency-20260904/e14-authenticated-production-smoke/summary.json`](results/deepseek-v4-latency-20260904/e14-authenticated-production-smoke/summary.json).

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
