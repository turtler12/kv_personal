# DFlash + KV-Transfer H100 Campaign

**Started:** 2026-08-31 22:48 UTC  
**Time budget:** 10 hours  
**Hardware:** 2 × NVIDIA H100 80GB HBM3 at `68.209.74.213`  
**Goal:** combine one-pass parallel token drafting with the repository's speculative decoding and KV-cache-transfer mechanisms, and beat the strongest current matched frontier without relaxing its quality contract.

## Rules

1. Keep exact-target and approximate-mapped claims separate.
2. A candidate beats a frontier only on matched model, prompt, output-length, hardware-allocation, warmup, and quality conditions.
3. Use native target, conventional speculation, and current mapped speculation as controls.
4. Record failures and implementation overhead, not only winners.
5. Select on one prompt split and confirm once on a disjoint split with at least three timing repetitions.
6. For exact greedy claims, compare token IDs against the same engine's native target output. Also record the known BF16 blockwise near-tie caveat.
7. Report TTFT, total latency, effective TPS, post-prefill decode TPS, draft latency, verify latency, accepted/proposed tokens, verifier calls, GPU memory, and target-relative quality.

## Frozen starting frontiers

### Exact target-authoritative frontier

From `OUTPUTS.md` and the retained vLLM matrix:

- Pair: Qwen3-8B draft → Qwen3-32B target.
- Output: 64 greedy tokens.
- Four prompt strata, one warmup and three repetitions.
- Median paired speedup: **1.235×**.
- Geometric-mean speedup: **1.207×**.
- Exact target equality: **4/4 prompts**.
- TTFT was worse on every prompt.

**Promotion gate:** exceed 1.235× median paired speedup and 1.207× geometric mean on the same prompts while retaining complete exactness. A compatible-target DFlash result may establish a separate stronger lossless frontier, but it does not replace the Qwen3-32B comparison.

### Approximate mapped-cache frontier

From `results/kv-transfer-speculative-20260830/high-tps-b2/final-report/RESULTS.md`:

- Pair: Qwen3-4B draft/prefill → mapped Qwen3-32B-BF16 verifier.
- Long context: eight prompts, 256 greedy tokens, one warmup and three repetitions.
- Total-latency speedup over native 32B: **1.177×**, 95% prompt-bootstrap CI **[1.045, 1.325]**.
- TTFT speedup: **2.636×**, CI **[2.333, 2.866]**.
- Median throughput: **28.21 tok/s** versus **23.70 tok/s** native 32B.
- Approximate mapped-verifier acceptance: **84.11%**.
- Strict-final task accuracy: mapped **96/128**, native 4B **89/128**, native 32B **95/128**; the mapped-minus-4B lower confidence bound was exactly zero.
- Native-32B exactness: **0/8 prompts**.

**Promotion gate:** improve matched long-context latency/TPS while maintaining at least 96/128 on the frozen task set. Native exactness remains a separately reported failure unless an exact revalidation arm is used.

### Earlier high-throughput approximate frontier

The B1 Qwen3-8B → Qwen3-32B-FP8 mapped arm reached 28.46 end-to-end TPS, 42.42 post-initialization decode TPS, and 90.61% mapped-verifier acceptance on four policy-selected 8K prompts, but was not native-32B exact. These values are diagnostics, not the primary confirmation gate.

## Initial environment observation

At 22:49 UTC both H100s were reachable, but PID 653755 (`ultravox_campaign/.venv/bin/python serve_live_comparison.py`) occupied approximately 40.7 GiB on GPU 0 and 18.3 GiB on GPU 1. The process appears to be a pre-existing live service and was not stopped. Remaining memory is sufficient for an initial Qwen3-8B plus DFlash experiment and likely an FP8 hybrid, but all timings while it is resident must be labeled potentially contended.

Cached targets include Qwen3 0.6B, 4B, 8B, 8B-FP8, 14B, 14B-FP8, 32B, and 32B-AWQ. No DFlash checkpoint was cached at campaign start.

## Experiment queue

1. Install DFlash in an isolated remote environment and validate its CLI/imports.
2. Reproduce public DFlash on Qwen3-8B with greedy block sizes 1/4/8/12/16, first on short prompts and then on retained long prompts.
3. Profile one-cycle draft/verify costs and acceptance by position.
4. Compare DFlash to native 8B and conventional small-model speculation using matched prompts and output lengths.
5. Implement a hybrid where a native 8B state supplies target hidden features to DFlash, DFlash proposes a block in one pass, and mapped 32B-FP8 verifies it.
6. Compare hybrid against existing autoregressive 8B→mapped-32B-FP8 under the same mapped state.
7. Test adaptive DFlash block sizes using recent acceptance and per-position confidence.
8. Test exact native-8B verification as a lossless control and exact native-32B revalidation where memory/runtime allow.
9. If the 8B hybrid is blocked, try Qwen3-4B DFlash with mapped 32B and/or shared-trunk target-feature conditioning.
10. Confirm any promoted candidate on a disjoint split and rerun uncontended if the live service can be safely released later.

## Live log

### 2026-08-31 22:48–22:50 UTC: campaign initialization

- Verified SSH access and both H100s.
- Found 4.6 TB free disk.
- Preserved the pre-existing Ultravox live process.
- Froze exact and approximate promotion gates above.
- Started independent audits for public DFlash integration, baseline reproduction, and hybrid design.
- The system Python environment failed because extensions built against NumPy 1.x were imported under NumPy 2.2.6. A first isolated environment also inherited the incompatible system packages.
- Reused the repository's pinned `~/kv_cache/.venv-vllm` environment, bootstrapped its missing `pip`, and installed `dflash`, `datasets`, and `accelerate`. Validation reported Torch 2.13.0+cu130, Transformers 5.16.1, two visible GPUs, and a successful `DFlashDraftModel` import.

### 2026-08-31 22:50–22:52 UTC: first real DFlash runs

Public checkpoint: `z-lab/Qwen3-8B-DFlash-b16`. Target: `Qwen/Qwen3-8B`. Both runs used the Transformers DFlash benchmark on one H100 while the pre-existing Ultravox service remained resident, so absolute timings are potentially contended.

| Configuration | Native target | DFlash | Speedup | Mean acceptance |
|---|---:|---:|---:|---:|
| GSM8K 2, 64 tokens, block 8, default reasoning | 38.62 tok/s | 42.89 tok/s | 1.11× | 2.30 |
| GSM8K 4, 128 tokens, block 16, `--reasoning off` | 39.65 tok/s | 97.29 tok/s | **2.45×** | **6.47** |

Observations:

- Disabling Qwen3 reasoning was decisive: the measured speedup rose from 1.11× to 2.45× and average acceptance from 2.30 to 6.47. This is a required configuration control, not a minor prompt-format choice.
- The 2.45× result is already substantially above the repository's 1.235× exact speculative speedup number, but it is a **separate compatible-Qwen3-8B frontier**. It does not yet beat the frozen Qwen3-8B→Qwen3-32B exact frontier on matched models and prompts.
- The public benchmark does not provide repeated paired per-prompt measurements or verify emitted token IDs against native target outputs. The result is therefore promising smoke evidence, not a promoted claim.
- Next: run the reusable matched harness over block sizes 1/4/8/12/16, record per-prompt exactness and repeated timing, then use the strongest configuration as the inner parallel drafter in an 8B→32B hierarchical or mapped-cache verifier.

### 2026-08-31 22:54–23:00 UTC: public block-size screen

Eight GSM8K prompts, 256 maximum output tokens, greedy non-thinking mode, one H100. Each public CLI arm reloads the models and reports an aggregate native control, so compare its paired speedup rather than raw throughput across rows.

| Block | Native | DFlash | Speedup | Mean acceptance |
|---:|---:|---:|---:|---:|
| 4 | 39.70 tok/s | 62.05 tok/s | 1.56× | 3.34 |
| 8 | 41.03 tok/s | 89.74 tok/s | 2.19× | 5.29 |
| 12 | 38.38 tok/s | 98.69 tok/s | **2.57×** | 6.23 |
| 16 | 41.30 tok/s | **105.61 tok/s** | 2.56× | **6.85** |

Interpretation:

- Width 12 had the best reported speedup by 0.01×, while width 16 had the highest absolute DFlash throughput. This is effectively a tie under a one-pass aggregate screen and motivates a repeated paired comparison rather than premature tuning.
- Acceptance increases monotonically through width 16, but accepted tokens per proposed slot decline. Width selection therefore needs to trade target-call amortization against wasted parallel positions.
- A first vLLM 0.28 native-DFlash smoke was accidentally overlapped with this Transformers sweep and failed during engine initialization with a Triton CUDA illegal-memory-access error. The shell pipeline masked the failure as exit zero. No performance claim is drawn from it. Retry serially with `pipefail`, the documented vLLM width of 15 speculative tokens for a block-16 checkpoint, and the FlashAttention backend before deciding that serving integration is incompatible.
- A new repository harness now uses true `target.generate` as the native baseline, labels DFlash width 1 only as an algorithmic control, performs paired prompt/repetition timings, and compares emitted token IDs. Its CPU contract tests pass.

### 2026-08-31 23:01–23:05 UTC: matched frozen-prompt benchmark

Ran the true-native harness on the same four prompt texts and 64-token output length as the frozen exact frontier, with one warmup and three repetitions. This comparison is still a same-target Qwen3-8B control, not the 32B promotion test.

| Block | Median paired speedup | Geometric mean | Median latency | Mean accepted/step | Canonical exactness |
|---:|---:|---:|---:|---:|---:|
| 1 control | 1.092× | 1.091× | 1353.7 ms | 1.00 | 12/12 |
| 4 | 2.098× | 2.024× | 725.5 ms | 2.60 | 12/12 |
| 8 | 2.392× | 2.522× | 643.9 ms | 3.47 | 12/12 |
| 12 | 2.708× | 2.712× | 590.5 ms | 3.83 | 12/12 |
| 16 | **3.202×** | **2.984×** | **542.6 ms** | **4.25** | **12/12** |

Width-16 per-prompt geometric-mean speedups were 1.861×, 4.780×, 4.358×, and 2.046×. Thus every prompt improved materially, including the long-context case.

Exactness diagnosis:

- All three DFlash repetitions at every width were internally deterministic and matched the first and majority native output on all four prompts, giving 12/12 canonical matches for each width.
- One of three native `target.generate` repetitions on the long prompt diverged at token 20, while every DFlash width remained identical to the other two native repetitions. Consequently the original paired accounting showed 11/12 rather than 12/12 for every width. This is native BF16 near-tie instability, not a DFlash-width-specific divergence.
- The harness schema was revised to report canonical native equality, paired equality, and native determinism separately so this failure mode cannot be mistaken for speculative-decoding corruption.

Result: DFlash establishes a new compatible-Qwen3-8B exact control frontier at 3.202× median paired speedup, versus the repository's prior exact shared-trunk Qwen3-8B result below 1× aggregate. The next meaningful gate remains an authoritative Qwen3-32B hybrid.

### 2026-08-31 23:06–23:44 UTC: exact hierarchical DFlash 8B → authoritative 32B-AWQ

Implemented and exercised `benchmark_qwen3_8b_dflash_32b_hierarchical.py`. A native Qwen3-8B context model supplies the DFlash target features, DFlash predicts multiple positions in one pass, and Qwen3-32B-AWQ verifies the full candidate block. On every rejection the implementation crops the transient DFlash, context-model, and target caches, emits the authoritative 32B correction token, and resynchronizes all three states. The native 8B and authoritative 32B block verifiers run concurrently on separate H100s.

The BF16 32B target could not coexist with the preserved live service. The AWQ target was therefore used as a memory-compatible authoritative control. Environment bring-up exposed four failures that are now resolved and retained in the logs: the repository Transformers 4.57 environment lacks DFlash's `DynamicCache.activate_past_recording`; Transformers 5.16 delegated AWQ loading to an absent `gptqmodel`; that package needed several no-dependency runtime packages; and its first Machete JIT compile could not find Ninja until `.venv-vllm/bin` was added to `PATH`. The successful JIT compile took about six minutes. These were packaging/integration failures, not benchmark results.

Matched test: the four frozen exact-frontier prompts, 64 greedy tokens, one warmup, three timed repetitions. Both widths produced the exact native Qwen3-32B-AWQ token IDs in **12/12** runs.

| Width | Paired median | Geometric mean | Wins | Mean DFlash acceptance | Exactness |
|---:|---:|---:|---:|---:|---:|
| 8 | 1.074× | 1.148× | 6/12 | 27.9% | 12/12 |
| 16 | **1.172×** | **1.270×** | **9/12** | 17.9% | **12/12** |

Width-16 per-prompt median speedups were 1.011×, 2.375×, 1.328×, and 0.811×. The corresponding acceptance rates were 11.0%, 38.8%, 16.3%, and 5.6%. Width 16 wins despite lower slot acceptance because it reduces authoritative target calls more aggressively on the favorable prompts. Width 8 improves acceptance but performs less well overall, so acceptance percentage alone is the wrong scheduler objective.

Interpretation and next decision:

- This is the first end-to-end exact DFlash-to-larger-target result in the campaign. The authoritative target makes the method lossless by construction, and raw step traces verify correction/crop/resynchronization behavior rather than only final strings.
- The 1.270× geometric mean exceeds the frozen BF16 exact frontier's 1.207×, but the 1.172× paired median does not exceed 1.235×. More importantly, AWQ versus BF16 is not a matched target, so this establishes an **AWQ hybrid frontier**, not a replacement for the frozen BF16 claim.
- Prompt heterogeneity is the principal weakness. A fixed block is counterproductive at 5.6% acceptance. The next implementation should choose the width using recent accepted length and compare against conventional sequential 8B speculation on this same AWQ target.
- During the later runs a second pre-existing text-comparison service appeared and raised resident memory to roughly 49 GiB on GPU 0 and 52 GiB on GPU 1. It was also preserved. Absolute latency remains contended; paired in-process ratios are the useful signal.

Artifacts: `results/dflash-kv-20260831/hierarchical-awq/frozen-prompts-b{8,16}-64-r3.json`. Each JSON contains native and hybrid token IDs, per-step candidate/target IDs, cache lengths, phase timings, target-call counts, and acceptance histograms.

### 2026-08-31 23:44–23:52 UTC: native vLLM DFlash + LMCache integration

Exercised the repository harness through vLLM 0.28's public `LLM.generate` interface with `spec_method=dflash`, the required 15 speculative tokens for the block-16 checkpoint, and then `LMCacheConnectorV1` in `kv_both` mode. This closed the serving and cache-connector integration boundary rather than relying on a copied DFlash loop.

Three initialization failures were resolved in sequence: 25% GPU utilization left no KV blocks; 35% fit; FlashInfer could not locate Ninja until `.venv-vllm/bin` was added to `PATH`; and a 512-token engine rejected the 2,183-token prompt, so the final matched run used `max_model_len=4096`. The earlier Triton illegal-memory-access failure did not recur when the documented width and serial startup were used.

Four frozen prompts, 64 greedy tokens, one warmup and three repetitions on contended GPU 0:

| Arm | Median paired speedup | Geometric mean | Wins | Median TTFT speedup | Native token equality |
|---|---:|---:|---:|---:|---:|
| vLLM DFlash | 1.981× | 1.990× | 9/12 | 0.987× | 9/12 |
| vLLM DFlash + LMCache | **1.977×** | **2.356×** | **12/12** | **2.163×** | 9/12 |

The 2,183-token prompt is the important cache-transfer case. Plain DFlash regressed from native 475.38 ms to 772.55 ms and from 48.97 ms to 104.61 ms TTFT. LMCache stored a 2,048-token, 0.3203 GB prefix after the first request, then retrieved all 2,048 tokens in 3.90–3.95 ms at about 81–82 GB/s. The combined arm reduced median latency to **441.54 ms** and TTFT to **14.24 ms**, turning that prompt from 0.616× to 1.077× while preserving DFlash's large short-prompt wins. Prompts shorter than LMCache's 256-token chunk had zero cache hits, as expected.

Quality caveat, corrected after the disjoint cache-hit audit: DFlash and DFlash+LMCache were each internally deterministic, but the two arms were **not** identical on the long cache-hit prompt. Stock LMCache 0.5.4 classifies DFlash as EAGLE and expands its cache shape from the target's 36 layers to 41 layers by including five draft layers. The apparent long-context cache speedup therefore cannot be claimed as correct. The separately launched non-eager DFlash arm also differed from native at token 19 of the long prompt, while matching it on the other 9/12 timed runs. The serving result is a throughput diagnostic, not a promoted lossless frontier. Repeated negative pin-count warnings are a second reason not to treat this connector path as production-clean.

Artifacts: `results/dflash-kv-20260831/vllm/{native-4p-64-r3,dflash-b15-4p-64-r3,dflash-lmcache-b15-4p-64-r3}.{json,log}`.

### 2026-08-31 23:52–2026-09-01 00:03 UTC: conventional 8B → 32B-AWQ control

Ran vLLM's ordinary autoregressive `draft_model` speculation against the same Qwen3-32B-AWQ target and four prompt texts. The first TP2 native attempt at 30% utilization OOMed during CUDA-graph sampler warmup because the two preserved services left only 26–31 GiB free per GPU. Adding an explicit `--enforce-eager` benchmark control and lowering utilization to 25% made the native arm run. The conventional drafter initially loaded the full 17.04 GiB Qwen3-8B on TP rank 0 and left no KV blocks. A `draft_tensor_parallel_size=2` control was added through vLLM's public `speculative_config`; this build still loaded the drafter only on rank 0, but increasing utilization to 29% and lowering the maximum context to the measured feasible 2,400 tokens provided 0.57 GiB of KV space. The longest actual request is 2,247 tokens including output, so no prompt was truncated.

Matched greedy result, one warmup and three repetitions:

| Prompt | Native 32B-AWQ | Conventional k=2 | Paired speedup | TTFT speedup | Exact |
|---:|---:|---:|---:|---:|---:|
| 0 | 1759.19 ms | 1653.46 ms | 1.064× | 0.487× | 3/3 |
| 1 | 1904.92 ms | 1538.62 ms | 1.239× | 0.528× | 3/3 |
| 2 | 1888.35 ms | 1420.15 ms | 1.328× | 0.522× | 3/3 |
| 3 | 2055.03 ms | 1626.81 ms | 1.268× | 0.727× | 3/3 |

Aggregate conventional control: **1.251× paired median**, **1.217× geometric mean**, 12/12 latency wins, but only 0.525× median TTFT speedup. Token IDs matched the native AWQ vLLM arm in **12/12** runs. This is the relevant same-target ordinary-speculation baseline. The Transformers hierarchical DFlash width-16 arm has a higher 1.270× geometric mean but lower 1.172× median; the engines and GPU placement differ, so neither ratio alone establishes a matched winner. It does establish that the fixed hierarchical DFlash implementation has not yet displaced a tuned production serving baseline.

Artifacts: `results/dflash-kv-20260831/hierarchical-awq/{native-vllm-tp2-eager-64-r3,conventional-8b-k2-tp2draft-vllm-tp2-eager-u29-64-r3}.{json,log}`.

### 2026-09-01 00:08–00:14 UTC: disjoint public-interface confirmation and cache audit

Created a disjoint four-prompt set with three short strata and one 2,723-token repeated-context request. All arms ran through vLLM's public `LLM.generate` interface for 64 greedy tokens, one warmup, and three timed repetitions. This set was not used to choose block width.

The first non-eager run exposed two independent correctness problems. Plain DFlash matched native on only 6/12 paired runs. Stock DFlash+LMCache matched native on only 3/12 and changed the cache-hit long prompt at its first emitted token relative to plain DFlash. Although stock LMCache retrieved 2,560 tokens in 4.73–4.83 ms at 83–85 GB/s and produced a 2.230× geometric-mean speedup, that number is invalid as a quality-preserving claim.

Enabling eager execution removed the DFlash numerical divergence on this split:

| Prompt | Native eager | DFlash eager | Paired speedup | TTFT native → DFlash | Exact |
|---:|---:|---:|---:|---:|---:|
| 0 | 809.93 ms | 431.77 ms | 1.876× | 25.46 → 31.96 ms | 3/3 |
| 1 | 804.10 ms | 318.31 ms | 2.526× | 25.37 → 31.82 ms | 3/3 |
| 2 | 804.28 ms | 399.40 ms | 2.014× | 25.42 → 31.79 ms | 3/3 |
| 3 | 845.09 ms | 374.28 ms | 2.258× | 63.31 → 64.90 ms | 3/3 |

Aggregate eager result: **2.136× paired median**, **2.154× geometric mean**, four of four prompt wins, and exact native token equality in **12/12** runs. Eager mode costs absolute native throughput and slightly worsens TTFT, but it is the first strict, repeated, disjoint vLLM confirmation for same-target DFlash in this campaign.

To isolate the connector bug, LMCache's installed DFlash layer accounting was temporarily changed to allocate only the 36 target layers. The public integration then failed on its first save with `ValueError: could not broadcast input array from shape (41,) into shape (36,)`: vLLM exposes all 41 target-plus-draft KV tensors to the connector. A second patch filtered registration to the first 36 target tensors. That made store/retrieve execute and restored 2,560 tokens in 4.19–4.28 ms at 82–84 GB/s, but the cache-hit long prompt still changed output and slowed from 374.28 ms to 566.93 ms. The corrected arm matched native in only 9/12 runs. Restoring target state alone leaves DFlash's five-layer internal state inconsistent with the retrieved prefix. A correct integration must reconstruct or cache DFlash state with method-specific semantics, or disable speculation on cache-hit requests. Both temporary environment patches were restored.

Artifacts: `results/dflash-kv-20260831/confirmation/{native-eager-r3,dflash-eager-r3,native,dflash,dflash-lmcache,dflash-lmcache-targetonly-filtered-eager-r3}.{json,log}` and `dflash-lmcache-targetonly-eager-r3.log`.

### 2026-09-01 00:03–00:16 UTC: adaptive width and alternate-target branches

The first adaptive scheduler used recent accepted DFlash positions plus measured proposer/verifier cost to shrink or cautiously grow the next block. CPU state-machine tests passed, but the first four-prompt H100 run matched native in only 9/12 repetitions. The divergence was traced to a width-dependent SDPA near-tie at a rejected correction boundary: a width-3 target verification selected token 421 where a canonical one-token target step selected the native token. The exactness fix now replays every rejected correction as one target token before committing it. Nine focused CPU tests pass.

A one-repetition H100 validation after that fix matched native in **4/4 prompts** and raised mean DFlash slot acceptance to 49.3%, but it was much slower: per-prompt speedups were 0.482×, 0.610×, 0.691×, and 0.342×, for a **0.546× median** and **0.513× geometric mean**. The scheduler collapsed mostly to widths 2–4, increasing target calls, and exact correction replay added another target call on nearly every rejection. This version is rejected. The useful follow-up is not finer width shrinking. It is a two-regime scheduler that retains wide parallel blocks when productive and falls back to conventional autoregressive speculation, plus selective correction replay only when the target-logit margin is genuinely close.

The Qwen3-14B-FP8 authoritative-target branch was also exercised because it fit beside the preserved services. Transformers 5.16 first failed on a missing tensor-parallel plan for the dense FP8 expert class; a compatibility override allowed loading, but the first inference then produced a CUDA illegal-address failure inside the DeepGEMM FP8 kernel. This branch did not produce a valid measurement and is not used in comparisons. The 32B-AWQ path remains the validated larger-target configuration in the current environment.

Artifact: `results/dflash-kv-20260831/hierarchical-8b/adaptive-canonical-r1.{json,log}`. The earlier failed adaptive and fixed controls are retained beside it for diagnosis.

### 2026-09-01 00:17–00:41 UTC: width confirmation and selective correction replay

The disjoint eager-vLLM split was screened once at 3, 7, 11, and 15 speculative tokens. Every width matched the canonical native tokens in 4/4 prompts. Geometric-mean speedups were 1.689×, 1.907×, 1.992×, and **2.142×** respectively; paired medians were 1.651×, 1.950×, 2.073×, and **2.132×**. The maximum b16 checkpoint width remains the best choice. Shortening the parallel block does not improve this prompt mix.

The hierarchical state machine now supports opt-in `always`, `near_tie`, and `never` correction replay policies while retaining strict `always` as the default. `near_tie` measures the target's top-two logit gap at a rejected boundary and pays for a canonical one-token replay only below a configured threshold. Seventeen focused CPU tests cover the policy and state paths.

On the authoritative 32B-AWQ target, one-repetition width-16 screens gave:

| Replay rule | Replays | Exact | Paired median | Geometric mean |
|---|---:|---:|---:|---:|
| near-tie ≤ 0.25 | 10 | 4/4 | 1.099× | 1.150× |
| near-tie ≤ 0.05 | 3 | 4/4 | **1.129×** | **1.199×** |
| exact ties only | 1 | 4/4 | 1.112× | 1.183× |

The 0.05 rule is the best measured exact-on-screen candidate, but one repetition is selection evidence rather than promotion evidence. It approaches the conventional control's 1.217× geometric mean while retaining the wide DFlash benefit, and avoids 7 of the 10 replays paid by the conservative 0.25 rule. A width-12 check at threshold 0.05 also remained exact but was weaker at 1.120× median and 1.156× geometric mean. Width 16 remains selected.

Artifacts: `results/dflash-kv-20260831/confirmation/dflash-eager-b{3,7,11}-r1.*`, `results/dflash-kv-20260831/hierarchical-8b/fixed-neartie-m01-r1.*`, and `results/dflash-kv-20260831/hierarchical-awq/fixed-b{12,16}-neartie-*.{json,log}`.

### 2026-09-01 00:41–00:49 UTC: integrated wide-DFlash/native-8B cascade

Implemented an opt-in one-way cascade inside the same cache-owning state machine. It begins with wide DFlash probes, then either retains one-pass b16 proposals or permanently switches to sequential native-8B k=2 proposals from the already-live context cache. The 32B target remains authoritative in both routes. The transition freezes the DFlash cache, preserves the pending-anchor invariant, and reuses the configured correction replay policy. Twenty-one CPU tests cover route selection, cache retirement, corrections, exact emitted sequences, and default compatibility.

The first threshold-4 H100 smoke incorrectly kept DFlash for a weak long prompt and diverged under the experimental 0.05 replay rule. Raising the two-probe threshold to 6 separated that smoke's routes and restored exactness in 4/4 same-target prompts. On 32B-AWQ it routed probe counts 7 and 18 to DFlash, and counts 3 and 5 to native k=2. The result was exact in 4/4 prompts, with speedups 0.980×, 2.152×, 1.014×, and 0.946×, a 0.997× median, and a 1.193× geometric mean. This did not beat either fixed selective-replay DFlash or the conventional vLLM control.

The failure is informative: two early blocks are not a stable estimate of full-sequence DFlash value. The prompt with probe count 3 later contains a fully accepted width-16 block and benefits from DFlash, while the prompt with count 5 remains weak. A five-block probe cleanly separates the retained traces: cumulative accepted counts are 11, 31, 20, and 6. The final routing experiment therefore tests five probes with threshold 10 rather than further shrinking block width.

The five-probe/threshold-10 candidate was then run with one warmup and three repetitions against 32B-AWQ. It retained wide DFlash on the first three prompts and switched only the weak long prompt to native-8B k=2. All **12/12** outputs matched the authoritative native target. Per-prompt median speedups were 0.966×, 2.216×, 1.248×, and 0.918×. Aggregate performance was **1.110× paired median**, **1.251× geometric mean**, and 6/12 latency wins.

This is a real improvement over the exact selective-replay fixed arm's 1.199× geometric mean and exceeds the conventional vLLM control's 1.217× geometric mean by 2.8%. It does **not** beat conventional speculation's 1.251× paired median or 12/12 win count, and the routing thresholds were selected on these traces. It is therefore the strongest experimental composition by geometric mean, not a production promotion. The next narrow optimization is the sequential fallback width: k=2 improves the worst DFlash prompt but remains below native, so k=4 is tested without changing the successful wide-DFlash routes.

Artifact: `results/dflash-kv-20260831/hierarchical-awq/cascade-p5-t10-neartie-m005-r3.{json,log}`.

The fallback width was then made configurable and k=4 was tested with the same five-probe policy for three repetitions. It remained exact in 12/12 runs but reduced the long-prompt median from 0.918× to 0.874× because native-8B acceptance fell to 47.2%. Aggregate geometric mean was 1.247× versus 1.251× for k=2. The k=2 cascade remains selected.

Artifact: `results/dflash-kv-20260831/hierarchical-awq/cascade-p5-t10-k4-neartie-m005-r3.{json,log}`.

## Campaign conclusion

### What worked

1. **Parallel output-token drafting is effective.** Native vLLM DFlash b16 in eager mode produced an exact 12/12 disjoint confirmation at **2.136× paired median** and **2.154× geometric mean** over native Qwen3-8B. The maximum width beat 3/7/11-token alternatives.
2. **A larger authoritative target can verify DFlash blocks losslessly.** The 8B-conditioned DFlash → 32B-AWQ state machine maintained exact target tokens, including rejection, cache crop, correction, and route-transition paths.
3. **Selective correction replay recovers most of the observed exactness cost.** A 0.05 top-two-logit threshold reduced correction replays from 10 to 3 on the one-repetition AWQ screen while preserving 4/4 exactness.
4. **The composed cascade improved a meaningful aggregate.** Five wide probes followed by wide DFlash or native-8B k=2 reached **1.251× geometric mean**, 2.8% above the exact conventional vLLM control's 1.217×, with 12/12 exact outputs.

### What did not work

1. The cascade's **1.110× paired median and 6/12 wins** did not beat conventional speculation's **1.251× median and 12/12 wins**. The aggregate gain is driven by one highly favorable DFlash prompt.
2. Acceptance-driven shrinking to widths 2–4 was exact after canonical replay but collapsed to 0.513× geometric mean. Wide-or-fallback is preferable to continuously shrinking parallel width.
3. k=4 sequential fallback was weaker than k=2. More autoregressive draft work did not amortize verification on the weak long prompt.
4. Stock LMCache 0.5.4 is not correctness-safe with DFlash. It treats DFlash as EAGLE and mixes five draft layers into a 36-layer target cache. Filtering to target layers made transfer run but still changed the cache-hit output because DFlash state was not reconstructed.
5. The 14B-FP8 alternate target remained blocked by a DeepGEMM CUDA illegal-address failure. It yielded no valid benchmark.

### Recommended next implementation order

1. Add a DFlash-aware LMCache integration that restores the 36 target layers and then reconstructs the five-layer DFlash state from the retrieved prefix, or bypasses DFlash for cache-hit requests. Target-layer filtering alone was tested and is insufficient. Validate cold/hit token equality before timing.
2. Move the wide-or-native router into vLLM so DFlash and conventional speculation share one optimized target engine. The current Python/Transformers cascade proves the policy and exactness but pays extra context-model and Python-loop overhead.
3. Train or distill a DFlash head against the actual 32B target features, or train an 8B-conditioned head on 32B residual corrections. Current cross-model acceptance is too heterogeneous for a fixed public 8B head.
4. Replace the hand threshold with a calibrated route predictor using the first five acceptance lengths, target-logit margins, prompt length, and measured proposal/verify time. Train on a selection split and confirm once on a disjoint split.
5. Re-run the promoted candidate uncontended. Both preserved live services remained resident throughout this campaign, so absolute latency should be reconfirmed even though paired ratios were stable.

### Final frontier table

| Configuration | Target contract | Paired median | Geometric mean | Exactness | Status |
|---|---|---:|---:|---:|---|
| vLLM eager DFlash b15 | same Qwen3-8B | **2.136×** | **2.154×** | 12/12 | confirmed compatible-target frontier |
| Conventional vLLM 8B k2 → 32B-AWQ | authoritative AWQ | **1.251×** | 1.217× | 12/12 | strongest production-style control |
| Five-probe DFlash/native-k2 cascade → 32B-AWQ | authoritative AWQ | 1.110× | **1.251×** | 12/12 | experimental GM winner, not promoted |
| Fixed DFlash b16 + selective replay → 32B-AWQ | authoritative AWQ | 1.129× | 1.199× | 4/4 | selection-only screen |
| Stock DFlash + LMCache | same Qwen3-8B | invalid | invalid | failed | connector correctness bug |

All campaign claims above are backed by synchronized JSON/log artifacts under `results/dflash-kv-20260831/`. The benchmark defaults remain conservative: fixed width, cascade off, and correction replay always. Experimental faster policies require explicit CLI flags.
