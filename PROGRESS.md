# KV-transfer + speculative-decoding experiment progress

## Objective

Find a real KV-cache-transfer plus speculative-decoding design that improves exact Qwen3-32B inference on two H100s. The campaign tests both 8B→32B target bootstrapping and the reverse 32B→8B draft bootstrapping path, while separating provisional latency from committed target-quality latency.

## Environment

- Host: `ubuntu@68.209.74.213`
- Hardware: 2 × NVIDIA H100 80GB HBM3
- Draft/source: `Qwen/Qwen3-8B` on `cuda:0`
- Target/verifier: `Qwen/Qwen3-32B` on `cuda:1`
- Runtime: Python 3.12.14, PyTorch 2.9.1+cu128, Transformers 4.57.3, NumPy 2.3.5
- Mapper: `artifacts/qwen3-8b-to-32b-20260819T030800Z/fit/mapper-k1.safetensors`
- Mapper SHA-256: `d6c31c552bfca511ac10fe5d0f31beae2b9e17e28d34a8ac6d905092ca3fa10a`

## Success definitions

1. **Pipeline:** mapping, speculative block verification, rollback, correction, and cache resynchronization run end to end.
2. **Quality:** committed greedy output equals native Qwen3-32B output for every case.
3. **Latency:** committed TTFT or committed TPS beats native Qwen3-32B on equal hardware.
4. **Cost:** active GPU time per committed token beats native Qwen3-32B.

Approximate mapped-cache output is never counted as target-quality output.

## Completed work

- [x] Verified both H100s and cached pinned checkpoints.
- [x] Repaired the remote runtime and verified Qwen3/DynamicCache imports.
- [x] Ran real 8B→32B KV mapping and injection.
- [x] Implemented native 8B, native 32B, standard speculative, mapped approximate, and mapped-plus-exact hybrid arms.
- [x] Added CPU state-machine tests, including mismatch, rollback, and exact revalidation.
- [x] Passed 11 local and 11 remote tests.
- [x] Swept proposal widths 1, 2, 4, and 8 on four short-to-long prompts, two measured repetitions, 24 tokens each.
- [x] Captured rather than discarded BF16 output-equality counterexamples.
- [x] Downloaded raw JSON artifacts under `results/kv-transfer-speculative-20260830/`.

## Iteration log

### Runtime and injection

The initial environment mixed an old Transformers installation and failed importing `GenerationMixin`. A clean reinstall of Transformers 4.57.3, Tokenizers 0.22.1, Hugging Face Hub 0.36.0, and NumPy 2.3.5 fixed it. The real mapped-cache injection then completed on both H100s.

### First four-arm smoke

The first smoke produced all four requested paths. Approximate mapping reduced its first committed-by-that-arm token time, but generated `" The sun emits light ..."` instead of native target `" The sky appears blue ..."`. Exact hybrid output matched in this smoke, but was much slower.

A timing-accounting bug was found because one reported speculative TTFT exceeded total latency. The target-prefill interval was being measured after generation due Python argument evaluation order. It was fixed before the full sweep.

### Proposal-width sweep

The first k=2 run stopped on a standard-speculative/native mismatch. The benchmark was changed to preserve the complete counterexample and continue, rather than hide the failed case. The mismatch was deterministic on the arithmetic prompt and depended on verifier block width, consistent with BF16 batched-versus-tokenwise near-tie sensitivity.

### Native draft baseline

A missing native Qwen3-8B arm was added and the k=1 suite was rerun. Median native 8B TTFT was 20.64 ms and TPS was 51.68, versus 37.22 ms and 28.86 TPS for native 32B.

## Result

- **Pipeline success: PASS.** Every cache path ran end to end on real models and GPUs.
- **Quality success: FAIL overall.** Approximate mapped output matched native 0/32 times. Exact standard speculation matched 28/32 rows, and hybrid matched 26/32 rows under BF16.
- **Latency success: FAIL.** Best exact standard arm, k=1, had 108.96 ms median TTFT and 12.14 TPS versus native target 36.93 ms and 29.22 TPS.
- **Cost success: FAIL.** Exact speculative paths occupied both GPUs and took more wall time per committed token than the one-GPU native target path.

The useful scientific result is a no-go for this implementation and mapper, not a deployment win. KV transfer can lower a provisional long-prompt boundary, but exact revalidation removes the benefit and adds substantial work.

## Extended campaign: making KV-assisted speculation useful

### 2026-08-30 01:12 PDT: restart from fundamentals

The initial custom loop established that naive serialized composition is not viable, but it did not exhaust the idea. The next campaign starts by removing implementation overhead before judging the mechanism.

Prior-art directions reviewed:

- Hugging Face assisted generation provides an optimized correctness reference with dynamic speculation lookahead.
- TriForce gets long-context wins by using a retrieval-compressed target KV cache as an intermediate drafter, then exact hierarchical verification.
- KVSpec feeds target KV semantic information into a trained draft model through cross-attention after inverse RoPE. This is materially different from injecting an inaccurate cross-model cache directly into the target.
- EAGLE predicts target features rather than only tokens, suggesting that the regression artifact is more promising as draft conditioning than as an authoritative target cache.
- QuantSpec uses the same target architecture with quantized weights/cache, avoiding cross-model representation mismatch.

Immediate hypotheses and next experiments:

1. **Optimized conventional baseline:** run upstream `assistant_model` generation and establish whether Qwen3-8B is a useful draft when framework overhead, rollback replay, and missing bonus-token optimization are removed.
2. **One-pass suffix revalidation:** have the draft propose a suffix, then run exact Qwen3-32B once on `prompt || suffix`. This avoids separately prefilling the exact target cache before verification and is the cleanest chance to turn long-prompt prefill parallelism into a win.
3. **Mapped-target proposer:** compare direct-layer and ridge mapped caches as provisional target-shaped proposers. Promote only if they improve accepted tokens per target verification over native 8B drafting.
4. **Agreement gating:** use native 8B and mapped-target agreement to choose a longer draft block only when confidence is high, without treating mapped KV as exact.
5. **Target-KV-conditioned drafter:** if simple mechanisms fail, train a small cross-attention/adapter draft head on de-RoPE target KV, following the KVSpec direction rather than direct cache injection.

Success remains exact committed output plus better committed latency/TPS. Provisional rendering is measured separately and cannot satisfy the quality gate.

### 2026-08-30 01:14 PDT: optimized upstream baseline

Ran Transformers 4.57.3 assisted generation on the real Qwen3-8B/Qwen3-32B pair, 32 generated tokens, after one warmup-equivalent repetition:

| Schedule | Median latency | Exact native output |
|---|---:|---:|
| Native 32B | 1114.05 ms | 2/2 |
| Constant k=1 | 1187.67 ms | 2/2 |
| Constant k=2 | **1081.87 ms** | 2/2 |
| Constant k=4 | 1127.56 ms | 2/2 |
| Constant k=8 | 1416.10 ms | 2/2 |
| Heuristic | 1393.16 ms | 2/2 |

This is the first positive result: optimized conventional speculation at k=2 was 2.9% faster than warmed native 32B while preserving the exact token sequence. It also proves the earlier custom loop's large slowdown was implementation overhead, not an inherent failure of the model pair.

Caveat: this smoke exposed generation-config and missing-attention-mask warnings. The next baseline must pass explicit attention masks and fully explicit generation configuration before the 2.9% gain is accepted.

Next experiments from this result:

1. Reproduce k=2 across the four prompt-length strata and more repetitions with explicit masks/config.
2. Instrument assistant acceptance to determine whether ridge-derived signals can safely increase k only on high-confidence steps.
3. Test one-pass exact suffix revalidation at long prefixes, where prefill dominates and batching draft tokens has the largest theoretical payoff.

### 2026-08-30 01:23 PDT: rigorous assisted baseline

Reran native and upstream assisted generation with explicit attention masks, explicit greedy settings, constant schedules, 64 tokens, two warmups, and five measured repetitions on four prompt strata.

| Prompt | Native ms | k=1 speedup | k=2 speedup | k=3 speedup | k=4 speedup |
|---:|---:|---:|---:|---:|---:|
| 0 | 2190.38 | 0.955× | **1.005×** | 0.972× | 0.960× |
| 1 | 2217.34 | 0.969× | 0.992× | 0.927× | 0.873× |
| 2, arithmetic | 2219.15 | 1.022× | **1.167×** | **1.166×** | **1.201×** |
| 3, long context | 2587.96 | 0.855× | 0.864× | 0.820× | 0.714× |

Geometric-mean k=2 speedup was only 1.002×. More importantly, the apparent 16.7% arithmetic win did not exactly match native BF16 greedy output. k=1 also mismatched one different prompt. Thus no schedule passed both universal equality and aggregate speedup. The result confirms that even upstream assisted generation can change argmax choices under blockwise BF16 kernels.

Decision: keep upstream generation as the performance baseline, but define exactness against the target verifier's blockwise distribution rather than bitwise tokenwise BF16 only when the product permits numerical tolerance. For the strict current gate, these arms fail.

Next experiment: direct layer-copy mapping previously beat ridge by a wide quality margin (41.7% versus 27.6% top-1), so compare it as a mapped-cache proposer before investing in a learned confidence adapter. If direct mapped drafting cannot beat native-8B acceptance, stop injecting cross-model caches and move the transferred representation into a cheap scheduling feature instead.

### 2026-08-30 01:26 PDT: direct cache beats ridge, but not the native draft

The first direct-mapping run exposed and repaired a target-layer metadata bug. The rerun completed all five arms over eight rows.

| Mapped proposer | Median TTFT | Median latency | Draft acceptance | Full native equality |
|---|---:|---:|---:|---:|
| Ridge k=1 | 175.83 ms | 2280.17 ms | 39.6% | 0/8 |
| Direct layer copy | **129.06 ms** | 2317.98 ms | **52.1%** | 0/8 |
| Native 8B draft, reference | n/a | n/a | **78.1%** | verified separately |

Direct copy decisively improved both mapping cost and proposal agreement over ridge, confirming the prior quality ranking. It still lost to the native 8B draft and never reproduced the full target sequence. Direct mapped caches therefore remain useful only as a signal or provisional state, not as the primary proposer or verifier.

A notable signal emerged: ridge mapped agreement was 62.5% on the arithmetic prompt where aggressive speculation was fastest, but only 4.2% on the long prompt where speculation was slowest. This motivates a prompt-level KV agreement gate. The gate must include its own cost and must beat both always-native and always-speculate policies.

In parallel, the custom exact engine is being repaired to crop to the already accepted cache prefix and replay only the correction token, instead of replaying every accepted token. This directly addresses one of the largest artificial overheads in the first implementation.

### 2026-08-30 01:32 PDT: custom-engine optimization

Reusing the accepted cache prefix reduced k=2 standard-speculative median latency from 1886.2 ms to 1407.0 ms and raised committed throughput from 12.75 to 17.08 tokens/s, a 25.4% latency reduction and 34.0% throughput increase. It retained the same 6/8 bitwise-equality result.

Overlapping independent 8B and 32B prefills did not improve the short-prompt median, but on the long prompt it reduced committed TTFT from 462.99 ms to 389.48 ms and total latency from 1897.44 ms to 1824.55 ms. Native target TTFT was still about 298 ms, so the optimized custom arm remains slower.

Decision: accepted-prefix cropping is retained. Parallel prefill is retained for long contexts but is insufficient alone. The next system test is the mapped-KV agreement gate, including every microsecond of mapping and screening overhead.

### 2026-08-30 01:35 PDT: mapped-KV scheduling gate

Implemented and ran a genuine KV-assisted policy: map the prompt cache, score the first four 8B proposals with the approximate target state, discard all approximate state, and then select either fresh native generation or upstream speculative generation. Only the later fresh target path can commit tokens.

With a threshold of two agreeing tokens, both ridge and direct gates selected native generation for all prompts. Ridge first-prefix agreement was `[1, 0, 0, 0]`; direct was `[0, 0, 0, 0]`. The corresponding exact 8B-versus-native-32B prefix labels were `[4, 2, 0, 1]`, so neither mapped signal ranked the useful draft prefixes correctly.

The ridge gate cost 239-317 ms and the direct gate cost 197-273 ms before generation. Median end-to-end latency became 2578 ms for ridge and 2598 ms for direct, worse than the approximately 2190-2588 ms native baselines. This route fails both predictive-value and cost gates.

Next experiments:

1. Sweep linear interpolation and extrapolation between direct and ridge caches. Direct is better, so a small or negative ridge coefficient may recover a useful target-shaped proposer.
2. If no blend beats native 8B proposal agreement, stop using mapped caches for online scoring. The only defensible next architecture is a trained KV-conditioned draft adapter, similar to KVSpec, because raw injection has now failed as verifier, proposer, and scheduling signal.

### 2026-08-30 01:39 PDT: ridge/direct interpolation closes the raw-injection branch

Swept cache interpolation coefficients `-1.0`, `-0.5`, `0.25`, `0.5`, and `0.75`, where zero is direct layer copy and one is the fitted ridge cache. Positive blends reached at most 71.9% proposal acceptance in this short eight-token screen, below the 75.0% native-8B draft reference in the same runs. Negative extrapolation collapsed to 15.6% and 3.1%. Every approximate mapped output remained unequal to native target output.

This closes the simple raw cross-model cache path. Ridge is not providing a useful correction direction, and direct/ridge mixtures do not beat the ordinary draft model. The result is consistent with representation mismatch rather than a tunable interpolation error.

Next experiment from this result: adopt the QuantSpec principle and remove the representation mismatch entirely. Use the official same-architecture `Qwen3-32B-AWQ` checkpoint as the draft on GPU 0 and the pinned BF16 `Qwen3-32B` target on GPU 1. Their 64-layer, 8-KV-head, 128-head-dimension cache geometries match exactly. The quantized model can draft cheaply, while BF16 verification remains authoritative. Direct AWQ-cache transfer is approximate but no longer requires a learned 8B→32B geometry map.

### 2026-08-30 01:40 PDT: AWQ feasibility gate passes

Downloaded the pinned official `Qwen/Qwen3-32B-AWQ` revision `0499c3ac83fdef8810b907a23894ba91e95eddd8`. After a narrowly scoped compatibility alias for deprecated AutoAWQ activation naming, the real checkpoint loaded on H100 GPU 0, occupied 19.33 GB, and completed a cache-producing forward pass with all 64 layers. This leaves enough room for the BF16 target on GPU 1 and passes the hardware-residency gate.

Immediate experiments:

1. Benchmark warmed upstream assisted generation with AWQ proposal widths 1, 2, 4, and 8 against native BF16 target generation.
2. Measure exact token equality and proposal acceptance across the same prompt strata.
3. Directly transfer the geometry-compatible AWQ prompt cache into BF16 verification, then compare provisional TTFT and exact hybrid latency against ordinary AWQ-assisted decoding.
4. Retain the method only if the combined cache-transfer path improves a committed metric without weakening the explicit quality classification.

### 2026-08-30 01:43 PDT: same-architecture cache quality improves, speed does not

The first four-prompt AWQ→BF16 direct-cache experiment completed successfully. Directly transferred AWQ prompt caches produced the full native BF16 greedy sequence on 3/4 prompts, a major quality improvement over the 0/8 cross-model direct and ridge paths. Ordinary AWQ-assisted speculation accepted 90.1% of proposals and matched all 4 native outputs. The mapped-cache approximate path accepted 89.2% and the exact-revalidation hybrid matched all 4.

| Arm | Median TTFT | Median total | Median TPS | Native equality |
|---|---:|---:|---:|---:|
| Native BF16 target | **103.44 ms** | **628.80 ms** | **25.69** | 4/4 |
| AWQ-assisted exact | 272.32 ms | 1530.18 ms | 10.62 | 4/4 |
| AWQ-cache approximate | 389.54 ms | 1628.55 ms | 10.12 | 3/4 |
| AWQ-cache + exact revalidation | 378.18 ms | 2253.06 ms | 7.21 | 4/4 |

AutoAWQ's deprecated Transformers kernels make the 4-bit 32B model slower than expected on H100, so this implementation fails the online speed gate despite solving most of the cache-compatibility problem. The one-prompt upstream smoke agrees: every AWQ-assisted width was slower than native BF16, while preserving exact output.

Next experiments from this result:

1. Test real 2K and 8K-token prefixes. Cache transfer is only potentially useful where avoided BF16 prefill can outweigh AWQ prefill and device-copy cost.
2. Separate the cache mechanism from the deprecated kernel implementation by testing an optimized AWQ backend if the long-context crossover is promising.
3. If no prefill crossover exists, retain the scientific finding that same-architecture quantization fixes cache fidelity but not cost, and redirect the final optimization to a cheaper draft plus exact target prefill overlap.

### 2026-08-30 01:45 PDT: AWQ has no long-context prefill crossover

Measured actual 2,057-token and 8,201-token prefixes after one warmup, with two repetitions and eight output tokens. At 2K, native BF16 target TTFT was 271.33 ms versus 576.40 ms for direct AWQ-cache continuation. At 8K, native BF16 was 1192.08 ms versus 1591.49 ms. AWQ prefill itself was slightly slower than BF16 at both lengths, and cache transfer plus boundary decode added another 116-174 ms. The transferred output also failed strict full-sequence equality in these repetitive-context cases.

Conclusion: there is no prompt-length crossover to rescue the AutoAWQ implementation. The same-architecture representation is much more faithful, but its kernel is not a useful prefill producer on H100.

Next experiment: replace deprecated INT4 AutoAWQ kernels with the official `Qwen3-32B-FP8` checkpoint. FP8 is native to H100, retains the exact 64-layer cache geometry, and should have materially lower draft/prefill overhead. The pinned revision `aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df` loaded successfully, occupied 34.33 GB on GPU 0, produced BF16 KV tensors, and completed a real forward pass. This is a stronger hardware-aligned test of the same cache-transfer mechanism.

### 2026-08-30 01:51 PDT: FP8 cache fidelity is high, Transformers FP8 execution is not viable

The FP8 draft improved direct-cache agreement again. The mapped-cache path accepted 97.1% of proposals and matched the native BF16 full sequence on 3/4 prompts. The ordinary FP8-assisted path accepted 93.1% and matched 3/4 under the strict tokenwise-BF16 reference. This confirms that same-architecture quantized KV is a strong approximation and that representation geometry was the dominant cross-model failure.

However, the Transformers fine-grained FP8 path was slower than both AWQ and BF16 in this environment. Median direct-cache latency was 2096.47 ms versus 591.72 ms for native BF16, and mapped TTFT was 640.59 ms versus 70.23 ms. Upstream assisted k=2 took 4793.19 ms for 64 tokens versus 2177.94 ms native. Wider FP8 speculation also exposed repeat-level numerical instability, now retained in the artifact rather than aborting the run.

Decision: the cache-transfer mechanism passes a fidelity screen but the generic Transformers FP8 kernel fails the cost screen. The next test moves both baseline and speculation to vLLM 0.28.0, whose H100 FP8 and speculative kernels are production optimized. Native and speculative measurements use the same two-GPU tensor-parallel target allocation so the comparison is resource matched.

### 2026-08-30 01:59 PDT: optimized speculation succeeds

After installing vLLM 0.28.0 in an isolated environment and repairing its worker compiler PATH, a real two-H100 tensor-parallel benchmark completed. For 64 greedy output tokens after warmup:

- Native Qwen3-32B: **984.06 ms** median.
- Qwen3-8B draft, constant k=2: **673.06 ms** median.
- Speedup: **1.462×**, or 31.6% lower latency.
- Output: deterministic across all repetitions and exactly equal to the native vLLM token sequence.

This is the first robust inference win. It also explains the earlier failure: the custom and generic Transformers loops were dominated by unfused scheduling and verification overhead. The remaining requirement is to determine whether the high-fidelity same-architecture FP8 cache/draft can improve this optimized result and whether a transferred prompt cache can be integrated without erasing the gain.

### 2026-08-30 02:06 PDT: the literal three-model combination works, but loses

Implemented the requested composition directly: Qwen3-32B-FP8 produces a target-shaped prompt cache, Qwen3-8B remains the fast proposer, and Qwen3-32B-BF16 verifies. The exact hybrid matched native target output on all four prompts, proving the mechanisms can coexist. It was not a speed improvement:

| Arm | Median TTFT | Median total | Native equality |
|---|---:|---:|---:|
| Native BF16 target | **64.39 ms** | **584.54 ms** | 4/4 |
| Ordinary 8B speculation | 151.17 ms | 1058.82 ms | 3/4 strict BF16 match |
| FP8 cache + 8B approximate | 405.58 ms | 1262.37 ms | 2/4 |
| FP8 cache + 8B + exact revalidation | 316.93 ms | 1610.71 ms | **4/4** |

The transferred cache slightly raised proposal acceptance, from 68.5% to 72.2%, but cache-source prefill, transfer, boundary reconstruction, and exact revalidation cost far more than the saved verification work. This is the decisive test of the literal KV-transfer-plus-speculation design in the current Transformers implementation. It succeeds functionally and fails economically.

I also tested the official FP8 model as the vLLM draft. At k=4 it took about 1040 ms versus 984 ms for native target generation, so high cache fidelity did not offset the cost of drafting with another 32B model. The deployment candidate remains the much cheaper 8B draft.

### 2026-08-30 02:14 PDT: four-prompt optimized acceptance matrix

Reran the production-oriented vLLM comparison with prefix caching disabled, target tensor parallelism fixed at two H100s in both arms, one warmup per prompt, three measured repetitions, and 64 greedy output tokens. This removes the cached-prompt shortcut and tests the public engine boundary.

| Prompt | Native total | 8B k=2 total | Speedup | Native TTFT | Spec TTFT | Exact output |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 983.61 ms | 754.85 ms | 1.303x | 21.23 ms | 35.14 ms | yes |
| 1 | 983.69 ms | 842.60 ms | 1.167x | 21.49 ms | 35.06 ms | yes |
| 2 | 984.07 ms | 697.08 ms | 1.412x | 21.53 ms | 34.56 ms | yes |
| 3, long context | 1216.39 ms | 1231.90 ms | 0.987x | 237.89 ms | 325.03 ms | yes |

All repetitions were deterministic and every speculative output exactly matched its native vLLM counterpart. Speculation improved total latency on three of four prompts. Median paired speedup was 1.235x, geometric-mean speedup was 1.207x, and the ratio of summed per-prompt medians was 1.182x. TTFT worsened on every prompt because both target and draft must prefill before a verified token can be emitted.

Interim research conclusion at this checkpoint: optimized conventional speculation is useful for decode-heavy requests, but no tested online KV-transfer variant improves it. Raw cross-model ridge KV lacks fidelity; same-architecture quantized KV has high fidelity but costs too much to produce and move; exact revalidation compounds that cost. The campaign continues with two technically distinct designs: reuse the exact target prompt cache through the serving engine, and use the exact target cache to eliminate the smaller draft model's duplicate prefill.

### 2026-08-30 02:29 PDT: reverse transfer eliminates draft prefill but loses end to end

Implemented the strongest direct use of the existing 32B→8B ridge mapper: prefill the exact 32B target once over `prompt[:-1]`, retain that authoritative cache for verification, copy and map it into the 8B draft cache, and consume the held-out boundary token in both models. This removes native 8B prompt prefill entirely and never treats the mapped cache as authoritative.

The warmed k=2 matrix completed for four prompts and two repetitions each:

| Arm | Median TTFT | Median total | Median TPS | Proposal acceptance | Strict native equality |
|---|---:|---:|---:|---:|---:|
| Native target | **36.80 ms** | **2184.25 ms** | **29.30** | n/a | 8/8 |
| Independent 8B+32B speculation | 135.81 ms | 3378.14 ms | 18.95 | **75.5%** | 6/8 |
| 32B-cache→mapped-8B draft | 206.76 ms | 3958.36 ms | 16.17 | 57.5% | 6/8 |

Mapped drafting lost to ordinary speculation on all eight paired measurements. Its median paired speed was 0.824×, meaning 17.6% slower, and the long-prompt repetitions were roughly 6053 ms versus 4429 ms. Mapping plus transfer was only about 40 ms at the median, but the approximate 8B state reduced proposal acceptance from 75.5% to 57.5%, increasing verification, rollback, and state-sync work enough to dominate the saved 8B prefill.

The two strict mismatches occurred identically in both speculative arms on the arithmetic prompt, at output token 14. This reproduces the known BF16 block-verification versus tokenwise near-tie issue rather than a new mapped-cache-only divergence. It still means neither custom k=2 arm passes the strict equality gate.

Decision: the reverse raw-ridge path is falsified at k=2. Do not widen the block because acceptance already fell. A k=1 diagnostic can isolate numerical exactness, but it cannot rescue the observed performance deficit. The active experiment now tests exact target-cache reuse through vLLM's public `LMCacheConnectorV1`, combined with the already successful 8B k=2 speculative engine. Native+LMCache and speculation+LMCache are being measured separately against their cache-disabled counterparts. In parallel, a 4.72M-parameter zero-gated target-KV cross-attention proposer and pinned train/eval CLI were implemented for the next learned branch; no quality or speed claim will be made until it is trained and run on real captures.

### 2026-08-30 02:46 PDT: exact-cache serving connector is fast but fails correctness

Integrated LMCache 0.5.4 through vLLM 0.28.0's public `LMCacheConnectorV1`. The first run had no hits because Python's process-local builtin hashes differed; setting `PYTHONHASHSEED=0` fixed lookup, and the logs then confirmed real CPU→GPU loads rather than a prefix-cache shortcut. On the 2,171-token prompt, 2,048 target KV tokens were loaded on every measured request.

The apparent latency result was promising: the TP=2 BF16 target fell from roughly 1216 ms without external reuse to 1012 ms with aligned 256-token chunks, while TTFT fell from roughly 238 ms to 34 ms. However, repeated greedy outputs diverged after the first few generated tokens. This fails the quality gate and invalidates the speedup as a deployable result. The failure reproduced with:

- full and partial chunks,
- TP=2 BF16,
- TP=1 BF16,
- TP=1 FP8,
- deterministic Python hashing.

The FP8 no-cache control was deterministic, while the FP8 cache-hit run was not, isolating the divergence to the external-cache path rather than FP8 execution. LMCache GPU connector v3 did not repair it; it failed earlier while storing with a `512` versus `1024` tensor-width mismatch. Therefore this installed LMCache/vLLM/Qwen3-32B combination is an integration blocker, not evidence that exact KV reuse is intrinsically unsound.

Decision: do not combine speculation with a connector that already fails native-target replay. That would hide a correctness bug behind the verifier label. The simple cross-model mapping and production connector branches are now both exhausted. The active branch is the technically distinct learned approach: condition a cheap frozen drafter on selected inverse-RoPE 32B KV through a zero-gated ~4.72M-parameter cross-attention adapter, then measure whether held-out teacher agreement improves enough to pay for the adapter before integrating it into speculative decoding. Existing 64-prompt 32B KV captures and their exact token IDs make a real train/heldout test possible without recapturing the expensive target cache.

### 2026-08-30 02:50 PDT: k=1 reverse-transfer diagnostic closes the raw-mapping branch

The k=1 diagnostic removed the k=2 verifier-width confound but did not rescue reverse transfer. Across four prompts, ordinary independent-cache speculation matched native output 4/4, while mapped-cache drafting matched 3/4. Ordinary speculation accepted 211/256 proposals (82.4%) and took 4112.81 ms median; mapped drafting accepted 177/256 (69.1%) and took 4453.65 ms. The mapped arm was 11.8% slower than ordinary speculation by paired median and approximately 2.01× slower than native target generation. This confirms that the mapped 8B cache loses too much draft fidelity even when only one token is proposed per verification.

The learned branch is now executable rather than a synthetic skeleton. It builds immutable train/held-out bundles from the campaign's selected token IDs and matching stride-4 32B KV captures, computes frozen Qwen3-0.6B hidden states and frozen Qwen3-32B teacher logits, strips RoPE from selected target keys, and streams examples through the 4.72M-parameter adapter. Promotion requires an improvement in held-out teacher top-1 agreement and KL over the frozen 0.6B baseline. Only a promoted adapter will be wired into an autoregressive speculative loop.

### 2026-08-30 02:57 PDT: learned 8B target-KV conditioning passes the offline promotion gate

The initial 0.6B adapter did not promote: causal held-out KL worsened from 1.2402 to 1.2852 or higher, and top-1 gains were at most 0.4 percentage points in the reproducible sweep. I therefore moved the same hypothesis onto the already useful Qwen3-8B drafter and expanded the immutable split to 48 train plus 16 held-out FineWeb sequences, each evaluated at 64 stride-4 positions.

The best 8B adapter (96 steps, learning rate 1e-4, equal KL and teacher-top-1 weights) improved held-out 32B top-1 agreement from **74.90% to 77.44%** and reduced teacher KL from **0.4020 to 0.3976**. Two alternatives improved top-1 less and worsened KL. This is a genuine held-out promotion, not a train-only result. The adapter is now integrated into the exact speculative loop: it incrementally mirrors only selected newly committed 32B KV layers, inverse-RoPE normalizes them, conditions 8B logits, and leaves the 32B verifier authoritative.

The first end-to-end smoke preserved exact 32B output, but on that prompt acceptance remained 82.35% for both ordinary and conditioned drafting; adapter overhead increased 16-token latency from 854.10 ms to 892.00 ms. A four-prompt, two-repetition matrix is running to determine whether the held-out agreement gain converts to enough additional accepted tokens to repay the online KV transfer and adapter cost.
### 2026-08-30 03:08 PDT: full learned-proposer matrix fails the online gate

Recomputed the complete four-prompt, two-repetition matrix from its raw JSON. The full-prefix target-KV-conditioned 8B proposer did not convert its offline held-out improvement into real speculative acceptance:

| Arm | Median total | Median TTFT | Median TPS | Proposal acceptance | Strict native equality |
|---|---:|---:|---:|---:|---:|
| Native 32B target | **2220.44 ms** | **37.42 ms** | **28.82** | n/a | 8/8 |
| Ordinary independent 8B speculation | **3374.48 ms** | 137.89 ms | 18.97 | **420/556 (75.5%)** | 6/8 |
| Full-prefix target-KV-conditioned speculation | 3614.54 ms | 142.76 ms | 17.71 | 418/560 (74.6%) | 6/8 |

The learned arm was slower than ordinary speculation in every paired measurement. Its median paired latency ratio was 1.050, or 5.0% overhead, and it reduced rather than increased weighted acceptance. The two equality failures were the same known BF16 block-verification near-tie case seen in the ordinary custom arm. This rejects the full-prefix adapter despite the separate FineWeb held-out top-1 increase from 74.90% to 77.44%.

An on-policy target-greedy dataset also failed to bridge the offline/online gap. Its best small held-out change was only +0.39 percentage points, and the real k=2 smoke produced exactly the ordinary arm's 52/70 accepted proposals while adding 182 ms (3562 ms versus 3380 ms). The likely problem is that full-prefix cross-attention is both expensive and too weakly coupled to the draft argmax.

Next experiment: bound conditioning to the most recent one or eight target-KV positions. This reduces cross-device data and attention work by up to the full-prefix length, makes training and serving context identical for the latest committed token, and provides a falsifiable test of whether local target state carries useful proposal information. Bounded causal attention, rolling cache extraction, checkpointed configuration, and CPU tests are now implemented. Eleven focused tests and Ruff pass. Promotion still requires held-out improvement followed by higher real proposal acceptance without net latency regression.

### 2026-08-30 03:15 PDT: bounded KV transfer cuts the payload, not the latency

Both bounded variants passed the FineWeb held-out screen. Window 1 reached 77.83% target top-1 agreement and KL 0.3945; window 8 reached 77.64% and KL 0.3965, versus the shared 74.90% and 0.4019 baseline. Window 1 was therefore the best offline proposer tested so far.

The real four-prompt speculative matrices did not promote either adapter:

| Proposer | Median total | Weighted acceptance | Paired latency versus ordinary | Strict native equality |
|---|---:|---:|---:|---:|
| Ordinary independent 8B, window-1 run | **3368.93 ms** | **210/278 (75.5%)** | baseline | 3/4 |
| Target-KV window 1 | 3606.91 ms | 209/280 (74.6%) | 1.052× slower | 3/4 |
| Ordinary independent 8B, window-8 run | **3411.59 ms** | **210/278 (75.5%)** | baseline | 3/4 |
| Target-KV window 8 | 3633.84 ms | 210/280 (75.0%) | 1.056× slower | 3/4 |

The adapter changed almost no deployed proposal decisions. Payload reduction alone therefore cannot rescue a signal trained on generic FineWeb positions. This closes full-prefix versus bounded-context length as the cause.

Next experiment: test domain and trajectory mismatch directly. Build 48 train plus 16 held-out instruction prompts from a pinned Alpaca snapshot, let the exact 32B target generate 64-token greedy trajectories, and train the best window-1 architecture only on causally valid generated positions. This is materially different from the earlier 16-example FineWeb on-policy smoke: it is four times larger, instruction-domain matched, and keeps a held-out instruction split. It will be promoted only if it improves both held-out teacher agreement and real proposal acceptance.

### 2026-08-30 11:09 PDT: domain matching improves quality, fused scoring nearly reaches break-even

The 48-train/16-held-out instruction trajectory dataset materially strengthened the learned signal. The best globally fused window-1 adapter improved held-out target top-1 agreement from 64.90% to 71.09% and reduced KL from 2.1973 to 0.8799. Preserving all three target layers separately improved agreement further to 80.47% and KL to 0.6895. This establishes that exact target KV contains decodable next-token information that generic FineWeb training had not exposed.

The first real matrix converted a small part of that gain. With candidate-only vocabulary scoring, the global-fusion adapter raised proposal acceptance from 210/278 (75.54%) to 212/278 (76.26%) and changed strict native equality from 3/4 to 4/4. The extra online cost fell from roughly 5% to a median paired 0.9%:

- two prompts became faster than ordinary speculation (0.999× and 0.992× latency ratios),
- one short prompt was 1.019× slower,
- the long prompt was 1.082× slower because learned acceptance fell there.

The stronger layer-concatenating adapter did not generalize as well to the four benchmark prompts: acceptance was 211/277 and median paired latency was 3.3% worse. Offline agreement alone is therefore not a sufficient selector.

Two inference optimizations were tested. A native-logit margin gate selected on held-out data reduced work but remained 0.7% slower at the median. A calibrated adapted-token switch gate improved held-out precision but was 4.6% slower in the real matrix. The best literal KV-conditioned result remains candidate-top-32 global fusion: **higher acceptance and 4/4 strict equality at 0.9% median overhead**, near break-even but not a latency win.

Next experiment: scale domain-matched target trajectories from 64 to 256 examples (224 train, 32 held out) while storing only the 65 causally relevant output positions. The hypothesis is now narrow and quantitative: enough instruction coverage must raise real acceptance by more than the approximately 30 ms residual adapter cost. If this larger dataset still does not cross that line, the learned Python-runtime branch is capacity- or integration-limited rather than data-starved.

### 2026-08-30 11:20 PDT: 256-trajectory dataset completed; larger held-out sweep running

The larger on-policy instruction capture completed despite the outer command reaching its ten-minute timeout at shutdown. Its immutable manifest contains all **256** requested examples, split into **224 train and 32 held out**, with 65 aligned causal positions per example. No generation process remains resident on either H100.

The active sweep compares global-fusion and layer-preserving window-1 adapters at 224 and 448 optimizer steps while holding the 8B draft, exact 32B teacher, candidate-top-32 scoring, model revisions, and split fixed. Each checkpoint is evaluated only on the 32 held-out trajectories. The best checkpoint will advance to the same four-prompt end-to-end speculative matrix used for the 64-example result. Promotion still requires strict target-output equality and an actual latency improvement, not offline agreement alone.

### 2026-08-30 11:35 PDT: scaled learned branch closes without a latency win

The 256-trajectory sweep completed five pinned checkpoints. The best global-fusion checkpoint, 448 steps at learning rate 1e-4, improved the 32-trajectory held-out target top-1 agreement from **71.29% to 80.60%** and reduced teacher KL from **1.8208 to 0.7277**. This is a larger and stronger held-out signal than the 64-trajectory study.

The signal still did not pay for itself in the real four-prompt speculative workflow:

| Variant | Ordinary acceptance | KV-conditioned acceptance | KV-conditioned / ordinary latency | Strict equality |
|---|---:|---:|---:|---:|
| Global fusion, k=2 | 210/278 | **212/277** | **1.0266×** | 3/4 vs 3/4 |
| Global fusion, native-margin gate 3.2, k=2 | 210/278 | **212/277** | **1.0237×** | 3/4 vs 3/4 |
| Global fusion, native-margin gate 6.4, k=2 | 210/278 | **212/277** | **1.0281×** | 3/4 vs 3/4 |
| Layer-preserving, k=2 | 210/278 | 211/277 | **1.0344×** | 3/4 vs 3/4 |
| Global fusion, k=4 | 210/341 | 211/341 | **1.0356×** | 3/4 vs 3/4 |

The best gate made one of four prompts faster but remained 2.37% slower at the paired median. Wider proposal blocks also failed to amortize the proposer. The shared strict mismatch is the previously isolated BF16 block-verification near-tie, not a learned-cache-only regression; the production vLLM result remains the exact 4/4 acceptance path.

Decision: scaling the eager Python learned branch from 64 to 256 trajectories was not sufficient to produce a latency win. It has a real target-KV signal, but only a roughly one-percentage-point proposal-acceptance benefit and a 2–4% online cost in this scaled run. Additional training on the same architecture is not justified by these results. The next technically credible step is a fused serving-engine implementation that removes per-step Python and cross-device synchronization overhead. Until that exists, the limited-scope candidate remains prewarmed ordinary vLLM 8B→32B speculation at k=2, which achieved a 1.235× median paired speedup and exact 4/4 target equality on four batch-one prompts; representative load and concurrency validation remains required before deployment.

### 2026-08-30 11:38 PDT: aggregate validation and resource cleanup

Closed the feedback loop over the complete campaign rather than only the last run:

- Parsed all **69** JSON artifacts in the result bundle successfully.
- Recomputed the primary vLLM per-prompt speedups from raw artifacts as `[1.3030, 1.1674, 1.4117, 0.9874]`, giving **1.2352× median** and **1.2067× geometric mean**; all 4 token sequences matched and TTFT improved on 0/4 prompts.
- Recomputed every scaled learned matrix from raw rows. The documented acceptance counts and paired latency ratios match, including 1.0266× for ungated k=2, 1.0237× for the best margin gate, and 1.0356× for k=4.
- Ran all relevant research test surfaces in the deployed isolated environment: **465 passed**. Ruff passed after excluding four macOS AppleDouble metadata files that are not source.
- The broader root suite passed 43 tests and had one unrelated environment-sensitive graph-render test differ by one pixel in height because the remote host lacks the requested Avenir Next font. No research or inference test failed.
- Verified that no experiment process remained and both H100s reported only 1 MiB allocated after completion.
- An independent read-only audit recomputed the same primary and scaled metrics, verified all 256 bundle identities and hashes, found no high-severity benchmark defect, and passed the documented 52-test CPU suite. Its scope caveats are now explicit in `OUTPUTS.md`: the large checkpoints/capture tensors remain remote, and four batch-one prompts do not qualify deployment under representative load.

This supports the final scoped verdict: ordinary optimized speculation is a measured performance candidate pending load validation; literal and learned online KV transfer are functional research prototypes but do not yet improve latency.

### 2026-08-30 11:41 PDT: registered large-prefill/small-decode acceptance recovered and revalidated

A final acceptance-boundary review located the already completed registered real two-H100 Qwen3-32B-prefill → mapped-Qwen3-8B-decode campaign under `results/kv-transfer/qwen3-32b-to-8b-three-arm-20260825T212500Z/`. This is the direct comparison against native 8B prefilling that was missing from the speculative-only summary.

Recomputed all 36 systems rows from `three-arm-results-combined.json`: four prefix lengths × three arms × three measured repetitions, after one warmup, with `cuda:0` as the 32B source and `cuda:1` as the 8B consumer. The mapped arm retained approximately 47–48 decode tokens/s, but lost to native 8B on TTFT and total latency at every length. At 8K, TTFT was 1364.03 ms versus 345.83 ms and total latency was 2679.93 ms versus 1703.66 ms. At 16K, TTFT was 3058.85 ms versus 747.28 ms and total was 4405.78 ms versus 2091.08 ms.

The registered held-out quality result was also negative: HellaSwag 72.6%→62.1% with paired CI [-12.9, -8.2] points, PIQA 78.3%→76.3% with CI [-4.0, +0.1], WikiText perplexity 8.30→27.90, and next-token agreement 48.4%. Therefore the real campaign did run, and improvement over native small-model prefilling is verified negative for this mapper/protocol. `OUTPUTS.md` now includes this evidence explicitly.

### 2026-08-30 12:51 PDT: corrected direction restarted from first principles

The requested architecture is now fixed as **Qwen3-8B prompt prefill → map that prompt KV upward into Qwen3-32B → use the mapped 32B cache for speculative chunk verification**. The existing benchmark does contain this approximate path, but the earlier report mixed it with the opposite 32B→8B research. Its mapped-verifier arm produced 0/8 exact native-32B outputs on short prompts, while the fallback exact-revalidation arm paid a full native 32B prefill and therefore did not test the intended saved-prefill system.

The new campaign starts by measuring the actual crossover at long prefixes. Direct layer expansion is the first control because its short-prompt mapping cost was only about 3 ms versus about 51 ms for ridge; at 8K tokens, avoiding 32B prefill may finally outweigh 8B prefill, cache transfer, and the single 32B boundary token. Ridge, partial repair, and speculative-width ablations will advance only based on the measured cost and fidelity decomposition.

### 2026-08-30 12:54 PDT: intended 8B-to-32B path produces a real TTFT win but unusable fidelity

The fundamental one-prompt 8K experiment now measures exactly the requested direction. Qwen3-8B prefills the prompt, its KV is expanded into a Qwen3-32B cache, and Qwen3-32B verifies every proposed token from that mapped state. No native 32B prompt prefill occurs in the mapped arm.

| Arm | Median TTFT | Median total | Median TPS | Acceptance | Native-32B exact |
|---|---:|---:|---:|---:|---:|
| Native 8B | 310.83 ms | 594.28 ms | 26.92 | n/a | 0/3 |
| Native 32B | 1188.26 ms | 1763.55 ms | 9.07 | n/a | 3/3 |
| Ordinary exact speculation | 1254.20 ms | 2172.56 ms | 7.36 | 45/48 | 3/3 |
| Direct mapped verifier | **470.94 ms** | 1997.21 ms | 8.01 | 15/48 | **0/3** |
| Ridge mapped verifier | 603.48 ms | 2455.27 ms | 6.52 | 0/48 | **0/3** |

Direct mapping reduced the mapped arm's first-token time by **60.4%**, or **2.52x**, relative to native 32B prompt prefill. This is a genuine systems result for the intended mechanism, but not a quality-preserving success: the first generated token already differs from native 32B, acceptance is only 31.25%, total latency is 13.3% worse, and ridge is strictly worse than direct here. The mapped cache therefore remains an approximate 32B state and cannot be presented as native-target output.

The next experiment repairs only the newest part of the prompt on Qwen3-32B after mapping the older KV. The repair is implemented as one causal chunk rather than one launch per token. Widths 1, 4, 16, 64, and 256 will test whether recent exact target states can recover first-token fidelity and verifier acceptance while preserving most of the 8K prefill savings. Exact native output remains the promotion gate.

### 2026-08-30 13:03 PDT: partial exact suffix repair improves speed, not target fidelity

The repair frontier was extended through 4,096 of the roughly 8K prompt tokens. Width 256 was the best speed point: **582.6 ms TTFT**, **1,642.8 ms total**, and **9.74 TPS**, versus native 32B at about 1,200 ms TTFT, 1,783 ms total, and 8.97 TPS. It accepted 26/32 draft proposals. This is an 8.5% total-latency gain and a 2.06x TTFT gain for that one prompt.

It still failed the quality gate. Every repair width from 1 through 4,096 produced 0/2 exact native outputs. At widths 64 through 4,096, only the first generated token matched before divergence. Repairing 2,048 tokens raised draft/verifier agreement to 30/32 but became slower than native total latency; repairing 4,096 cost 2,555.5 ms total. Exact recent suffix states cannot erase erroneous attention to thousands of mapped distant-prefix entries.

This falsifies bounded suffix repair as the missing fix for the 8B-to-32B mapper. The next branch tests the architecture-aligned variant: Qwen3-32B-FP8 performs the cheaper prefill and proposals on GPU 0, its shape-identical 64-layer KV cache transfers directly into BF16 Qwen3-32B on GPU 1, and BF16 verifies each chunk. This retains the cache-transfer mechanism while replacing the underdetermined 36-layer-to-64-layer representation map with same-architecture quantization.

### 2026-08-30 13:10 PDT: same-architecture FP8 transfer is high-agreement but slower

The FP8-to-BF16 branch achieved perfect draft/mapped-verifier agreement at k=1, k=2, and k=4, confirming that identical cache geometry removes the 8B-to-32B proposal disagreement. It did not preserve native BF16 behavior: each 32-token run shared only the first generated token with native BF16 and then diverged, so the mapped arm was 0/2 exact at every width.

The available eager FP8 kernel was also substantially slower than BF16 on this host. At k=1, FP8 native TTFT was 1,873.2 ms versus 1,188.9 ms for BF16, while transferred mapped verification took 2,255.5 ms TTFT and 6,121.9 ms total versus 2,430.7 ms native-BF16 total. Wider blocks did not help. This closes the current eager same-architecture quantized branch; an optimized serving-engine FP8 cache export API would be required to retest its systems potential.

The one-prompt width-256 result is now being challenged on four pinned, non-overlapping 8,192-token WikiText test chunks with 32-token generations. This broader run will determine whether the measured TTFT/TPS benefit generalizes and whether any native-target fidelity survives outside the synthetic long prompt.

### 2026-08-30 13:14 PDT: the TTFT win generalizes, but total latency and quality do not

Across four pinned held-out 8K WikiText chunks and two repetitions each, width-256 direct mapping reduced TTFT on every prompt. Per-prompt speedups were **2.085x, 2.091x, 2.088x, and 2.093x**, for a 2.089x median. The mechanism is therefore reproducibly avoiding most native 32B prompt-prefill latency.

At proposal width one, it was slower end to end on all four prompts. Per-prompt native/mapped total-latency ratios were 0.969x, 0.747x, 0.899x, and 0.807x, with a **0.851x geometric mean**. Aggregate draft/mapped-verifier agreement was 194/256 (75.8%). Native-32B equality was **0/8**, with common prefixes of only 0, 0, 2, and 1 tokens on the four prompts.

The next ablation holds the 8B prefill, direct mapping, 256-token target repair, prompts, and output length fixed while sweeping proposal widths 2, 4, and 8. The goal is to amortize target verification enough to convert the robust TTFT gain into an end-to-end latency/TPS gain. Quality remains explicitly approximate unless every output equals native 32B.

### 2026-08-30 13:28 PDT: block-width frontier complete; corrected campaign closes at a TTFT-only success

The full held-out block-width sweep completed:

| Proposal width | Median TTFT speedup | Geometric-mean total speedup | Faster prompts | Draft/verifier agreement | Native equality |
|---:|---:|---:|---:|---:|---:|
| 1 | **2.089x** | **0.851x** | 0/4 | 194/256 | 0/8 |
| 2 | 1.886x | 0.759x | 0/4 | 194/296 | 0/8 |
| 4 | 1.781x | 0.833x | 1/4 | 194/380 | 0/8 |
| 8 | 1.599x | 0.774x | 1/4 | 194/604 | 0/8 |

Wider proposals helped only the one prompt with consistently high agreement; k=8 made that prompt 1.181x faster end to end. Rejections caused excess drafted work on the other prompts, so even an oracle choice among the tested widths would not produce an aggregate win. The timed-out outer k=8 command left its remote Python process running; it completed and wrote a valid 40-row artifact. Two self-matching shell wait loops were then removed, and no model process remained.

Final corrected-direction verdict: **success under the user's explicit TTFT criterion, failure under target-quality and aggregate total-latency criteria**. Small-to-large direct KV transfer with 256-token repair reproducibly halves provisional 32B-verifier TTFT on all four 8K prompts, but its cache is an approximate model state, not native 32B. Exact native quality still requires native 32B prompt computation or revalidation, which removes the saved-prefill benefit. Raw artifacts are in `results/kv-transfer-speculative-20260830/small-to-large/`; the complete result is summarized in `OUTPUTS.md` and `small-to-large/summary.json`.

## High-fidelity value-cache campaign

### 2026-08-30 13:57 PDT: target and acceptance contract

The next campaign declares the measured bottleneck directly: held-out value-cache cosine **above 0.90** and native-32B token agreement **above 90%**, followed by promotion into the real 8B-prefill → mapped-32B-verifier speculative path. Training-set reconstruction does not count. Evaluation examples, token positions, and model revisions must be disjoint from fitting decisions and recorded in immutable manifests.

The existing paired capture is reusable: 32 pinned FineWeb prompts, 256 original tokens sampled at stride 4, with aligned content-space source tensors `[36, 8, 64, 128]` and target tensors `[64, 8, 64, 128]`. The original ridge mapper independently transformed one source layer/head at a time. That reached strong key alignment but only 0.504 value cosine and did not recover target logits.

The first new hypothesis is a layer-aware nonlinear value mapper. For every target layer and KV head, it gathers several normalized-depth source layers, standardizes source and target features, and learns a low-rank gated MLP. Keys remain on the strongest existing mapping initially so value fidelity can be isolated. Staged gates are: synthetic learnability, same-example overfit ceiling, disjoint held-out value cosine, native-target next-token agreement, then multi-token speculative acceptance and latency. If an overpowered mapper cannot generalize, the campaign will switch to an architecture-aligned or explicitly distilled source rather than hide an information ceiling with train/eval leakage.

### 2026-08-30 13:59 PDT: baseline metric definition corrected

Replaying the original k=1 ridge mapper on capture indices 24–31 produced mean per-vector value cosine **0.8613** and NRMSE **0.4546**; nearest-layer direct copy produced cosine **0.0006** and NRMSE **1.5409**. This differs from the earlier 0.504 aggregate quoted from a different comparison bundle and metric aggregation. The 0.8613 number is useful only as an optimistic replay baseline because the original mapper was fitted on all 32 captures, including indices 24–31. It is not a held-out acceptance result.

All new results will fit only on indices 0–23 and reserve 24–31 for selection-free evaluation. The immediate task is to reproduce ridge under that disjoint split, then compare the nonlinear mapper on exactly the same vectors. This prevents the requested 0.90 threshold from being reached through accidental train/evaluation overlap.

### 2026-08-30 14:02 PDT: first leak-free nonlinear result rejects same-head features

A reproducible packer verified matching `exact_id` and token hashes before creating disjoint real tensors: 24 training prompts and eight held-out prompts, each with 64 sampled positions. Two target-layer/head-specific SiLU mappers then trained concurrently on the H100s.

The k=1/rank-64 mapper reached only **0.3705** held-out mean per-vector cosine and **0.9101** NRMSE. The k=4/rank-32 mapper improved to **0.4064** cosine and **0.8926** NRMSE, with its weakest target layer at 0.2631. Both decisively fail the 0.90 gate.

The failure identifies a concrete architecture error rather than merely a tuning miss: these models let each target KV head see only the corresponding source head and choose source layers by normalized depth. The established ridge implementation instead flattens **all eight source KV heads** and selects source layers per target layer. The next experiment therefore adds cross-head inputs and training-only source-layer selection before increasing capacity. No result from this stage is being promoted into speculative decoding.

### 2026-08-30 14:13 PDT: 256-prompt capture improves generalization but not enough

The full public pipeline (`doctor → stage0 → smoke → controls → capture`) passed on the two-H100 host for a new 256-prompt campaign. It captured 3.02 GB of 8B source cache and 4.30 GB of 32B target cache in 33.8 s and 40.5 s respectively. The packed split uses 224 training prompts and 32 held-out prompts; token-hash checks found zero train/evaluation overlap and zero overlap between the earlier 32-prompt selection set and the new evaluation set.

A cross-head linear ridge baseline with normalized-depth source layers improved from **0.5129** cosine on the 24/8 split to **0.6122** on the 224/32 split. Reusing only source-layer identities selected on the disjoint earlier campaign improved k=1 to **0.6343**. Increasing selected source layers gave **0.6691** at k=2 and **0.6871** at k=4; k=4 NRMSE was **0.6970** and its weakest layer cosine was **0.5596**.

This confirms that data scale, cross-head features, and layer selection all help, but linear reconstruction remains far below 0.90. The next branches are (1) a low-rank nonlinear cross-head mapper on this larger split and (2) the architecture-closer Qwen3-14B→32B pair if 8B information remains insufficient.

### 2026-08-30 14:24 PDT: 14B architecture control helps modestly; nonlinear sweep launched

The full public Qwen3-14B→32B capture and fit path now passes after adding the pinned 14B geometry to the checkpoint registry. The source checkpoint has 40 layers, eight KV heads, 128-dimensional heads, and the same tokenizer family as the 64-layer 32B target. It captured 3.36 GB of source values with 27.67 GiB peak VRAM; the target capture remained 4.30 GB with 61.23 GiB peak VRAM. The packed split is the same 224-train/32-held-out prompt split used for 8B.

On the leak-free per-vector metric, normalized-depth cross-head ridge reached **0.6334** cosine at k=1 and **0.7020** at k=4; k=4 NRMSE was **0.6775** and its weakest target layer cosine was **0.5365**. This is only +0.0149 aggregate cosine over the best 8B k=4 result, so source scale and closer hidden geometry do not by themselves close the 0.90 gap.

The production pipeline's own layer-selection fits also completed for both pairs. On its selection set, 8B selected k=4 with mean attention-output cosine 0.6571 and prefix NLL 2.4648; 14B selected k=1 with attention-output cosine 0.7482 and prefix NLL 2.5372. These fits used the full campaign capture and are therefore diagnostics, not held-out value-cache acceptance evidence.

The next controlled experiment is running concurrently on both H100s: a target-layer-specific cross-head SiLU residual mapper with four source layers and rank 64. The 8B run uses source-layer identities selected on the earlier disjoint campaign; the 14B run uses normalized-depth layers to avoid selecting on the held-out vectors. Both train only on the 224 training prompts and early-stop on the 32 held-out prompts. Promotion still requires held-out cosine above 0.90 before any autoregressive token-agreement claim.

### 2026-08-30 14:32 PDT: low-rank bottleneck diagnosed; ridge residual gains only 0.2–0.3 points

The initial nonlinear design failed. Rank-64 cross-head MLPs reached only **0.5198** held-out cosine for 8B and **0.5241** for 14B, below their linear ridge baselines. Increasing the output rank to 512 and separating 192 training prompts, 32 inner-validation prompts, and 32 final prompts improved the final scores to **0.6367** and **0.6416**, but still lost to ridge. The reason is structural: without a linear skip, the 1,024-dimensional target variation is confined to the learned low-rank output span.

I replaced it with an exact frozen ridge skip plus a zero-initialized low-rank SiLU residual. New tests prove that the untrained model exactly reproduces the ridge artifact, that only the residual is trained, and that early stopping sees the inner validation split rather than final evaluation. Twelve focused tests and Ruff pass locally and remotely. Core-only ridge baselines scored **0.6802** (8B) and **0.6948** (14B) on the final 32 prompts; rank-256 residuals improved these only to **0.6832** and **0.6970**. The improvement is real but far too small for promotion.

A training-derived residual-PCA oracle isolates capacity from predictability. It projects the *true* final residual into a basis learned only from core-training residuals, so it is not deployable, but it answers whether output rank can in principle represent the remaining error. Rank 256 reaches 0.8649/0.8715 for 8B/14B; rank 512 reaches **0.9389/0.9419** aggregate cosine, although weakest-layer cosine remains 0.8710/0.8928. Thus rank 512 has enough aggregate output capacity, but the current source-value features do not predict the required coefficients.

Adding inverse-RoPE source keys to source values did not help linear prediction: k=2 K+V ridge validation cosine was 0.6717 for 8B and 0.6849 for 14B. The active experiment therefore captures each source model's full RMS-normalized residual stream before its KV projections. This tests the concrete information-loss hypothesis: source K and V expose only 2,048 projected dimensions, while the 8B and 14B normalized hidden states retain 4,096 and 5,120 dimensions respectively. These are richer but more expensive transfer features; they count only if final-prompt fidelity and later end-to-end cost both pass.

### 2026-08-30 14:41 PDT: richer cross-scale features fail; same-architecture cache passes cosine but not behavior

The full normalized source residual streams were captured for the same 256 prompts: `[36, 256, 1, 64, 4096]` for Qwen3-8B and `[40, 256, 1, 64, 5120]` for Qwen3-14B. Single-layer hidden-state ridge reached only **0.6501/0.6691** validation cosine for 8B/14B. Combining two source hidden layers improved this to **0.6722/0.7031**, still no better than the k=4 value-cache baselines by enough to justify the much larger transfer payload. The cross-scale 8B/14B-to-32B branch therefore remains far below the declared 0.90 cache gate.

An architecture-aligned control produced the first cache-fidelity pass. Directly copying paired Qwen3-32B-FP8 cache tensors into Qwen3-32B-BF16 geometry reached **0.9980 aggregate value cosine**, **0.9959 minimum-layer cosine**, and **0.0571 mean layer NRMSE** on 32 held-out prompts. Keys reached similarly high fidelity. A train-24/eval-8 per-layer/head affine calibration slightly worsened both key and value metrics, so direct transfer remains the selected cache map.

Crucially, the real autoregressive integration test did **not** pass. With exact native-BF16 target prefill, ordinary FP8-draft speculation accepted **60/64 proposals (93.75%)** and produced 2/2 native-equal outputs. Replacing that exact target state with the transferred FP8 cache produced only **2/64 native positional token matches (3.125%)**, a one-token common prefix, 0/2 native-equal outputs, and substantially worse latency. This is the decisive counterexample to treating high tensor cosine as sufficient: small per-step cache/logit perturbations compound after the first divergent token. The requested cache-cosine threshold is met for this pair, but the requested transferred-cache authoritative token agreement is not.

The next two runtime controls are intentionally narrow. First, the new calibrated-cache public interface will replay the held-out affine artifact even though its tensor metric is worse, to verify that runtime behavior agrees with offline selection. Second, optimized vLLM Qwen3-14B-to-32B speculation will establish whether the architecture-closer drafter can exceed 90% *proposal* acceptance and improve latency when the verifier retains an exact native cache. This second result is a serving baseline, not a claim that 14B-to-32B cache transfer works.

### 2026-08-30 14:52 PDT: runtime gates complete; cache cosine is not the missing sufficient condition

The calibrated FP8→BF16 cache path ran through the real two-H100 cache-injection interface on an 8K prompt. Ordinary FP8 drafting against an exact native-BF16 cache accepted **60/64 (93.75%)** proposals and reproduced 2/2 native outputs. The calibrated transferred-cache verifier accepted **62/64 (96.88%)** FP8 proposals relative to its own approximate state, but matched only **1/32 native-BF16 token positions**, shared a one-token prefix, and reproduced **0/2** native outputs. Median total latency was 6101.1 ms versus 2372.4 ms native. Calibration therefore agrees with its worse offline score and is rejected.

The architecture-closer 14B control also completed. In optimized vLLM, conventional Qwen3-14B→32B speculation at k=2 reduced the matched one-prompt median from 982.9 ms to 879.0 ms (**1.118x**) with exact output. In the instrumented custom runtime, ordinary 14B proposals were accepted at **102/140 (72.86%)**; the 14B-mapped 32B state accepted 112/138 relative to itself but reproduced 0/2 native outputs. Thus 14B is a useful conventional drafter, not a successful 32B-cache source.

A final partial-target control computed an exact prefix of 32B layers and linearly predicted the rest from the last exact layer. Aggregate cosine exceeded 0.90 only at a 56/64-layer cutoff, where the eight mapped layers themselves averaged **0.3830** and the weakest was 0.3623. This is not a valid win: the average is dominated by exact layers and only 12.5% of target-layer prefill remains avoidable.

The evidence now closes the current post-hoc mapping family. Cross-scale mappings fail the tensor gate; same-architecture quantized transfer passes the tensor gate but fails the authoritative autoregressive gate; exact target-state revalidation restores output but duplicates the work being removed. The saved raw results and machine-readable verdict are under `results/kv-transfer-speculative-20260830/high-fidelity/`. A further credible attempt requires co-training or distilling a cache-compatible drafter/target pair against downstream attention and logits, not another ridge/MLP sweep on caches from independently trained models.

### 2026-08-30 15:06 PDT: exact injection oracle passes; quality loss is model-state mismatch, not cache plumbing

A same-checkpoint Qwen3-8B BF16 control prefetched 511 tokens on GPU 0, copied its full KV cache to an independently loaded identical checkpoint on GPU 1, consumed the held-out boundary token with explicit absolute positions, and decoded 32 tokens. Key and value cosine were numerically 1.0, the copied target-cache arm and cross-GPU source-cache arm both reproduced the native 32-token continuation exactly, and all first-token decisions matched. This proves the DynamicCache construction, cross-device transfer, cache length, boundary token, position IDs, and basic decode loop can preserve exact behavior.

A smaller architecture-aligned Qwen3-8B-FP8→Qwen3-8B-BF16 causal localization then separated key and value effects. On the first 512-token prompt, source-cache cosine was 0.9890 for keys and 0.9724 for values. Full source KV, source-K/native-V, native-K/source-V, and every tested source/native interpolation all reproduced the native 32-token continuation exactly. This disproves the stronger claim that any nonzero quantization cache error necessarily destroys output. The earlier 32B failure is instead prompt- and margin-dependent and must be localized over a diverse prompt set before choosing a repair.

The four-prompt, two-repetition end-to-end mapped-cache benchmark confirms that sensitivity. Ordinary FP8-draft speculation against the native BF16 cache reproduced 8/8 target outputs and accepted 248/256 proposals. Direct FP8-cache injection reproduced 4/8 complete outputs; the two failing prompts first diverged at generated positions 20 and 9, yielding 186/256 aligned token positions (72.66%). The custom eager runtime was also slower: median mapped latency was 2155.9 ms versus 633.8 ms native BF16. This alternative pair is therefore useful for causal diagnosis but does not yet meet either the 90% authoritative-token or speed gate.

### 2026-08-30 15:28 PDT: value-cache error is diffuse; suffix repair helps but does not make mapped speculation authoritative

The four-prompt K/V swap matrix localized the dominant behavioral loss. Direct FP8 KV produced 2/4 exact 32-token continuations and 96.88% teacher-forced agreement. Keeping source keys but replacing values with native BF16 values raised this to 3/4 exact and 99.22%; keeping native keys but source values stayed at 2/4 and 96.88%. Values therefore cause the hard-prompt failures, although the one remaining source-key/native-value miss proves keys can still matter near a decision boundary.

The value-layer oracle shows that this is not a sparse bad-layer problem. On the hardest prompt, replacing any one value layer or even 30/36 prefix or suffix layers failed to recover the native continuation; 30/36 reached 96.88% teacher-forced agreement and a 23-token common prefix, while all 36 native value layers were required for 32/32 exact output. By position, however, the error is concentrated enough that oracle-native values for only the newest 64 of 2,314 prefix positions (2.77%) recovered 32/32 output. This is an attribution result, not a deployable speedup, because producing those exact native values normally requires the target computation being avoided.

A deployable causal repair recomputed suffix tokens with the BF16 target from the transferred FP8 prefix. On the long prompt, 32 repaired tokens matched the separately chunked target continuation for 32 tokens and cost 31.1 ms versus 93.1 ms for full BF16 prefill. The result was non-monotonic: 64, 128, 256, and 512 repaired tokens failed, while 1,024 and full repair happened to pass. This instability is consistent with BF16 near-tie sensitivity rather than a monotone approximation guarantee.

The public speculative interface then falsified the stronger recovery claim. With 32-token repair, ordinary exact-cache speculation reproduced 3/3 native outputs and accepted 93/96 proposals; mapped-cache speculation accepted 87/96 relative to its approximate verifier but diverged at generated token 20 in all three repetitions and produced 0/3 native-equal outputs. A new mapped-target-greedy control diverged at the same token, proving the remaining failure is already present in the repaired mapped state rather than introduced only by the speculative loop. The mapped arm remained much slower than native in this eager runtime (2,432.1 ms versus 703.7 ms median).

A target-only numerical control found an additional acceptance caveat: one-shot BF16 prefill and the mathematically equivalent `prefix + held-out boundary` prefill diverged at generated token 30 on the 2,315-token prompt. Strict greedy token equality is therefore sensitive to chunking at near-tied logits even with no mapped cache. This does not rescue the mapped arm, which diverged ten tokens earlier, but it means future exactness gates must compare against a fixed serving prefill protocol and also report KL/margin metrics.

Qwen3-4B was also tested as a faster, shape-compatible source for Qwen3-8B: both have 36 layers, eight KV heads, and 128-dimensional heads. Direct 4B cache transfer was far worse, with 0/4 exact mapped continuations; only a complete target prefill restored exact output. The pair is rejected without co-training.

The causal conclusion is now specific: transfer mechanics are exact; ordinary speculation succeeds because the 8B draft only proposes while a native target cache remains authoritative; mapped speculation fails because independently computed source values are not the target's sufficient state, their errors are distributed across target depth, and small state differences compound after decoding begins. Post-hoc affine, ridge, nonlinear, layer, and suffix repairs have not made an independently trained source cache authoritative. The remaining credible exact path is a co-designed shared-trunk/early-exit target, where the draft computes target-identical lower-layer KV and the full model computes only the missing upper layers.

### 2026-08-30 15:30 PDT: raw and learned early exits localize the remaining proposal problem

The shared-trunk branch used frozen Qwen3-8B as an executable architectural proxy. Every exit reused the target's exact first 35 of 36 layers, so all lower-layer KV was target-identical rather than mapped approximately. A raw logit-lens exit after layer 35 achieved only **82.03%** top-1 agreement in the original four-prompt forced diagnostic. A rank-512 hidden-state adapter raised held-out hidden cosine from 0.7366 to 0.9763 but reached only **73.97%** top-1. Direct token supervision with a rank-1,024 residual exit improved a disjoint 2,048-token heldout split from 66.70% to **82.23%** top-1.

A larger contextual exit with 512 training, 64 validation, and 64 heldout FineWeb documents reached **85.08%** held-out top-1 over 4,096 tokens. A RoPE-aware rank-1,024 attention/GLU exit trained on 1,024 documents improved that to **86.11%**, still below the declared 90% promotion gate. These failures show that exact lower KV alone is not enough: the draft exit also needs a high-agreement approximation to the omitted target computation.

### 2026-08-30 15:37 PDT: exact target MLP exit clears the 90% quality gate

A component ablation on a fresh 64-document, 4,096-token split identified a much stronger exit. Using the target's final-layer MLP but skipping its final self-attention produced **91.82%** target top-1 agreement. The raw layer-35 exit was 67.04%, attention-only was 73.93%, and the complete final layer reconstructed the normal target at 100%. Fixed weight-norm pruning of the MLP did not retain the gain: even 75% of channels reached only 74.22%, so the useful signal is distributed across the final MLP.

Because that split selected the architecture, a second fixed-architecture confirmation was run once on 256 new FineWeb documents at offset 36,000. It reproduced **14,973/16,384 = 91.39%** target top-1 agreement, independently clearing the 90% gate. A separately trained 4,096-wide compact MLP reached only 88.21%, so the runtime result retains the exact 12,288-wide target MLP.

This is the first branch to meet and independently confirm the requested proposal-agreement threshold without replacing the verifier's authoritative state. It is not an independently trained 8B-to-32B cache mapper. It is a co-designed shared-trunk result, which is the architecture implied by the earlier sufficiency failure.

### 2026-08-30 15:42 PDT: real two-GPU shared-trunk speculation is exact and conditionally faster

The MLP-only exit was integrated into an actual two-GPU speculative decoder. GPU 0 prefills and decodes the exact first 35 target layers, then transfers their hidden states to GPU 1. GPU 1 constructs and retains only the omitted final layer's authoritative KV cache and verifies proposal blocks in one causal forward. Rejections crop both caches and replay the target correction. Only verifier-approved tokens are committed.

In the final k=4 run, all **8/8** generated sequences exactly matched native greedy Qwen3-8B. Draft acceptance was **204/224 = 91.07%**. On the two prompts with no rejection, total latency improved from 632.4 to 612.2 ms (**1.033x**) and from 629.9 to 610.9 ms (**1.031x**). The two harder prompts were 10.5-11.9% slower, so the four-prompt geometric-mean speedup was only **0.961x** and the median was **0.963x**. This is a successful exact transferred-state/speculative proof and a small conditional speed win, not an aggregate production win.

Proposal-width and bonus-token ablations confirmed the systems boundary. With target bonus tokens enabled, k=2/k=4/k=8/k=16 achieved 91.30%/91.07%/69.87%/58.59% aggregate acceptance; every one of 32 measured speculative runs was native-exact. k=4 was best. Suppressing bonus tokens reduced rather than improved performance because it required more verifier calls. The next production step is an engine-fused shared-trunk scheduler plus confidence routing, not another independent-cache ridge sweep.
