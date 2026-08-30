# KV-transfer + speculative-decoding experiment progress

## Objective

Test whether Qwen3-8B can bootstrap Qwen3-32B with a transferred approximate KV cache while exact speculative verification recovers Qwen3-32B behavior. The experiment separates provisional first-token latency from committed, target-quality latency.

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
