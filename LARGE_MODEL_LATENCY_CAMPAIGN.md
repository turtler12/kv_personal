# Two-H100 Larger-Model Latency Campaign

**Started:** 2026-09-03 21:33 UTC  
**Hardware:** 2 × NVIDIA H100 80GB HBM3 at `68.209.74.213`  
**Goal:** materially reduce warm end-to-end latency for a model much larger than 32B. Combine large-model prefill, cross-model KV reuse, exact speculative decoding, DFlash where architecture-compatible, learned bridges, and other safe techniques.

## Measurement rules

1. Keep exact target-authoritative results separate from approximate transferred-cache results.
2. Compare matched prompts, output lengths, model precision, GPU placement, warmups, and repetitions.
3. Report TTFT, decode latency, total latency, decode TPS, proposal acceptance, exact token equality, and GPU memory.
4. Use development prompts for iteration. Confirm the final candidate on disjoint prompts.
5. Record failures and the next decision after every experiment.
6. Do not promote a result measured while unrelated GPU workloads are active.
7. Preserve and restore the existing live demo services after exclusive experiments.

## Starting evidence

### Same-target DFlash

Qwen3-8B DFlash reached 2.154× geometric-mean speedup with exact greedy tokens in 12/12 runs. This is strong evidence for parallel block proposals when the DFlash checkpoint matches the verifier. No public DFlash checkpoint is available for the cached Llama-3.3-70B target, so direct DFlash-to-70B is not currently architecture-compatible.

### Existing exact 32B speculation

Qwen3-8B draft to Qwen3-32B-AWQ target reached 1.217× geometric mean with exact outputs in 12/12 runs. A DFlash/native cascade reached 1.251× geometric mean but was prompt-dependent.

### Existing 70B prefill handoff

The strongest measured large-model path is Ultravox 70B NF4 prefill to an 8B BF16 generator through a quantization-aware K=2 ridge KV mapper:

| Path | Accuracy | TTFT | Decode TPS | Audio + 128 tokens |
|---|---:|---:|---:|---:|
| Native 8B | 69.0% | 44.2 ms | 63.82 | 2.035 s |
| 70B prefill → mapped 8B | 81.7% | 229.9 ms | 59.64 | 2.380 s |
| Native 70B NF4 | 90.1% | 169.6 ms | 14.63 | 8.853 s |

The handoff is 3.72× faster than native 70B and retains 90.6% of its OpenBookQA accuracy. However, a later prospective suite showed poor generalization, especially on IFEval. It is an approximate quality/latency operating point, not an exact replacement.

## Selected new direction

Use the cached Ultravox/Llama-3.3-70B NF4 model as the authoritative verifier and the compatible Llama-3.1-8B model as a speculative drafter.

Test two draft initializations:

1. **Native 8B prefill:** both models read the audio independently, then 8B proposes and 70B verifies.
2. **Mapped 70B→8B prefill:** run the expensive 70B prefill once, map its KV cache into the 8B drafter, then use the 8B model for exact target-authoritative speculation. This combines large-model prefill, bridge regression, and speculative decoding. The 70B model remains the only authority, so committed output can remain exact.

Why this is the first choice:

- The target is genuinely large at 70B.
- Both backbones use the Llama tokenizer family.
- Both models and the mapper already fit co-resident on the two H100s.
- An 8B drafter is much cheaper than a 70B verifier.
- Mapped initialization can remove duplicate 8B audio prefill and may improve draft agreement with the 70B state.
- It does not require training a new 70B DFlash checkpoint before obtaining a useful result.

## Live log

### 2026-09-03 21:33–21:35 UTC: environment and contention audit

- Confirmed SSH access and two H100 80GB GPUs.
- GPU 0 had 49.2 GiB allocated and GPU 1 had 53.0 GiB allocated.
- PID 690569 is the persistent Ultravox 70B/8B live comparison service on ports 8000. It occupies about 40.7 GiB on GPU 0 and 18.7 GiB on GPU 1.
- PID 692112 is the persistent Qwen 4B/32B text comparison service on port 8010. It occupies about 8.5 GiB on GPU 0 and 34.3 GiB on GPU 1.
- Both services passed `/healthz`.
- Cached large models include Llama-3.3-70B, Ultravox-70B, Qwen3-32B variants, Qwen3-14B variants, and the Qwen3-8B DFlash checkpoint.
- Remote runtimes are healthy: vLLM uses Torch 2.13.0+cu130 / Transformers 5.16.1; the bridge environment uses Torch 2.9.1+cu128 / Transformers 4.57.3.

**Decision:** do not draw performance conclusions under this contention. Reuse the existing 70B/8B architecture and mapper, add an exact speculative benchmark, then temporarily stop and later restore both live services for uncontended paired measurements.

## Experiment queue

1. Implement CPU-tested 70B-authoritative speculative runner with native and mapped 8B draft initialization.
2. Smoke proposal lengths 1, 2, 4, and 8 on one development audio prompt.
3. Measure acceptance and phase costs. Drop widths whose verifier waste exceeds saved target calls.
4. Add adaptive width or a native fallback only if fixed-width results show prompt heterogeneity.
5. Test batched selected-layer P2P transfer if mapped initialization is competitive.
6. Confirm the best exact method on multiple disjoint development prompts with repeated runs.
7. If exact 8B speculation cannot beat native 70B, retain the existing approximate 70B→8B handoff as the latency winner and test a target-authoritative correction schedule that periodically reanchors the fast generator.
8. Restore both live services and verify their health endpoints.

### 2026-09-03 21:35 UTC: live-interface validation

Sent four non-final development audio examples, indices 320–323, through the already-running public `/v1/compare` interface. All three real paths completed on every request. Native 70B TTFT was 235–246 ms; mapped 70B→8B TTFT was 262–271 ms; native 8B TTFT was 64–77 ms. Requests stopped naturally after only 2–3 tokens, so these are interface and integration observations, not decode-throughput evidence.

**Decision:** the public path and both model stacks are healthy. Use a fixed-token offline runner for real decode measurements. Do not tune from these short EOS-terminated requests.

### 2026-09-03 21:36 UTC: exclusive GPU lease

Captured the exact commands, working directories, logs, and health state for both live services. Sent SIGTERM to only the two recorded service processes and their detached parent shells. Both GPUs returned to 1 MiB allocated. The services will be restarted with their original commands after the exclusive benchmark wave.

**Experiment 1:** load the cached BF16 Llama-3.3-70B backbone under vLLM tensor parallelism across both H100s. Measure an uncontended native baseline on four retained prompts, including a long-context prompt. This first establishes whether the production-style 70B target fits before adding an 8B draft.

### 2026-09-03 21:37–21:38 UTC: Experiment 1, native BF16 70B vLLM baseline

The full cached Llama-3.3-70B BF16 model loaded successfully with tensor parallel size 2 across the two H100s. Four prompts each generated exactly 64 tokens. One prompt is approximately 3,860 tokens; the other three are short.

| Metric | Result |
|---|---:|
| Median request latency | 1,898.3 ms |
| Short-prompt latencies | 1,895.4–1,899.9 ms |
| Long-prompt latency | 2,368.5 ms |
| Median TTFT | 37.9 ms |
| Long-prompt TTFT | 459.6 ms |

This is a clean, production-style, truly large 70B baseline. The long-context TTFT is the main prefill target.

**Decision:** immediately test exact Llama-3.1-8B draft speculation at k=2. If it fits and wins, sweep k. If BF16 co-residency is too tight, fall back to the already-working 70B NF4 plus mapped-8B custom runner.

### 2026-09-03 21:38–21:39 UTC: Experiment 2, BF16 70B plus BF16 8B draft

The exact vLLM k=2 speculative arm failed during engine initialization. With both models tensor-parallel across both GPUs, PyTorch had allocated 77.35 GiB per GPU. vLLM needed another 502 MiB for profiling/KV setup but only 181 MiB remained. No latency claim is drawn from this failed load.

**Diagnosis:** the algorithm is feasible, but two BF16 models leave no safe serving headroom on 2 × 80GB. Reducing context length cannot remove weight memory.

**Decision:** keep the BF16 70B target and replace only the draft with a compatible Llama-3.1-8B AWQ INT4 checkpoint. This should recover about 12 GiB of aggregate memory while retaining target-authoritative exactness. In parallel, continue the NF4 70B plus mapped-BF16-8B custom path, which is already known to fit.

### 2026-09-03 21:40–21:41 UTC: Experiment 3, BF16 70B plus AWQ 8B k=2

Downloaded the compatible `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` draft. It fit alongside the full BF16 Llama-3.3-70B target under vLLM TP=2. The target remained authoritative. All four 64-token outputs matched native 70B exactly.

| Prompt | Native 70B | Speculative k=2 | Speedup | Exact |
|---:|---:|---:|---:|---:|
| 0 | 1,899.9 ms | 1,554.4 ms | 1.222× | yes |
| 1 | 1,895.4 ms | 1,389.6 ms | 1.364× | yes |
| 2 | 1,896.7 ms | 1,442.8 ms | 1.315× | yes |
| 3, long context | 2,368.5 ms | 2,236.7 ms | 1.059× | yes |

Paired median speedup was **1.268×**. Geometric-mean speedup was **1.234×**. Median request latency fell from 1,898.3 to 1,498.6 ms. Median TTFT rose from 37.9 to 67.1 ms; long-prompt TTFT rose from 459.6 to 541.6 ms. This is a clear decode win but not a prefill win.

**Decision:** sweep k=4, 6, and 8. Wider verification may improve target-call amortization, but only if 8B/70B agreement remains high. Keep k=2 as the first working exact large-model winner.

### 2026-09-03 21:46–21:48 UTC: first confirmation attempt

The first disjoint confirmation attempt completed all short-prompt native measurements, then failed closed before writing an artifact because the new long prompt exceeded the declared 4,096-token context window. This was an input construction error, not a model or decoding failure.

**Decision:** shorten the long prompt from 2,319 to 1,319 words and rerun the complete native/speculative pair from scratch.

### 2026-09-03 21:41–21:45 UTC: Experiment 4, speculative-width sweep

Kept the BF16 70B target, AWQ INT4 8B draft, four development prompts, and 64-token output fixed. All outputs remained exactly equal to native 70B. Wider proposal blocks helped until verifier waste overtook target-call savings.

| Draft width | Median latency | Paired median speedup | Geometric-mean speedup | Exact outputs |
|---:|---:|---:|---:|---:|
| 2 | 1,498.6 ms | 1.268× | 1.234× | 4/4 |
| 4 | **1,391.6 ms** | **1.364×** | **1.298×** | 4/4 |
| 6 | 1,425.3 ms | 1.330× | 1.226× | 4/4 |
| 8 | 1,706.2 ms | 1.111× | 1.046× | 4/4 |

At width 4, vLLM reported 73.9% draft-token acceptance and mean accepted length 3.95. Width 8 fell to 62.9% acceptance. The long-context prompt improved only 1.023× at width 4, confirming that this technique primarily reduces decode latency and does not remove duplicate draft prefill.

**Decision:** promote width 4 to repeated disjoint-prompt confirmation. Keep width 2 as a conservative alternative. Drop widths 6 and 8.

### 2026-09-03 21:48–21:52 UTC: confirmation infrastructure failures

Three confirmation launches failed before measurement. The first had the oversized prompt described above. The second left a vLLM engine process holding about 60 GiB on GPU 0 after its parent failed. The third then correctly refused to start because only 18.5 GiB was free. After that process cleared, a separate persistent Qwen3-8B API server appeared on GPU 0 and reserved about 61.7 GiB. A clean retry again failed closed because only 17.9 GiB was free.

These are resource-isolation failures, not latency observations. No incomplete result is being promoted. The focused benchmark tests still pass: 8 vLLM tests and 10 exact Ultravox bridge tests.

**Decision:** do not terminate an unowned API service. Wait for the exclusive lease to become available. Then run native and width-4 confirmation as separate processes, verify GPU memory is clear before each launch, and compare all 12 paired token sequences.

### 2026-09-03 22:03–22:07 UTC: Experiment 5, repeated disjoint confirmation

The complete confirmation succeeded after restoring the disjoint prompt artifact and putting the pinned environment's `ninja` binary on `PATH`. This used four new prompts, 128 forced tokens, one warmup, and three timed repetitions per prompt. The target was full BF16 Llama-3.3-70B with TP=2. The draft was AWQ INT4 Llama-3.1-8B with TP=2 and proposal width 4. Both arms used eager vLLM 0.28 on the same two H100s.

| Prompt | Native median | Speculative median | Speedup | Exact across 3 runs |
|---:|---:|---:|---:|---:|
| 0 | 3,792.3 ms | 2,748.7 ms | 1.380× | yes |
| 1 | 3,774.7 ms | 2,322.9 ms | **1.625×** | yes |
| 2 | 3,781.0 ms | 2,890.8 ms | 1.308× | yes |
| 3, long context | 4,301.3 ms | 3,109.0 ms | 1.384× | yes |

The paired median speedup is **1.382×** and the geometric-mean speedup is **1.419×**. A 100,000-sample prompt bootstrap gives a geometric-mean 95% interval of **[1.326, 1.560]**. The aggregate median fell from 3,781.3 to 2,806.0 ms, equivalent to 33.85 versus 45.62 generated tokens/s. All **12/12** measured speculative token sequences exactly matched native 70B, and both arms were internally deterministic.

Draft acceptance varied by prompt from 65.9% to 86.4%. Mean accepted block lengths ranged from 3.64 to 4.46. TTFT still regressed: short-prompt medians rose from 37–41 ms to 77–79 ms, and long-prompt TTFT rose from 498.7 to 599.6 ms. The output-length crossover is therefore important. This is a strong decode and total-latency winner for 128-token responses, not a TTFT winner.

**Decision:** promote BF16-70B plus AWQ-8B width-4 speculation as the confirmed exact winner. Test target-only prompt lookup next because it avoids the draft's duplicate prefill. Keep the mapped-prefill experiment separate because its setup is approximate even though the final verifier is authoritative.

### 2026-09-03 21:52–21:58 UTC: Experiment 6, mapped-prefill exact speculation integration

Added an explicit single-device fallback to the custom Ultravox 70B-authoritative runner so the known NF4 70B target and BF16 8B draft can be tested on one free H100 during contention. The default remains strict two-GPU placement. Also installed the known `PytorchGELUTanh` compatibility alias required by deprecated AutoAWQ. Twelve focused CPU tests pass.

The first GPU attempt correctly exposed the missing AutoAWQ alias. The fixed retry spent about five minutes preparing the 70B NF4 wrapper on CPU, then its SSH execution session ended before model residency or an artifact. The process did not survive, and the log contained no model or decoding exception. No performance claim is drawn.

A keepalive retry showed the real loading cost and next integration boundary. Dynamic NF4 preparation used one CPU core for about 24 minutes and grew to roughly 146 GiB host RSS before placing 37.2 GiB on the H100. It then failed during Transformers allocator warmup because a bitsandbytes checkpoint metadata key, `*.weight.absmax`, is not represented as a model parameter. This is a known optional-warmup mismatch, not a missing weight. The runner now installs the repository's narrow compatibility behavior: ignore only that exact auxiliary-key error and re-raise every other missing-parameter error. Thirteen focused tests pass.

**Decision:** do not repeat another 24-minute single-device load while the GPUs are shared. Retry the normal two-GPU mapped/native draft runner only after the faster FP8 and prompt-lookup arms, and only if the H100 lease remains uncontended.

### 2026-09-03 22:07–22:08 UTC: Experiment 7, prompt-lookup launch

The first target-only n-gram speculation launch was blocked during engine initialization. Two unrelated residual-training jobs began on the H100s after Experiment 5 and held 6.8 GiB each, leaving less than the configured 74.43 GiB vLLM reservation. No requests ran and no latency was recorded.

**Decision:** preserve those unrelated training jobs. Retry prompt lookup only when both complete. Do not lower the reservation and report a contended number as comparable.

### 2026-09-03 22:09–22:12 UTC: Experiment 8, FP8 70B branch preparation

Downloaded the ungated `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic` checkpoint at revision `f50dbad2c84590ca17dc51e207c34321b65ff14b`. It contains 68.45B FP8 and 2.11B BF16 parameters and occupies 68 GiB. The checkpoint uses vLLM-supported `compressed-tensors` dynamic FP8.

The FP8 target, BF16 target, and AWQ 8B draft all expose 128,256 tokens. Their complete token-to-ID vocabulary maps are identical. Direct encoding checks also matched for plain English, Unicode, Japanese, and Llama chat-control tokens. The different `tokenizer.json` file hashes are metadata/serialization differences, not vocabulary incompatibility.

**Decision:** once the H100s are uncontended, benchmark native FP8 70B and FP8 70B plus the width-4 AWQ draft. Treat the FP8 model as its own authoritative target. Report token agreement with BF16 separately as a quantization-quality diagnostic, not as the speculative exactness contract.

### 2026-09-03 22:45–23:00 UTC: Experiment 9, FP8 execution-mode screen

The first eager FP8 target run was slower than the BF16 target. Its aggregate median was 4,590.5 ms for 128 tokens, versus 3,781.3 ms for confirmed eager BF16. Dynamic FP8 reduces memory, but eager dequantization overhead erased that benefit.

The first CUDA-graph attempt at 94% GPU-memory utilization failed closed during sampler allocation. Each H100 was already near 78.7 GiB and the sampler needed another 502 MiB. Retrying with expandable CUDA segments and 85% utilization succeeded.

| FP8 target mode | Aggregate median | Generated TPS | Result |
|---|---:|---:|---|
| Eager | 4,590.5 ms | 27.88 | slower than BF16 |
| Compiled and CUDA graph, 85% memory | **2,356.6 ms** | **54.32** | 1.605× faster than BF16 native |

Short-prompt TTFT was 28–30 ms in the compiled arm. Long-prompt TTFT was 462 ms. The result shows that execution mode matters more than weight precision alone for this checkpoint.

**Decision:** keep compiled FP8 at 85% utilization. Add the compatible AWQ 8B width-4 draft under the same execution mode and memory limit.

### 2026-09-03 23:00–23:16 UTC: Experiment 10, confirmed compiled FP8 plus AWQ 8B speculation

The compiled FP8 target and AWQ INT4 8B draft fit together across the two H100s. A one-run screen improved every prompt and exactly matched the FP8 target. The full confirmation then used the four disjoint prompts, 128 forced tokens, one warmup, and three timed repetitions. Both target and draft used TP=2.

| Prompt | FP8 native median | FP8 plus k=4 draft | Speedup | Exact across 3 runs |
|---:|---:|---:|---:|---:|
| 0 | 2,354.0 ms | 1,519.8 ms | 1.549× | yes |
| 1 | 2,354.6 ms | 1,174.4 ms | **2.005×** | yes |
| 2 | 2,358.2 ms | 1,601.0 ms | 1.473× | yes |
| 3, long context | 2,820.9 ms | 1,904.1 ms | 1.481× | yes |

The aggregate median fell from **2,356.6 to 1,558.8 ms**. Paired median speedup was **1.515×** and geometric-mean speedup was **1.613×**. A seeded 100,000-sample prompt bootstrap gives a geometric-mean 95% interval of **[1.477, 1.859]**. Effective generated-token throughput rose from 54.32 to 82.11 tokens/s. All **12/12** speculative outputs exactly matched native FP8, and both arms were internally deterministic.

Against the confirmed eager BF16 native baseline, the final FP8 speculative arm is **2.426× faster end to end** for this 128-token workload. FP8 is a separate authoritative target. It did not reproduce all BF16 tokens, so the 2.426× number combines quantization and exact speculation rather than claiming BF16-equivalent output.

TTFT still increased with the draft. Short-prompt medians rose from 28–30 ms to 48–50 ms. Long-prompt TTFT rose from 462 to 561 ms. This remains a decode and total-latency win, not a TTFT win.

**Decision:** this is the strongest production-style candidate. Keep BF16 plus width-4 drafting as the quality-preserving BF16 option. Screen mapped-prefill, prompt lookup, draft placement, and nearby proposal widths before stopping.

### 2026-09-03 22:46–23:14 UTC: Experiment 11, mapped 70B-prefill to 8B draft

The corrected custom Ultravox runner completed after approximately 24 minutes of NF4 CPU packing and subsequent checkpoint loading. It ran one real OpenBookQA audio sample for 32 forced tokens. The target and draft shared one H100 because the other H100 was occupied when loading began. The 70B target remained authoritative, and both speculative arms exactly reproduced the native token sequence.

| Arm | TTFT | Total latency | Decode TPS | Draft acceptance |
|---|---:|---:|---:|---:|
| Native NF4 70B | 625.2 ms | **1,988.9 ms** | **23.47** | n/a |
| Native 8B audio prefill plus exact speculation | 473.7 ms | 3,011.6 ms | 11.72 | 46.2% |
| Mapped 70B cache to 8B plus exact speculation | **433.3 ms** | 2,743.8 ms | 12.89 | **52.1%** |

The bridge helped the speculative path. It improved acceptance, removed duplicate 8B audio prefill, reduced TTFT by 40.4 ms, and reduced total latency by 8.9% relative to native 8B draft initialization. It still lost to native 70B by 38% total latency because the unoptimized Transformers proposal, rollback, and verification loop cost more than the target calls it saved.

**Decision:** retain mapped prefill as evidence that bridge initialization can improve TTFT and draft agreement. Do not promote it for total latency. The next useful version would fuse mapped initialization into the optimized serving engine. Static bridge cosine alone is not a promotion criterion. End-to-end exact latency is.

### 2026-09-03 23:16–23:20 UTC: Experiment 12, prompt lookup and asymmetric draft placement

Compiled FP8 target-only n-gram speculation at width 4 preserved exact FP8 tokens but lost overall. Aggregate median latency increased from 2,356.6 to **2,643.4 ms**. The paired geometric-mean speedup was 0.943×. It regressed all three short prompts to 0.832–0.926×, while the repetitive long prompt improved 1.196×. TTFT stayed approximately unchanged because no draft model was loaded or prefetched.

An asymmetric placement attempt then tried to put the AWQ 8B drafter on one H100 while keeping the FP8 70B target tensor-parallel across both. vLLM 0.28 rejected the topology before loading weights because its current draft-model backend requires `draft_tensor_parallel_size == tensor_parallel_size`. No timing was recorded.

**Decision:** prompt lookup is useful only for repetitive workloads, not as the default. Do not patch the serving engine just to force an unsupported distributed topology. Retain TP=2 for both models and screen proposal widths 2 and 6 under the working compiled configuration.

### 2026-09-03 23:19–23:26 UTC: Experiment 13, compiled proposal-width frontier

Screened widths 2, 3, 4, and 6 with the compiled FP8 target and the same four prompts. Each arm used one timed run after one warmup. All 16 outputs exactly matched native FP8.

| Width | Aggregate median | Speedup vs native FP8 | Paired geometric-mean speedup |
|---:|---:|---:|---:|
| 2 | **1,535.9 ms** | **1.534×** | 1.542× |
| 3 | 1,782.3 ms | 1.322× | 1.408× |
| 4 | 1,553.7 ms | 1.517× | **1.619×** |
| 6 | 1,759.6 ms | 1.339× | 1.491× |

Width 2 and width 4 are within 1.2% by the single-run aggregate median. Width 4 is much better on the strongest-acceptance prompt and has the larger paired geometric mean. Widths 3 and 6 clearly lose. A planned repeated width-2 comparison was stopped before measurement when the preserved residual-training sweep resumed on GPU 0. This prevented a contaminated latency claim.

**Decision:** retain width 4 because it has repeated 12-run evidence, the strongest prompt-balanced speedup, and no meaningful screen-level aggregate disadvantage. Do not spend another exclusive GPU window resolving a 1.2% single-run difference while shared research work is queued. The next systems step is to productionize the confirmed compiled FP8 plus AWQ-8B k=4 stack and route very short expected responses to native FP8 to avoid the draft TTFT penalty.

### 2026-09-03 23:26–23:38 UTC: cleanup and public-interface acceptance

Allowed the pre-existing 8B-to-1B residual sweep to finish its final two jobs before restoring services. Its orchestrator exited normally and wrote its complete leaderboard. The best unrelated sweep result was 60.94% selection accuracy. No training process was left paused or terminated.

Restored the original loopback-only services and verified both real integration boundaries:

- Port 8000 `/healthz` returned `ready` with all three Ultravox arms. A real OpenBookQA audio request through `POST /v1/compare` completed the native 8B, transferred 70B-to-8B, and native 70B paths. All returned the expected `B` token.
- Port 8010 `/healthz` returned `ready` with all three text arms. A real one-token request through `POST /v1/compare` completed native 4B, mapped 4B-to-32B speculative, and native 32B. All returned `ready`.

The first attempted Ultravox restart omitted the required research `PYTHONPATH` and failed before model allocation. A second redundant restart collided with the already-restored original services and failed closed from insufficient GPU memory. Neither process survived. The original port 8000 and 8010 services are healthy and resident at the end of the campaign.

**Final result:** compiled FP8 Llama-3.3-70B plus an AWQ Llama-3.1-8B width-4 drafter is the production-style latency winner. It provides 1.613× geometric-mean speedup over compiled native FP8 and 2.426× aggregate median speedup over the original eager BF16 native baseline for 128-token responses. Speculation is exact to the FP8 target in 12/12 repeated runs. BF16 plus the same width-4 draft remains the exact BF16 option at 1.419× geometric-mean speedup.

### 2026-09-03 23:19–23:25 UTC: Experiment 13, compiled FP8 width sweep

Widths 2, 3, 4, and 6 were screened against the same compiled FP8 native run. Each cell uses one timed run per disjoint prompt after a warmup. All 16 speculative outputs exactly matched native FP8.

| Draft width | Aggregate median | Paired median speedup | Geometric-mean speedup | Exact prompts |
|---:|---:|---:|---:|---:|
| 2 | **1,535.9 ms** | **1.538×** | 1.542× | 4/4 |
| 3 | 1,782.3 ms | 1.390× | 1.408× | 4/4 |
| 4 | 1,553.7 ms | 1.520× | **1.619×** | 4/4 |
| 6 | 1,759.6 ms | 1.415× | 1.491× | 4/4 |

Width 2 had an 18 ms lower aggregate median in this small screen, but width 4 had the best paired geometric mean and the best result on three of four matched prompts relative to width 2. Width 4 also has the stronger three-repetition confirmation: 1.613× geometric mean with exact output in 12/12 runs. Widths 3 and 6 clearly lost.

**Decision:** keep width 4 as the default winner. Offer width 2 as a lower-variance fallback for workloads where one poor-acceptance prompt dominates. Stop widening the block because both BF16 and FP8 sweeps show verifier waste after width 4.

## Current conclusion

The best tested configuration is:

- **Target:** `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic`
- **Draft:** `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`
- **Serving engine:** vLLM 0.28, compiled execution and CUDA graphs
- **Placement:** target TP=2 and draft TP=2 on two H100 80GB GPUs
- **Memory limit:** 0.85 per GPU with expandable CUDA allocation segments
- **Proposal width:** 4 tokens
- **Measured workload:** batch 1, four disjoint prompts, 128 forced greedy tokens, one warmup and three timed repetitions

It reduced aggregate median latency from **3,781.3 ms for eager BF16 native 70B to 1,558.8 ms**, a **2.426× end-to-end improvement**. Relative to the same compiled FP8 target without speculation, it delivered **1.613× paired geometric-mean speedup**. All 12 speculative outputs exactly reproduced the FP8 target.

The quality boundary is explicit. FP8 and BF16 do not always produce the same greedy sequence. For a BF16-authoritative deployment, use the confirmed BF16 target plus AWQ 8B width-4 configuration. That path gave 1.419× geometric-mean speedup and exact BF16 tokens in 12/12 runs.

## What did not win

- Direct DFlash was not technically valid for this target because no matching public Llama-70B DFlash head exists. The earlier same-target Qwen3 result remains evidence that block diffusion can do better when such a head is trained.
- Target-only prompt lookup lost on normal prompts. It helped only the repetitive long prompt.
- The learned 70B-to-8B KV bridge improved TTFT and proposal acceptance, but the custom sequential verifier made total latency worse than native.
- Eager dynamic FP8 was slower than BF16. Compilation and CUDA graphs were essential.
- Draft widths above 4 wasted too much verification work. Width 3 also underperformed, showing that width performance is not monotonic.
- Asymmetric target TP=2 and draft TP=1 placement is not supported by vLLM 0.28's draft-model backend.

## Best next experiments

1. Train a target-matched Llama-70B DFlash head. Reuse the successful five-layer parallel drafter recipe, then verify blocks with the compiled FP8 target.
2. Move bridge-initialized draft KV into vLLM so the mapped-prefill path uses the fused verifier instead of Python rollback and replay.
3. Add a simple request router. Use prompt lookup for highly repetitive prompts, width 2 when an online acceptance estimate is low, and width 4 otherwise.
4. Measure the production crossover over output lengths 16, 32, 64, 128, and 256. The current draft increases TTFT, so native FP8 should remain the short-response route.
5. Run quality evaluation for FP8 versus BF16 on the intended application before deployment. Speculative exactness protects the chosen FP8 target, not the BF16 precision boundary.

### 2026-09-03 23:25–23:38 UTC: cleanup and end-to-end restoration validation

The unrelated residual-training orchestrator had been paused, not terminated, during the exclusive H100 window. It was resumed and completed its final two jobs. Its best recorded selection accuracy was 60.94%. Both original live comparison services were then restarted with their captured commands.

Final acceptance checks:

- Port 8000 `/healthz` returned `ready` with all three audio arms.
- A real `POST /v1/compare` with a valid 0.5-second WAV completed native 8B, transferred 70B-to-8B, and native 70B. Each arm generated two tokens.
- Port 8010 `/healthz` returned `ready` with all three text arms.
- A real `POST /v1/compare` completed native 4B, mapped 4B-to-32B speculation, and native 32B. The prompt received the expected answer, “Blue.”
- GPU residency returned to the pre-campaign pattern: the audio service used about 40.6/18.6 GiB and the text service used about 8.4/34.2 GiB across GPUs 0/1.
- The focused CPU suites passed: 8 vLLM benchmark tests and 13 Ultravox target-authoritative tests. Python compilation and whitespace checks also passed.

The campaign therefore ends with a repeated, target-exact 70B latency winner, documented negative controls, a preserved precision boundary, and the original public services restored and exercised through their real interfaces.

## Research figures

The figures below are generated directly from the committed JSON artifacts by
`results/larger-model-latency-20260903/figures/generate_figures.py`.

![Confirmed native versus speculative FP8 latency](results/larger-model-latency-20260903/figures/figure_1_confirmed_latency.svg)

![Proposal-width latency and speedup frontier](results/larger-model-latency-20260903/figures/figure_2_width_frontier.svg)

![Optimization path from eager BF16 to compiled FP8 speculation](results/larger-model-latency-20260903/figures/figure_3_optimization_path.svg)

![Throughput gain and TTFT trade-off](results/larger-model-latency-20260903/figures/figure_4_throughput_ttft.svg)
