# High-TPS KV-transfer speculative decoding: progress

## Goal

Retain the low TTFT obtained by Qwen3-8B prompt prefill and 8B-to-32B KV mapping, while raising committed decode TPS toward native-8B throughput without silently dropping quality.

The campaign will not treat cache cosine, teacher-forced agreement, or mapped-verifier self-agreement as target quality. Promotion requires free-running output comparisons against native 8B and the authoritative 32B target.

## Starting checkpoint

- Hardware: two NVIDIA H100 80GB GPUs.
- Fundamental native 8B: 310.8 ms TTFT, 26.9 committed TPS, 594.3 ms total.
- Fundamental native 32B: 1188.3 ms TTFT, 9.1 committed TPS, 1763.6 ms total.
- Fundamental mapped 8B-to-32B: 470.9 ms TTFT, 8.0 committed TPS, 1997.2 ms total.
- Held-out mapped k=1: 2.089x TTFT speedup over native 32B, 0.851x total-latency ratio, 194/256 accepted proposals, and 0/8 native-32B-exact outputs.

## Baseline bottleneck decomposition

The saved 32-token held-out runs show that low TPS is not a single cache-transfer cost:

| Width | Draft proposal | 32B verification | Rollback/replay | Draft sync | Mapped total | Accepted/proposed |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 607 ms | 1242 ms | 323 ms | 146 ms | 2845 ms | 194/256 |
| 2 | 708 ms | 1502 ms | 320 ms | 144 ms | 3195 ms | 194/296 |
| 4 | 883 ms | 956 ms | 318 ms | 145 ms | 2826 ms | 194/380 |
| 8 | 1353 ms | 739 ms | 316 ms | 145 ms | 3075 ms | 194/604 |

The number of accepted proposals stayed fixed while wider blocks generated increasingly more rejected draft tokens. Width four reduced verifier time, but the extra drafting erased the gain. Cache transfer itself was only about 45 ms. The primary levers are therefore accepted-prefix length, verifier calls per committed token, rejected drafting, and synchronization/rollback overhead.

## Implementation checkpoint

Commit `f64e054` adds:

- verifier-forward and authoritative-verifier call counts;
- accepted-prefix distributions;
- committed tokens per verifier call;
- all-accepted and correction call counts;
- an adaptive proposal-width scheduler;
- removal of unobservable final cache synchronization after the requested output is complete.

Focused CPU validation: 20 tests passed and Ruff passed.

Commit `fc1220b` adds a pinned Qwen3-8B to Qwen3-32B-FP8 verifier configuration. This configuration is being used for correctness and acceptance work while an unrelated live comparison service retains memory on both GPUs. Timing from a co-tenant run will be diagnostic only, not final acceptance evidence.

## Experiment queue

1. **Adaptive scheduling smoke.** Verify output correctness and new accounting on real models.
2. **Constant versus adaptive widths.** Compare useful tokens per verifier call and rejected draft work at matched prompts.
3. **Draft-target agreement localization.** Measure rejection positions and confidence to determine whether an adaptive policy can predict long accepted prefixes.
4. **Target-logit draft distillation.** Train a low-overhead draft adapter on disjoint target trajectories only if confidence predicts acceptance.
5. **Fused runtime.** Move the best policy into the optimized serving path after model-side acceptance clears the gate.
6. **Final acceptance.** On an idle, resource-matched host, compare native 8B, native 32B, ordinary speculation, and mapped speculation for TTFT, decode TPS, total latency, exactness, and downstream quality.

## Advancement gates

- At least 95% authoritative token acceptance at width four, or an equivalent accepted-prefix distribution at a wider width.
- At least 2.5 committed tokens per verifier call to enter systems optimization; target at least 3.5 to approach native-8B TPS.
- Exact greedy output when the 32B verifier is authoritative. If approximate mapped output is committed, report its downstream quality separately and never label it native-32B quality.
- TTFT below native 32B and committed TPS above native 32B under the same GPU allocation.
- Final downstream quality reported against both native 8B and native 32B.

## Live status

- 2026-08-30: baseline phase timings recomputed from the committed JSON artifacts.
- 2026-08-30: adaptive scheduler and efficiency instrumentation implemented, tested, committed, and deployed.
- 2026-08-30: the first real adaptive FP8-verifier smoke completed. Ordinary exact speculation preserved the FP8-32B output and reduced TTFT from 428.3 ms to 184.3 ms, but remained 5.9% slower end to end (1504.3 vs 1420.3 ms) and delivered 10.64 vs 11.27 effective tokens/s. It accepted 10/18 proposals and committed 1.78 tokens per authoritative verifier call. The mapped approximate arm reduced TTFT to 194.6 ms and reached 10.46 effective tokens/s, but its output diverged from the target, so it is not a quality-preserving win.
- 2026-08-30: on the fixed 8K prompt, constant width four was the best exact ordinary-speculation schedule: 7.44 effective tokens/s versus 7.56 for native FP8-32B, 2.91 committed tokens per verifier call, and exact output. Width two was exact but slower at 6.81 tokens/s. Width eight and both adaptive schedules diverged from tokenwise native output under the custom blockwise FP8 path and are excluded from target-equivalent performance claims.
- 2026-08-30: the mapped approximate verifier remained the limiting arm. Its best measured schedule was adaptive max eight at 7.31 effective tokens/s with only 14/37 accepted proposals and 1.33 committed tokens per verifier call. It retained low mapped TTFT (527.7 ms versus 2168.4 ms native target) but not native-target output.
- 2026-08-30: implemented guarded known-next-token mismatch bypass and standard all-accepted bonus commits in commit `ed163c7`. Both are opt-in and have focused exactness tests; 42 related CPU integration tests and Ruff passed before H100 deployment.
- 2026-08-30: the mismatch bypass produced the first exact throughput win for ordinary speculation on the fixed 8K prompt: constant k=4 generated the exact native FP8-32B token sequence at 8.34 effective tokens/s versus 7.50 for native target, with 3838.3 ms total versus 4265.8 ms (11.1% throughput gain, 10.0% latency reduction). This arm still performs native target prefill, so it validates the runtime optimization but not the transferred-target-cache objective.
- 2026-08-30: on the requested mapped-target-cache path, k=2 plus mismatch bypass and bonus commits improved effective throughput from 7.19 to 10.63 tokens/s and total latency from 4448.3 to 3009.0 ms while retaining 445.5 ms TTFT. However, its continuation was visibly incoherent and not target-equal. This is a systems win but a quality failure, so it is not promoted.
- 2026-08-30: the next quality-preserving branch is an architecture-compatible FP8-to-BF16 pair, where the fast prefill model and target have identical cache geometry. Cross-scale 8B-to-32B remains a research branch rather than the final candidate.
- 2026-08-30: parallel draft/verifier correction synchronization was rejected. It reduced mapped k=2 throughput from 10.63 to 10.23 effective tokens/s and did not repair output quality.
- 2026-08-30: same-geometry Qwen3-14B-FP8 to Qwen3-14B-BF16 transfer preserved all 32 generated tokens and accepted 22/22 proposals at 8K context. It nevertheless reached only 10.93 effective tokens/s versus 26.37 for native BF16 because the Transformers FP8 checkpoint was slower than BF16 on this host. This is a cache-fidelity success but a systems failure.
- 2026-08-30: an exact 35/36-layer shared-trunk early exit retained 334/359 accepted proposals at k=2 and exact output on 4/4 prompts, but its 2.531 s median latency was slower than native 8B's 2.493 s. Wider blocks were slower. This branch was not promoted.
- 2026-08-30: cross-scale suffix repair and direct/ridge blending exposed a useful frontier. At an 8K prefix, a 50/50 direct-plus-ridge map with 1024 exact target suffix tokens, k=2, mismatch bypass, and bonus commits accepted 20/20 proposals, reached 10.30 effective tokens/s, and reduced TTFT to 1.104 s versus the native FP8-32B target. Pure ridge and weaker repair produced visibly corrupt continuations.
- 2026-08-30: four-prompt validation of that 1024-token policy reached median 1.094 s TTFT, 3.207 s total, 9.99 effective tokens/s, and 79/85 proposal acceptance. Native FP8-32B measured 1.836 s TTFT, 3.884 s total, and 8.24 effective tokens/s. Thus the mapped policy was 40.4% lower in median TTFT and 21.2% higher in effective throughput, but one of four continuations degenerated into repeated punctuation. It is a fast candidate, not a quality success.
- 2026-08-30: increasing exact suffix repair to 2048 tokens retained a throughput advantage (8.84 versus 8.10 tokens/s) but still produced one degenerate continuation. At 4096 repaired tokens all four inspected continuations were coherent, but the mapped arm fell to 7.76 tokens/s versus 8.23 native target and lost the latency objective. The next experiment therefore measures public-task quality at a length-normalized 12.5% repair policy and searches the blend/repair frontier rather than blindly increasing repair.
- 2026-08-31: the raw mapped cache did not preserve task quality. On 128 frozen HellaSwag/PIQA cases, native 8B scored 75/128, mapped 32B-FP8 scored 63/128, and native 32B-FP8 scored 86/128. A smooth logit blend improved the selection set but did not reproduce on an independent namespace.
- 2026-08-31: a conservative confidence-ratio gate was selected at threshold 10. It falls back to native 8B and uses the mapped decision only when the two predictions differ and the mapped top-two sequence-score margin is at least ten times the 8B margin. It scored 77/128 versus 75/128 on selection. After excluding four overlapping IDs from a separately selected confirmation set, it scored 80/124 versus 79/124 for native 8B and 84/124 for native 32B, using five mapped switches. The +0.81 percentage-point confirmation gain is real for these cases but not statistically resolved: paired bootstrap 95% CI includes zero. The saved analysis explicitly notes that multiple-choice request gating and autoregressive token gating use the same rule at different granularities.
- 2026-08-31: with the H100s idle, proposal-width scaling transformed the decode bottleneck. On one fixed 8K prompt with 64 output tokens, blend 0.5, 1024-token repair, confidence ratio 10, fast mismatch bypass, and bonus commits, increasing k from 4 to 32 raised end-to-end effective throughput from 15.57 to 26.00 tokens/s. At k=32 it accepted 63/63 draft proposals, made two verifier forwards, reproduced all 64 native-8B tokens, and delivered 43.19 decode-compute tokens/s after excluding only cache initialization, versus 52.92 for native 8B and about 15 for native 32B. The naive 64/(total-TTFT) value is not reported as streaming TPS because TTFT includes the first verified 32-token block.
- 2026-08-31: exact suffix repair is non-monotonic, so it must be selected empirically rather than assumed. On the same prompt at k=32, zero repair degenerated and 512 repair diverged. Repair widths 128, 256, 768, and 1024 all reproduced native-8B output. Repair 256 was the best one-prompt point at 1.440 s TTFT, 2.206 s total, 29.01 end-to-end tokens/s, 43.62 decode-compute tokens/s, and 63/63 accepted proposals. An adaptive first block is now being tested to reduce its block-induced TTFT before four-prompt confirmation.
- 2026-08-31: the four-prompt, three-repetition promotion falsified repair 256. Adaptive widths 4→8→16→32 reduced median TTFT to 0.902 s and remained deterministic, but only prompt 0 reproduced native 8B; prompt 2 fell into a repeated-token continuation in all three repetitions. Aggregate mapped acceptance was 684/819, median total latency 3.336 s, and median effective throughput 19.32 tokens/s. This configuration is rejected despite its speed. A draft-top-2 guard was added so a high-margin mapped token cannot override the draft unless the draft itself ranks that token among its top two; the original unguarded behavior remains the default for reproducibility.
- 2026-08-31: the draft-top-2 guard removed the repeated-token failure on all four inspected prompts. With 256 repaired suffix tokens and constant k=32 it delivered median 1.442 s TTFT, 2.895 s total, 22.11 effective tokens/s, and 29.68 decode-compute tokens/s. It was 2.08x faster end to end than native 32B-FP8 (10.61 tokens/s), but only 52% of native-8B decode-compute throughput. It accepted 247/339 proposals and reproduced native 8B on one of four prompts; the other three continuations remained coherent but are not labeled native-8B or native-32B quality.
- 2026-08-31: increasing exact suffix repair from 256 to 1024 did not improve the rank-guarded frontier. Median mapped TTFT rose from 1.442 to 1.680 s and total latency from 2.895 to 3.211 s, while proposal acceptance changed only from 247/339 to 246/369. The next experiment therefore keeps repair 256 and sweeps a rank-1 guard plus stricter rank-2 confidence thresholds. Rank 1 is an exact native-8B behavior control; stricter rank 2 tests whether rare high-confidence mapped corrections can preserve the measured task-quality gain without destabilizing free generation.
- 2026-08-31: raising the draft-top-2 confidence threshold from 10 to 25 produced the strongest cross-scale runtime point so far. Across four 8K prompts it accepted 250/279 proposals, made ten verifier forwards for 256 committed tokens, and reached median 40.54 decode-compute tokens/s, 27.59 end-to-end tokens/s, 1.443 s TTFT, and 2.324 s total latency. This is 95.8% of native-8B decode-compute throughput and 2.61x native-32B effective throughput; median total latency is 61.6% lower than native 32B. Two outputs exactly matched native 8B, a third shared 61/64 tokens, and the fourth diverged at token seven but remained coherent on inspection. This passes the speed objective and the gross-coherence screen, but target-relative continuation likelihood and repeated-run stability remain promotion gates.
- 2026-08-31: threshold 100 improved both speed and the target-relative quality proxy. It accepted 251/277 proposals, needed nine verifier forwards for 256 committed tokens, reached 43.18 decode-compute tokens/s and 28.84 end-to-end tokens/s, and retained 1.444 s TTFT. That decode rate is 102.3% of the matched native-8B rate (42.19 tokens/s), while end-to-end throughput is 2.71x native 32B-FP8 and total latency is 63.1% lower (2.219 versus 6.013 s). Three of four outputs were token-exact to native 8B and the fourth was coherent but diverged at token seven.
- 2026-08-31: a separate full-context scoring pass evaluated those saved free-running continuations under the pinned native Qwen3-32B-FP8 model. Mean continuation NLL was 0.7697 for the mapped policy versus 0.8008 for native 8B and 0.5400 for native 32B, a 3.89% reduction relative to native 8B. This is direct target-model evidence that the one changed continuation moved toward 32B behavior, but it is a four-prompt model-relative proxy rather than a human quality judgment. A four-prompt, three-repetition timing run is now the final stability gate.
- 2026-08-31: the final three-repetition matrix confirmed deterministic behavior and a robust native-32B speedup. Across 12 mapped runs, median TTFT was 1.457 s, total latency 2.249 s, end-to-end throughput 28.46 tokens/s, and decode-compute throughput 42.42 tokens/s. The matched native-32B medians were 1.836 s, 6.129 s, 10.44 tokens/s, and 14.91 tokens/s; native 8B reached 0.313 s, 1.539 s, 41.59 tokens/s, and 52.22 tokens/s. The mapped method therefore delivered 2.73x native-32B end-to-end throughput, 63.3% lower total latency, 20.6% lower TTFT, and 81.2% of native-8B decode-compute throughput. Proposal acceptance was 753/831 (90.61%), and 9/12 runs exactly matched native 8B. All repetitions were deterministic.
- 2026-08-31: a max-first backoff scheduler was implemented and tested to reduce wasted work after prompt 4's early rejection. It preserved the first three prompts but made the difficult prompt worse: seven verifier calls, 3.920 s total, and accepted prefixes [7, 8, 16, 5, 6, 12, 4], versus three calls, 2.862 s, and [7, 31, 24] for constant k=32. The backoff scheduler is retained as an opt-in research control but rejected for this policy. Constant k=32 remains final.
- 2026-08-31: final audit closure corrected the quality requirement from a general claim to the observed four-prompt native-target NLL result. The results bundle now retains the exact prompts, benchmark command, one-warmup/three-repetition design, both H100 identities, benchmark code commit, model/config/mapper hashes, and a complete validation log. The pinned real-KV suite passed 558 tests. The 517 MiB mapper remains hash-pinned on the experiment host rather than duplicated in Git, and the report states this reproducibility constraint explicitly.
