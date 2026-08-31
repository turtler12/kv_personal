# B2 overnight KV-transfer speculative optimization

## Goal

Improve the verified B1 two-H100 speed-quality frontier for Qwen3-8B → Qwen3-32B-FP8 mapped-cache speculative decoding. Promote only results that are measured with free-running outputs, compared with both native baselines, repeated on held-out prompts, and fully reproducible.

## Starting checkpoint

B1 final policy:

- 8B prompt prefill on GPU 0.
- 50/50 direct-plus-ridge KV mapping into the 32B-FP8 cache on GPU 1.
- Exact target recomputation of the newest 256 prompt tokens.
- Constant 32-token proposals.
- Mapped/draft confidence-ratio threshold 100 with draft-top-2 guard.
- Known-mismatch bypass and bonus commits.

Verified B1 medians over four approximately 8K-token prompts and three repetitions:

| Method | TTFT | Total | End-to-end TPS | Decode TPS | Native-32B NLL |
|---|---:|---:|---:|---:|---:|
| Native 8B | 313 ms | 1,539 ms | 41.59 | 52.22 | 0.8008 |
| B1 mapped 8B→32B | 1,457 ms | 2,249 ms | 28.46 | 42.42 | 0.7697 |
| Native 32B-FP8 | 1,836 ms | 6,129 ms | 10.44 | 14.91 | 0.5400 |

B1 accepted 753/831 proposals (90.61%), matched native 8B in 9/12 runs, and matched native 32B in 0/12. Its NLL improvement over native 8B came from one of four policy-selected prompts, so this is a preliminary model-relative quality signal rather than a general quality result.

## Baseline bottleneck decomposition

Median or mean phase measurements from the final B1 artifact:

- 8B source prefill: 310 ms.
- Cache transfer and map: 178 ms.
- Exact 256-token target suffix repair: 164 ms.
- Boundary decode: 88 ms.
- Draft proposal work: median 1,222 ms.
- Target block verification: median 178 ms.
- Target rollback/replay: median 68 ms.
- Draft state synchronization: median 20 ms.

The three easy prompts accepted 189/189 proposals over three repetitions and required two verifier calls per run. The difficult prompt accepted 186/264 and required three verifier calls per run. The largest removable decode overhead is serialized verifier work on the second GPU while the draft GPU is idle. The largest TTFT costs are first-block drafting plus the 740 ms mapping/repair initialization path.

## Promotion gates

A B2 candidate must satisfy all applicable gates:

1. Preserve deterministic free-running output across repeated runs.
2. Report exact matches and common prefixes against both native 8B and native 32B.
3. Report native-32B continuation NLL, not coherence by inspection alone.
4. Improve at least one of TTFT, total latency, effective TPS, decode TPS, or target NLL versus B1 without an unbounded regression elsewhere.
5. Survive broader held-out prompts after policy selection.
6. Retain raw JSON, exact commands, model/config/mapper hashes, hardware, code revision, and failure notes.

## Experiment queue

1. **Optimistic next-block pipeline.** Overlap 32B verification of block `n` with 8B proposal generation for block `n+1`; reuse the speculative block only if block `n` is fully accepted, otherwise crop and discard. Disable bonus commits in the initial correctness gate.
2. **Small-first pipelined schedule.** Reduce TTFT with a short first block, then ramp immediately to 32 after acceptance.
3. **Policy calibration on held-out prompts.** Fit a lightweight mapped-versus-draft selector from margin, rank, and disagreement features, then freeze it before confirmation.
4. **Asymmetric K/V blend and repair.** Preserve stronger mapped keys while making values more conservative; select using free-running NLL and acceptance rather than cache cosine alone.
5. **Prompt-adaptive suffix repair.** Use boundary disagreement/confidence to select the smallest repair width that passes a frozen quality gate.
6. **Scale-up.** If an 8B→32B optimization promotes, apply it to 14B→32B and same-geometry FP8→BF16 controls.

## Live log

- 2026-08-31 06:42: campaign initialized. Both H100 80GB GPUs are idle with approximately 81 GB free each; 4.6 TB disk remains.
- 2026-08-31 06:42: B1 phase decomposition completed. The first implementation target is optimistic cross-GPU next-block pipelining because it can hide verifier latency without changing the selected model or mapping policy.
- 2026-08-31 06:54: asymmetric K/V blend sweep completed on the difficult fourth 8K prompt. Baseline key/value alphas 0.5/0.5 remained best at 2.854 s total, 22.43 effective tokens/s, 62/88 accepted proposals, and three verifier calls. Key alpha 1.0 with value alphas 0.25, 0.5, and 0.75 produced the same continuation and nearly identical 2.87-2.88 s latency. Key alpha 0.75 increased work to 61/114 accepted across four calls and 3.53-3.58 s total. All six policies diverged from native 8B at token 8 and from native 32B. Conclusion: this local asymmetric blend region does not improve either quality or speed; retain 0.5/0.5 and redirect effort to execution overlap and decision policy.
- 2026-08-31 06:59: optimistic next-block pipelining passed 36 focused CPU tests and a real two-H100 smoke. On an easy 8K prompt, serial and pipelined runs were deterministic and accepted 128/128 proposals over two repetitions. Pipeline reuse hit twice and overlapped 244 ms of work, but concurrent execution lengthened draft work by about 65 ms and verifier work by about 33 ms per run. Median total improved only 1.1%, from 2.169 s to 2.144 s (29.51 to 29.84 tokens/s), while the initial implementation incorrectly waited for the prefetched block before recording first commit.
- 2026-08-31 07:02: moved the first-commit timestamp ahead of the speculative prefetch wait and reran the same two-H100 smoke. Output remained deterministic with 128/128 acceptance, but median total regressed to 2.190 s and TTFT remained 1.497 s versus 1.451 s serial because concurrent work slowed the first target verification. Conclusion: the real end-to-end effect is within roughly ±1%; reject pipelining as a promotion candidate on this eager runtime and retain it only as an opt-in research control.
- 2026-08-31 07:02: created immutable selection and confirmation sets of eight 7,900-token prompts each from disjoint FineWeb-Edu documents beginning at pinned dataset offset 50,000. The manifest records 166 source documents, tokenizer/dataset revisions, split membership, and SHA-256 hashes. Policy selection will use only the first split; the confirmation split remains untouched until a candidate is frozen.
- 2026-08-31 07:09: ran the full public five-arm benchmark on all eight disjoint selection prompts. The B1 mapped policy had median 1,424 ms TTFT, 2,656 ms total, and 24.24 effective tokens/s with 496/670 draft proposals accepted. Native 8B measured 296 ms TTFT, 1,507 ms total, and 42.46 tokens/s; native 32B-FP8 measured 1,781 ms, 5,993 ms, and 10.68 tokens/s. Mapped output matched native 32B in 0/8 prompts. This broader selection split is materially harder than B1's four prompts and confirms that B1's speed gain over native 32B generalizes, while its native-32B behavioral fidelity does not.
- 2026-08-31 07:09: added an opt-in public `--arms` interface so policy sweeps can execute only the mapped arm while preserving the original full-arm default. Local and deployed focused validation passed 38 tests, Ruff, py_compile, and CLI checks. An initial sweep launch failed before model loading because the module needed both repository import roots; no experimental result was produced and the successful launch used `PYTHONPATH=$PWD/research:$PWD/research/router`.
- 2026-08-31 07:16: completed eight mapped-only policies on all selection prompts. Confidence thresholds 25, 50, 100, and 200 and draft-rank guards 2 versus 3 produced identical continuations, indicating that this gate is inactive for the observed decisions. Adaptive 8→32 preserved the B1 continuation exactly, reduced median TTFT from 1,424 to 958 ms (32.7%), and held total latency essentially flat at 2,648 versus 2,656 ms. Adaptive 16→32 reached 1,115 ms TTFT but regressed total latency to 2,765 ms; constant k=16 was worse at 2,898 ms. Increasing exact suffix repair from 256 to 512 tokens reduced acceptance from 74.0% to 70.7%, cut native-8B exact matches from 3/8 to 1/8, and slowed total latency to 2,959 ms. The adaptive 8→32 schedule is the first B2 promotion candidate; next test smaller first blocks and lower repair widths, then score frozen free-running continuations under the native target.
- 2026-08-31 07:22: eliminating exact target suffix repair produced a stronger Pareto candidate. With adaptive 8→32, repair=0 reached 795 ms TTFT, 2,584 ms total, and 24.77 tokens/s with 87.8% draft acceptance. Relative to the same-split B1 policy, this is 44.1% lower TTFT, 2.7% lower total latency, and 2.2% higher throughput. Its free-running continuation NLL under native 32B-FP8 was 0.8877, 5.4% lower than B1 mapped (0.9387) and 9.4% lower than native 8B (0.9800) on these eight selection prompts. This suggests that mixing an exact suffix with an approximate mapped prefix introduces a harmful state discontinuity; removing repair improves both speed and the target-relative quality proxy. The candidate is not yet confirmed because its policy was selected on these prompts and remains far from native 32B NLL 0.6390.
- 2026-08-31 07:32: repeated the frozen no-repair adaptive 8→32 policy three times on eight untouched prompts after one excluded warmup. All 24 runs per arm were deterministic. Mapped medians were 790 ms TTFT, 2,346 ms total, and 27.28 tokens/s with 87.11% acceptance, versus native 8B at 296 ms, 1,485 ms, and 43.10 tokens/s and native 32B-FP8 at 1,782 ms, 5,967 ms, and 10.73 tokens/s. Thus the candidate confirmed a 55.7% TTFT reduction, 60.7% total-latency reduction, and 2.54× throughput versus native 32B, while remaining 58.0% slower end-to-end than native 8B. The quality gain did not generalize: mapped native-target NLL was 1.1192 versus native 8B 1.1099 (0.84% worse) and native 32B 0.6953. Mapped output matched native 8B in 6/24 runs and native 32B in 0/24. Per-prompt NLL effects ranged from -0.461 to +0.330, with no monotonic relationship to proposal acceptance. Conclusion: promote the speed result, reject a general quality-improvement claim, and continue mapping-policy work on the original selection split before opening a new confirmation split.
- 2026-08-31 07:37: swept no-repair mapping modes on the original selection split with the adaptive 8→32 schedule. Direct mapping was the speed Pareto point at 664 ms TTFT, 2,518 ms total, 25.43 tokens/s, 87.1% acceptance, and native-target NLL 0.8582. Ridge reached 797 ms, 2,863 ms, 22.40 tokens/s, and NLL 0.8671; 25%, 50%, and 75% direct/ridge blends did not dominate direct. The 75% blend had the lowest selection NLL, 0.8456, but was slower at 2,644 ms. Freeze direct as the primary speed policy and require a new untouched confirmation before promotion.
- 2026-08-31 07:39: the first real recovery-overlap run incorrectly reported zero overlap events because the public mapped arm did not propagate the opt-in flag into `run_speculative_greedy`; the cached-native arm did. This is an integration failure, not an efficacy result. Added public-arm regression coverage and patched propagation before rerunning any claim-bearing GPU comparison. A second final-confirmation prompt build also stopped safely when decoded text preserved the requested token count but normalized token identities; the builder now records exact-ID roundtrip status and rejects only length changes, which is the actual benchmark constraint.
- 2026-08-31 07:43: the corrected recovery-overlap run exercised 30 events, reused 28 prefetched draft blocks, discarded two stale blocks, and overlapped 3,546 ms of summed cross-device work. It preserved all eight serial continuations exactly. Median total latency improved modestly from 2,517.6 to 2,500.5 ms and effective throughput from 25.43 to 25.60 tokens/s; TTFT was unchanged at 664 ms. This is a real but small 0.68% selection-split gain, so the flag advances only as part of the frozen direct-mapping candidate and needs repeated untouched confirmation.
- 2026-08-31 07:43: built a second untouched eight-prompt final-confirmation split from 74 FineWeb-Edu documents beginning at offset 60,000. It has no source-document overlap with either prior B2 split, eight unique physical prompt lines, and realized lengths from 7,886 to 7,897 tokens. The streaming dataset library crashed during interpreter teardown after atomically writing and hashing the complete artifacts; independent retrieval verified the prompt count, SHA-256, token band, uniqueness, and document disjointness. Frozen primary policy before opening results: direct mapping, no suffix repair, adaptive 8→32 proposals, confidence ratio 100/rank 2, fast mismatch path, bonus commits, and authoritative recovery overlap.
- 2026-08-31 07:50: the frozen direct/no-repair policy passed the second untouched eight-prompt, three-repeat confirmation for speed and a narrow target-likelihood gain. The serial policy measured 661 ms TTFT, 2,527 ms total, and 25.34 tokens/s. Native 8B measured 296 ms, 1,495 ms, and 42.82 tokens/s; native 32B-FP8 measured 1,783 ms, 6,001 ms, and 10.67 tokens/s. Paired prompt medians give a 2.38× geometric-mean total-latency speedup and 2.70× TTFT speedup versus native 32B, with all eight prompts faster. The mapped continuation NLL was 0.8270 versus 0.8430 for native 8B, a 1.90% improvement on this split, but remained 30.1% worse than native 32B at 0.6354. It matched native 8B in 6/24 runs and native 32B in 0/24. Together with the first confirmation split, where mapped NLL was 0.84% worse than 8B, this supports only a small and heterogeneous quality effect, not general 32B fidelity.
- 2026-08-31 07:52: a matched uncontended serial control rejected authoritative recovery overlap as a runtime optimization. Although overlap preserved every token and recorded 93 events with 87 reused proposals, it was slower on every prompt: serial median total was 2,527 ms versus 2,829 ms with overlap. The geometric-mean serial/overlap ratio was 0.932 with prompt-bootstrap 95% interval [0.878, 0.969]. GPU contention dominates the theoretical overlap benefit in this eager implementation. The final promoted 8B policy therefore disables recovery overlap.
