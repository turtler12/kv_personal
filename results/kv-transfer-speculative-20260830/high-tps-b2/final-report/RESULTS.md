# B2 final report

## Scope and claim boundary

This report uses saved artifacts only. Fixed-width task accuracy and long-context throughput come from **separate datasets** and are not pooled or treated as paired. Mapping mode `direct` means normalized-depth nearest-layer KV copy; learned mapper coefficients and `mapping_alpha` are not applied.

**Confirmed operating point:** the approximate mapped decoder retained a favorable task-accuracy point estimate while delivering higher long-context throughput, lower TTFT, and lower total latency than native 32B BF16. It did **not** reproduce native-32B outputs and remained slower than native 4B.

## Strict-final task quality

| Arm | Correct | Accuracy |
|---|---:|---:|
| Native 4B | 89/128 | 0.6953 |
| Mapped 4B→32B | 96/128 | 0.7500 |
| Native 32B BF16 | 95/128 | 0.7422 |

Mapped minus native 4B: +5.47 percentage points (95% case-bootstrap CI [+0.00, +10.94]). Mapped minus native 32B BF16: +0.78 points [-3.91, +5.47]. This strict set contains 128 cases (hellaswag: 64, piqa: 64). On these short tasks the effective repair width averaged 19.11 tokens (range 4-32); this often repairs the entire short prompt and must not be interpreted as 8K-context target-state fidelity.

![Fixed-width task accuracy](figures/01_task_accuracy.svg)

## Long-context performance

- Versus native 4B: total-latency speedup 0.542× (95% prompt-cluster bootstrap CI [0.482, 0.611]); TTFT speedup 0.492× [0.435, 0.535].
- Versus native 32B BF16: total-latency speedup 1.177× (95% prompt-cluster bootstrap CI [1.045, 1.325]); TTFT speedup 2.636× [2.333, 2.866].

Median-of-prompt-medians throughput was 51.37 tok/s for native 4B, 28.21 tok/s for mapped transfer, and 23.70 tok/s for native 32B BF16. Thus mapped throughput was 19.0% above native 32B and 54.9% of native-4B throughput. The paired geometric-mean ratios correspond to 15.1% lower total latency and 62.1% lower TTFT than native 32B.

Native-target NLL was 0.5097 mapped, 0.5888 native 4B, and 0.3830 native 32B. Reference-minus-mapped NLL was +0.0791 versus native 4B (95% prompt-cluster CI [-0.0312, +0.1876]) and -0.1267 versus native 32B [-0.2601, +0.0133]. Positive favors mapped target likelihood.

![Long-context latency-throughput trade-off](figures/02_operating_point.svg)

![Paired latency speedups](figures/03_latency_speedup.svg)

## Exactness and acceptance

- Versus native 4B: 0/8 exact prompts; mean common prefix 0.38 tokens.
- Versus native 32B BF16: 0/8 exact prompts; mean common prefix 0.75 tokens.

Acceptance is **approximate mapped-verifier agreement**: 5286/6285 (84.11%). It is not task accuracy, native equivalence, or exact speculative decoding.

## Promotion gates

| Gate | Result |
|---|---|
| Task-accuracy point estimate above native 4B | Pass |
| Task-accuracy 95% lower bound above native 4B | Fail |
| Total-latency 95% lower bound faster than native 32B | Pass |
| TTFT 95% lower bound faster than native 32B | Pass |
| Throughput point estimate above native 32B | Pass |
| Native-32B exact output | Fail |

The final approximate speed-quality gate passed because the task-accuracy point estimate was favorable and the latency/TTFT confidence intervals cleared 1×. The stronger task-quality confidence gate did not pass because its lower bound was exactly zero, and the native-32B exactness gate failed. The result is therefore a confirmed **approximate operating point**, not exact target-model inference.

## Negative results

The earlier no-repair policy was fast but did not retain a quality improvement on its untouched split. The first repair-32 long-context run improved neither speed nor target NLL robustly. Asymmetric K/V blending, learned ridge/blends, eager optimistic pipelining, and larger proposal streaks did not dominate. Any speedup below 1×, task-accuracy deficit, non-exact output, or confidence interval crossing 1× above is a negative or inconclusive result and is retained rather than reframed. Target NLL is a model-relative proxy, not human quality.

## Scale-up

The direct 14B→32B scale screen used eight selection prompts and one timing run. Mapped median total latency was 2995.6 ms (1.978× versus native 32B-FP8, 0.594× versus native 14B), with target NLL 0.8562 versus 0.8695 native 14B and 0.6390 native 32B. It matched native 32B on 0/8 prompts. This is a selection-only speed screen, not confirmation, and it did not preserve native-target behavior. The final confirmed frontier therefore uses 4B→32B with repair 32; no result is generalized to an unmeasured model pair.

## Limitations

Small fixed prompt samples, prior schedule selection, sequential execution, hardware variability, and model-relative NLL limit generalization. Task accuracy uses the task mix stated above; HellaSwag is unnormalized full-choice likelihood rather than canonical `acc_norm`. Bootstrap resamples prompt clusters, not repeated timing rows. The mapped method uses two H100s while each native baseline uses one. No GPU inference was rerun for this report.

## Requirement-to-check matrix

| Requirement | Check | Status |
|---|---|---|
| Mandatory strict-final artifacts | Analyzer existence and selected-candidate resolution | Pass |
| Prompt independence | Exact-ID and content-hash disjointness | Pass |
| Prompt binding | Unique prompt hashes plus manifest binding | Pass |
| Determinism and NLL coverage | Complete arm/prompt/repetition grids and identical greedy token IDs | Pass |
| Configuration/policy | Status, direct mode, repair=32, schedule, arms | Pass |
| Exactness | Token-ID comparison to both native endpoints | Pass |
| Uncertainty | Fixed-seed prompt-cluster bootstrap | Pass |
| Provenance | Raw-byte SHA-256 for every consumed artifact | Pass |
| Figure contract | `validate.py`: exactly three white 900×520 SVGs | Pass |

## Provenance

`summary.json` records raw-byte SHA-256 for every consumed artifact. Run `python3 validate.py` to verify all hashes and output contracts.
