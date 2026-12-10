# Native-copy / tail-risk value correction

**Result: the salience-weighted objective did not beat its matched uniform control.** Both maps were fitted once on 128 documents and frozen before evaluating the 32 calibration documents. The uniform residual improved mean native-query readout error by 3.62% versus the parent; salience weighting improved it by 2.04%, but was worse than uniform on every calibration document. No GPU or answer-generation experiment was run.

## Matched experiment

- Parent: frozen `compact-grid-query-true`, using genuine Mini6 features. This is not the separate V-only checkpoint evaluated on official QuALITY100.
- Same 128 fit / 32 calibration documents and parent keys for both arms. Counts: fit 58 QuALITY train articles, 51 WikiText train, 19 legal; calibration 14/13/5 respectively. All 160 context hashes are unique. These calibration documents were used in prior parent experiments; they are reused diagnostics, not a fresh test set.
- Uniform arm: fit an affine value residual against relative squared native readout error.
- Salience arm: identical features, parameter count and ridge 0.2; multiply each training query-head loss by `1 + 4 * native_memory_mass * native_top8_slot_concentration * parent_error/(1+parent_error)`, then normalize weights within each document and bank/rank.
- The top-eight positions here are fixed compact slots after pooling native attention probabilities, not eight original tokens. No context is selected by salience, and no query labels or training weights are used at inference.
- Both residuals are folded into the existing 64 value matrices of 385×128. Added inference parameters/operations: zero. The full map still has 6,733,824 BF16 parameters, including its unchanged key matrices and Mini projection. No runtime speed claim is made.

## Held-out diagnostic results

Readout NMSE is squared output error divided by native output squared norm, floored at `1e-4`. Evaluation uses captured native Small queries, FP32 parent-key logit replay and BF16-rounded value caches. It is not a fresh live-kernel, student-query or downstream-answer test.

| Metric (lower is better) | Frozen parent | Uniform residual | Salience residual |
|---|---:|---:|---:|
| All query-head observations: mean | 0.177047 | 0.170647 | 0.173439 |
| All observations: 90th percentile | 0.546723 | 0.540429 | 0.547924 |
| Worst 10% observations: mean | 0.861285 | 0.839209 | 0.848409 |
| Concentrated native memory: mean | 0.311859 | 0.307046 | 0.311589 |
| Missed concentrated memory: mean | 0.361033 | 0.357586 | 0.361724 |
| Worst 10% document means | 0.240992 | 0.234936 | 0.237075 |

There are 73,728 query-head/bank/rank observations. The concentrated subset has 14,849 observations: native older-memory mass≥0.25 and top-eight-slot share≥0.5. The missed subset has 10,461: student probability on those native top slots is less than 25% of native allocation. Ten observations hit the low-energy floor. Keys are fixed, so neither arm improves attention allocation itself.

Uniform improves 30/32 document means. Its paired mean difference versus parent is −0.006400 (4,000 document-resampled bootstrap 95% interval [−0.007682,−0.005156]). Salience is worse than uniform on 32/32, with difference +0.002792 and interval [+0.002395,+0.003205]. These intervals quantify this reused calibration cohort only.

## Artifacts and verification

- Actual CPU fit and evaluation: 114.85s on eight allocated CPU cores, no CUDA, no network inside the training container. The container exited successfully.
- Three analytic tests passed: bounded finite weights, low-energy readout and input immutability, and worst-decile aggregation. First real fitting example additionally matched the existing readout implementation within `atol=rtol=2e-5`.
- [Full results](result.json), [paired comparison and domain breakdown](comparison.json), [frozen training contract](contract.json).
- Parent index SHA256: `1a483ad97a93ea297d6b5a8a22eaba21b83370daf3130b7c8bfdba9500389bfe`.
- Training manifest SHA256: `8dbbc86b374f236f5274a5f564de39933d6963e46279757c32a5b3290468c6c9`.
- Executed script SHA256: `ed880c0615dc83d453e03ee33989de9bc4fd3973f3c7d7c666af985af78a64a4`.
- Uniform weights SHA256: `cca8ba6e3bd77237b6da3bb980c69d769305de8328a778e16ed69cf59b094b5b`.
- Salience weights SHA256: `40bdfa7793c1ac7390d1493c69b8f86c3ec3c4bc46927cc748f130a70e30c1be`.
- Host candidate roots: `/home/ubuntu/quality-hillclimb-20261210/salient-value-ablation/{uniform,salient}`.
- R2 candidates and all 32 per-query diagnostic tensor files: `r2:onetriangle-research/inkling-2/mini-to-small/quality-hillclimb-20261210/salient-value-ablation`.
- Exact frozen execution source: same R2 prefix, sibling `salient-value-code`.

The salience candidate is not promoted. The uniform residual is retained as an untested downstream candidate; actual generated answers are required before attributing a retention gain.
