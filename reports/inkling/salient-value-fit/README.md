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


## Repeat on the timed distilled parent

The identical experiment was repeated with the frozen `compact-grid-distilled-v4` parent (index `1e2b69f821a66ee16266a33f5f981ad099d3b141f6ebe9ce408f03b294ba55ff`) and its exact `projection-student-v4` source. It finished in 83.54 CPU seconds. The uniform residual failed the held-out improvement gate: mean NMSE increased from **0.196851 to 0.202221 (+2.73%)**; worst-decile mean increased from **0.927305 to 0.951665**. The salience arm was worse still at **0.204606** mean. Neither distilled residual is nominated for QA.

[Distilled raw result](distilled/result.json), [comparison](distilled/comparison.json), and [contract](distilled/contract.json) preserve all 32 rows and source hashes. Candidate and frozen execution code R2 siblings are `salient-distilled-ablation` and `salient-distilled-code`, under the same research prefix. Both completed download-readback checks: 41 and 1,447 matching files, respectively. The prior genuine run is pinned by its archived execution source and commit `debae4d5d`; the current fitter adds an explicit checked distilled-source argument.

## Optional downstream QA staging

Two positive candidates are staged in this order: the independently trained `anchor-refresh-matched` candidate, then the genuine uniform refit `grid-genuine-uniform`. The failed distilled residual is excluded. The source root on each host is `/home/ubuntu/inkling-uniform-supplement-20261210`. There are two cases of 12 original questions, each with its original 2,048-token generation budget, and 192 SHA-verified TP8 tensor files (8,639,990,720 bytes). No serving speed is inherited by amended weights.

The [genuine-only state proof](supplement/genuine-uniform-state-proof.json) verifies signed-BF16 bit equality of **26,880** local/convolution/key groups and **768** native value openings. Only the **768** translated global value groups change. Parent and candidate plans have exactly matching inputs and budgets; their sole metadata difference is an explicit ledger item count. The inherited decoder is preflighted with the original-position anchor-refresh case first and the compact genuine case second.

[Inkling readiness](supplement/inkling-ready.json) is a staging receipt, not authorization or evidence of a GPU run. The sole scheduler may grant at most one host with a hard 17:44 UTC cutoff. Inkling becomes eligible only after its official700 run releases and its GPUs are empty; the protected nine-case queue on DeepSeek may continue independently. DeepSeek becomes eligible only after its own protected Dev100 and nine-case queue release. Runtime source, rank files and native paired controls are packaged under R2 sibling `uniform-supplement-qa-package`; host-specific answers, if generated, belong under `uniform-supplement-qa/{host}/answers`.

The package download-readback verified **1,050 matching files, zero differences at 16:58:25 UTC**; four host-condition control files were re-frozen and separately verified at **16:58:46 UTC**. Inkling’s final ready SHA256 is `836ca836d1dba9a7f3ba6baa9ed4c296dbf478cf861c648c84223538881cbec4`. These are preparation checks, not completed QA.

[DeepSeek readiness](supplement/deepseek-ready.json) independently passed all 192 tensor/receipt hashes and the actual CPU decoder preflight. Its final ready SHA256 is `ff3b1285f07736e6f45f6aabafe1f2ec4e2b7c128b3d20ac60609ad14db65f98`. Neither readiness check launched a GPU controller or publisher. The [archive receipt](supplement/archive-verification.json) records the verified package snapshot.

## Completed downstream development check

Both supplementary candidates completed on DeepSeek before the hard cutoff. `grid-genuine-uniform` scored **3/12**, exactly the same per-item scores as its frozen `grid-query-true` parent. The separate `anchor-refresh-matched` candidate also scored **3/12**. All three have six capped answers. Native Mini and Small each scored **10/12** on these unchanged inputs. Thus the uniform residual’s 3.62% calibration readout gain did **not** improve actual answer quality on this reused development set. Neither new candidate is promoted.

[Actual paired outcome receipt](supplement/actual-development-outcomes.json) pins all answer files, original input hashes, generated lengths, scores, native controls and clean release. Candidate answer packages passed R2 download-readback at **17:41:54** and **17:43:50 UTC**. GPU execution exited successfully at **17:43:48.509 UTC**, with no GPU processes remaining. Both complete answer directories are installed in the canonical local `inkling-results/2026-12-10/hillclimb/replication-dev12/answers/` layout.
