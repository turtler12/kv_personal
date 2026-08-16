# Ridge plus quadratic residual: held-out result

## Verdict

A low-rank quadratic residual **does add useful nonlinear correction after the frozen ridge mapper**, but the complete adapter still fails the strict KV-transfer promotion gate.

| Preregistered decision | Result |
|---|---:|
| Statistical add: paired 95% CI entirely below zero | **GO** |
| Practical add: statistical pass and at least 5% lower KL than ridge | **GO** (10.8%) |
| Strict promotion: at least 80% total gap recovery | **NO-GO** (48.8%) |

![Held-out result](ridge-plus-quadratic-result.png)

Every KL value in the graph is measured against **actually prefilling the Thinking target model on the same prompt**. That exact target-prefill oracle is therefore KL = 0 by definition and is now shown explicitly in the left panel. The “actually mapped cache” bar is the target model decoding from the frozen ridge-mapped cache instead of its native prefill cache.

The plotted quantity is KL between the target model's rollout distributions under the candidate cache and under exact target prefill. It is not a direct elementwise KL between cache tensors.

## What was tested

The frozen k=8 ridge mapper first produces a target-space cache vector:

\[
z = W(x).
\]

The candidate then adds a factorized quadratic residual:

\[
\hat z = z + Q(z), \qquad Q(z) = ((zA) \odot (zB))C.
\]

- **x** is the source Instruct KV-cache input consumed by the frozen k=8 ridge mapper.
- **W(x)=z** is the ridge-aligned cache vector in the Thinking model's target space.
- **A** and **B** project `z` into two learned rank-r latent vectors.
- Their elementwise product creates multiplicative, second-order interactions.
- **C** projects those interactions back into the target cache dimension.
- **C was initialized to zero**, so training began at the exact frozen-ridge baseline.
- The residual was applied independently per target layer, KV head, and cache kind. Keys used the target-RoPE-aware path frozen in the protocol.

This is specifically **W(x) + Q(W(x))**. It is not an unrestricted quadratic map over the full concatenated raw k=8 source representation.

## Frozen selection and held-out evaluation

The protocol was frozen before ridge-plus-quadratic measurements. Six FineWeb-Edu pilots compared ranks `{2, 8, 32}` and learning rates `{3e-4, 1e-3}`. The preregistered rule selected:

- rank: **2**
- learning rate: **1e-3**
- step-40 validation KL32: **0.027466**

The selected configuration was reinitialized at exact ridge identity, trained for 200 steps on 64 FineWeb-Edu samples with 16 validation samples, and evaluated once on 28 fresh WikiText chunks 29–56.

## Independent statistics

| Candidate | Mean KL32 | SE |
|---|---:|---:|
| Exact Thinking target prefill (oracle) | **0.000000 by definition** | 0 |
| Direct Instruct cache reuse | 0.068887 | 0.002743 |
| Actually mapped cache, frozen k=8 ridge \(W(x)\) | 0.039577 | 0.002739 |
| Mapped cache + rank-2 quadratic \(W(x)+Q(W(x))\) | **0.035304** | 0.002837 |

Paired quadratic-minus-ridge result on the same 28 chunks:

- mean difference: **−0.004272 KL32**
- paired 95% t CI: **[−0.006518, −0.002027]**
- two-sided paired t-test: **p = 0.000569**
- per-chunk outcomes: **21 improvements, 1 tie, 6 regressions**
- relative KL reduction from ridge: **10.80%**
- total direct-to-oracle gap recovery: ridge **42.55%**, quadratic **48.75%**

The 80% strict gate would require KL32 at or below **0.013777** on this window. The observed **0.035304** remains far above it.

## Interpretation

The quadratic term was **not irrelevant** in this ridge-plus-residual test. It removed a statistically reliable and practically meaningful part of the error that remained after linear alignment. That supports the narrow claim that the ridge-aligned cache contains useful pairwise nonlinear structure.

It also did not solve transfer. More than half of the direct-to-oracle trajectory gap remains. The result supports using the quadratic term as an incremental adapter, not promoting the cache-transfer method as trajectory-equivalent.

This experiment measures oracle-forced trajectory KL. It does not establish judged answer quality or production latency.

## Integrity and separation checks

- Immutable experiment code: `080fb1174cb109d87ec5e4848e6be7d1627d7746`
- Frozen mapper SHA-256: `d30d77e86b3f98891a12847c230d5f59f9486794427ec97c19bf6c1061fe8eb7`
- Full remote `SHA256SUMS`: passed before compact retrieval
- Retrieved non-checkpoint files independently verified: **50**, mismatches: **0**
- FineWeb train/validation overlap: **0**
- FineWeb residual data / 100-sample ridge calibration overlap: **0**
- Train or validation / held-out WikiText overlap: **0**
- Held-out IDs are exactly chunks **29–56**, disjoint from prior windows 1–28 and 100–127
- Pilot selection recomputation matches the frozen selection rule

Large `.pt` checkpoints remain on the H100 host and were intentionally excluded from the compact repository artifact. Raw per-sample rows, manifests, pilot outputs, logs, protocol, analysis code, and figures are retained here.

## Reproduce the analysis

```bash
python results/kv-transfer/qwen3-4b-ridge-quadratic-residual-20260816T020630Z/analyze.py
```
