# Ridge + rollout-residual functional benchmark

## Decision

**Weak positive on prompt-memory evidence, but no demonstrated behavioral-fidelity gain over static ridge.** The ridge + NN cache raised exploratory mean answer evidence from 91.9% to 96.2% and complete evidence from 90.0% to 92.5%. However, only five of 40 paired cases changed, the paired 95% interval includes zero, first-token agreement was unchanged, and continuation-token agreement was essentially unchanged. This is not a promotion result.

![Functional comparison](ridge-nn-functional-comparison.png)

## Protocol

- Direction: `Qwen3-4B-Instruct-2507 -> Qwen3-4B-Thinking-2507`
- Candidate: frozen k=8 static ridge mapper plus the selected rank-8, step-80 rollout-trained linear residual
- Residual checkpoint SHA-256: `76b13ca0ea521393a685a511a1c7d5c21b59c6268222092c2e607535e85bd128`
- Mapper SHA-256: `d30d77e86b3f98891a12847c230d5f59f9486794427ec97c19bf6c1061fe8eb7`
- Code commit: `b439765`
- Benchmark: 40 cases, five per capability, greedy decoding, 512-token maximum
- Hardware: NVIDIA H100 80GB
- Arms: target-native, direct reuse, static ridge, ridge + NN, and no context
- The 160 baseline rows are byte-equivalent to the previously verified run after removing the three newly added residual-provenance fields. Only the 40 `ridge_nn` rows were newly generated.

## Main results

| Cache path | Mean answer evidence | Complete evidence | Floor-normalized mean retention | First-token agreement | Continuation agreement |
|---|---:|---:|---:|---:|---:|
| Target native | **99.4%** | **97.5%** | — | — | — |
| Ridge + NN | **96.2%** | **92.5%** | **96.7%** | 62.5% | 6.31% |
| Static ridge | 91.9% | 90.0% | 92.0% | 62.5% | **6.39%** |
| Direct reuse | 91.9% | 90.0% | 92.0% | 62.5% | 3.45% |
| No context | 5.6% | 5.0% | — | 45.0% | 1.50% |

Relative to static ridge, ridge + NN changed mean evidence by **+4.375 percentage points**. The paired normal 95% interval is `[-2.83, +11.58]` points. It improved three cases, worsened two, and tied 35. Complete evidence improved by one case, from 36/40 to 37/40.

The nonzero evidence changes were:

- recovered `reasoning_02` and `end_task_quality_04` from 0 to 1
- improved `semantic_recall_03` from 0.75 to 1
- reduced `semantic_recall_01` and `semantic_recall_04` from 1 to 0.75

## Behavioral fidelity

Ridge + NN did **not** improve the native-trajectory metrics on this free-generation benchmark:

- First-token agreement was identical to ridge on every case: both matched native on 25/40.
- Mean native continuation agreement was 6.31% versus 6.39% for ridge, a paired delta of `-0.074` percentage points with 95% interval `[-1.19, +1.04]` points.
- Exact response agreement with native was 0% for both.

This contrasts with the earlier oracle-forced KL32 result, where ridge + NN reduced KL32 by 11.1%. The functional run therefore does not show that the KL gain transfers to freerunning trajectory matching.

## Strict-score limitation

The original strict task scorer remains invalid as an end-quality comparison for this Thinking checkpoint. Native Thinking itself truncated 35/40 cases and passed only 4/40. Ridge + NN passed 3/40 versus 4/40 for ridge, but that difference primarily reflects whether generation reached the requested output form within 512 tokens, not prompt memory.

Answer evidence is also exploratory and post-hoc. It searches the full reasoning trace and has a measured 5% complete-evidence false-positive floor in the no-context arm. With only five changed cases, the apparent memory improvement needs a larger, prospectively scored benchmark.

## Verification

- Public `functional_benchmark validate` passed all 40 cases.
- Public `functional_benchmark evaluate` regenerated `functional-report.json` exactly from all 200 rows.
- All variants contain exactly 40 rows with identical case/token hashes.
- Every row records the selected checkpoint SHA-256 and step 80.
- Standalone `independent_recheck.py`, which imports no project scorer, reproduced every central metric, the paired intervals and case changes, and exact prior-baseline identity.
- Remote focused test suite passed: 69 tests; Ruff passed.
- Remote and retrieved result SHA-256: `c150d5b53eea83188c4c0af71b3c31d28c800594904f640f063986dd628146a7`.

## Reproduce analysis

From the repository root:

```bash
python \
  results/kv-transfer/qwen3-4b-ridge-nn-prompt-memory-20260816T014500Z/independent_recheck.py
PYTHONPATH=research python \
  results/kv-transfer/qwen3-4b-ridge-nn-prompt-memory-20260816T014500Z/make_report.py
```
