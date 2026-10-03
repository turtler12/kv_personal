# Native reference diagnosis v1

This is descriptive faultfinding on the retired cohort. It does not relabel,
rescore, subset, or change the official `insufficient-native-reference`
classification.

## Finding

I found no evidence of a label, answer-boundary, or template-construction bug.
The strongest explanation is a native-recipient limitation on the comparison
operation, with possible extra difficulty from filtering `eligible` rows among
`context` rows. Confidence: **high** that the frozen labels are correct; **medium
high** that the failure is reasoning/task difficulty rather than an unobserved
rendering defect.

- Every comparison label in `prepared-v4.json` equals the color attached to the
  maximum score among records with `candidate=true`, for both original and
  counterfactual variants. The answer seam and EOS geometry were already frozen
  and validated. In the 16 internal comparison directions, EOS argmax matched
  **16/16**, while answer-token argmax matched only **5/16**. This isolates the
  failure to answer choice rather than termination or output formatting.
- The same target and rendering path achieved **48/48** native exact+EOS on
  internal lookup, prose, and relation directions. A general tokenization,
  answer-label, or suffix failure is therefore unlikely.
- Comparison was already weak in optimization (**9/16**) and even on eight-row
  cases with no context distractors (**3/6** optimization; **1/6** internal).
  The internal wording change cannot be the sole cause.
- Difficulty is not monotonic in document length: internal comparison scored
  1/6 at 8 rows, 1/6 at 16 rows, and 3/4 at 32 rows. The sample is too small to
  infer a length effect.

Concrete examples:

- `routing-one-use-internal-validation-comparison-8-86be095dc49578b454581d62`
  contains only eight eligible rows. Original `azure=160` and counterfactual
  `coral=160` are the unique maxima, yet both native directions fail answer
  argmax while matching EOS. This rules out context-row filtering as a necessary
  cause.
- `routing-one-use-internal-validation-comparison-16-c3d18109de90fb63af1ff1c2`
  correctly labels original `ivory=174` and counterfactual `umber=174` as the
  maxima among eight eligible rows. Higher-valued rows are explicitly marked
  `class=context`; both directions fail. This is consistent with difficulty
  jointly filtering and comparing.
- `routing-one-use-internal-validation-comparison-32-c4017ea77cd6a6e513598781`
  correctly labels `umber=300` and `amber=300`; both pass despite many larger
  context scores. This prevents claiming a deterministic parser/template bug.

The diagnostic stores per-position match booleans, not the native predicted
token IDs or decoded wrong answers, so it cannot establish whether failures
select a context-row color, the runner-up eligible color, or another token.

## Recommended clean preflight

Before another routing study, predeclare several comparison template families
and a native-only qualification rule on a newly generated **calibration-only**
set. Save generated token IDs/text and per-answer-position top choices, require
the chosen family to meet the frozen native exact+EOS floor across record counts
and both variants, then generate a fresh disjoint optimization/internal cohort.
Do not reuse or subset these retired 64 cases. This separates native task
qualification from routing/training outcomes and directly reveals the error
mode that the current boolean-only evidence cannot distinguish.

## Bound evidence

- `corpus-v4.json`: `549174ecaf9f5aaf88595a87b962d5725162d0793efd7bc1a0c4b27f71b097a1`
- `prepared-v4.json`: `2e10d346de1c2278625548dc0b03b18853ed94b07643bb06abc0568ef3c098b6`
- `diagnostic/diagnostic.jsonl`: `884d1e84507f488bbcf991f5a69927faa2b6b0fc785b2d37756876e0b31c910e`
- `mechanism-comparison-v1.json`: `7ef485fffb5806ff72454ad4031e5fbce9ae68c2528b2ec35b8460c9ced95897`
