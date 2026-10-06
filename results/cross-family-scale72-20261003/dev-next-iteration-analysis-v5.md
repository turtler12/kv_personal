# Development next iteration: preserve the ridge affine map

## Decision

Run one development-only Llama 3.1 8B → Qwen2.5 72B candidate that freezes the
FP64 ridge affine parameters (`weight`, `bias`) and trains only the rank-64
residual parameters (`down`, `up`). Keep the V7 learning rate, data, steps,
captures, ridge procedure, evaluation protocol, and acceptance gates unchanged.
Use fresh captures, a fresh ridge fit, and a fresh AdamW optimizer; inherit no
checkpoint or stage output.

## Evidence

Increasing the residual rank from 64 in V7 to 128 in V9 did not improve the
selected development result. Sparse exact recall was 60/64, 62/64, 61/64, and
60/64 for V7 at 1K, 2K, 4K, and 8K. V9 selected step 384 and scored 60/64 at
all four lengths. Both campaigns were independently validated and rejected;
neither ran a final evaluation.

The original-host CPU mapper-drift diagnostic provides a narrower hypothesis.
At V7 step 384, 98.494% of squared parameter drift was in the affine path:
affine drift L2 was 1.91937 versus residual drift L2 0.23734. Relative L2 drift
was 0.005466 for the affine weight and 0.001461 for the residual down matrix.
This parameter-space evidence does not prove causation, but it makes preserving
the ridge solution a cleaner one-factor test than increasing rank again.

## Frozen comparison

- Parent: campaign-v7, rank 64, learning rate `7.5e-6`.
- Change: optimizer parameters become `down` and `up`; `weight` and `bias` stay
  fixed after the fresh FP64 ridge fit. Static normalization and layer-selection
  buffers also remain immutable.
- Unchanged: all five frozen data files, 512 original training rows plus the
  same 512 derived counterfactual contexts, source and target models, context
  lengths, 512 steps, loss weights, precision, placement, controls, timing
  accounting, checkpoint selection, and development gates.
- Comparison evidence: campaign-v9 is retained only as a rejected rank-128
  comparison. No V9 checkpoint or training state enters this candidate.

The candidate may proceed to a fresh final set only if it passes every frozen
development gate. Until then, results describe synthetic eight-record box
recall, with 2K–8K as context-length extrapolation beyond the 1K training
range. They do not establish general-language capability or deployment quality.

## Bound evidence

- V7 independent development audit SHA-256:
  `be4d1a504667c37b197861a5d3b5d0e4d8d2aa7e42365c2b7260607a60ae54f9`
- V9 independent development audit SHA-256:
  `5e5e282b73b9a641c1466d9e944a7500ad5a82e0c4bcc7516f720559292a44c6`
- Independent mapper-drift audit SHA-256:
  `cbed8968fe6671fe5c1028cbeae224096ef9d41871d028e49a61b21ef9c5b9b8`
