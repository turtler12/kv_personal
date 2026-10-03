# Independent gradient-audit design review

## Verdict

`REQUEST_DESIGN_REPAIR` before freezing the no-update audit. The TRAIN-only,
no-update boundary is sound, but the proposed decision logic does not directly
test the known objective/gate mismatch and overstates what raw gradient cosines
say about optimizer updates.

## 1. The equal-weight CE+KL optimum is not the native teacher

For one scored token, let `P` be the frozen native distribution, `Q` the mapped
distribution, and `y` the observed gold token. Ignoring constants,

```text
CE(y,Q) + KL(P || Q)
= -log Q_y - sum_i P_i log Q_i
= -sum_i (P_i + 1[i=y]) log Q_i.
```

Under `sum_i Q_i = 1`, the unique unconstrained optimum is

```text
Q*_i = (P_i + 1[i=y]) / 2.
```

The implementation uses matching per-token normalization: CE averages the 64
labels, while `kl_div(..., reduction="batchmean") / 64` averages the same 64
token distributions. The formula therefore applies exactly before the cache
term. Unless the native teacher is already one-hot on the observed token, the
objective's output-space optimum differs from `P` and has positive
`KL(P || Q*)`. Natural article tokens can have low native probability, making
this more than a theoretical corner case.

The audit should prospectively record, per token and then with the frozen
case/bucket reduction:

- native gold probability `P_y`;
- `KL(P || (P + onehot(y))/2)`;
- the corresponding CE and equal-weight CE+KL values; and
- whether the analytic KL floor is above the frozen `0.02` diagnostic gate.

This directly tests objective/gate coherence. A threshold requiring negative
total-parameter cosine on 24/32 cases is neither necessary nor sufficient for
that conclusion because the adapter Jacobian can rotate, suppress, or aggregate
the output-space conflict.

## 2. Keep gradient cosines descriptive

The component gradients remain useful for locating where the conflict reaches
the adapter. Report total and groupwise cosines, but do not use the proposed
`24/32` and median `-0.10` rule as the sole authorization for the matched
objective contrast. Add output-logit gradients (`Q-onehot(y)` and `Q-P`) as a
separate, exact reference. Parameter-space cosines then describe transmission
through the frozen representation rather than defining whether the two losses
have different targets.

Global clipping preserves the combined raw-gradient direction, but AdamW does
not: adaptive moments, per-coordinate scaling, and decoupled weight decay alter
the actual parameter update. The audit has no optimizer-state reconstruction.
Its cache-gradient ratio therefore measures **pre-optimizer objective-gradient
influence**, not how much the term steers the actual update.

## 3. Repair the zero-gradient execution rule

Unequal mapped and native prefix content guarantees a positive gradient of the
normalized squared error with respect to the mapped content itself. It does not
guarantee a nonzero gradient with respect to every adapter parameter, or even a
nonzero total parameter gradient, because the mapping Jacobian may be locally
zero or orthogonal to the residual.

Require a positive finite **mapped-content** MSE gradient as execution evidence.
Treat a zero adapter-parameter MSE gradient with nonzero content residual as a
scientific dead-path observation, not an execution failure. Continue requiring
finite gradients and exact graph connectivity throughout.

## 4. Smallest useful execution

Retain the fresh 32-case TRAIN-only cohort and both frozen checkpoints. For each
case, one detached native teacher forward can supply `P` and native prefix
content for all three component evaluations; only the mapped forward/graph must
be recomputed separately for CE, KL, and cache MSE. Persist sufficient statistics
for norms and pairwise dot products rather than three full GPU gradient copies.

The most direct later matched contrast, if the analytic audit shows the frozen
KL target is incompatible with the equal-weight objective, is the already
proposed unchanged objective versus `KL + 0.02*MSE`, with fresh TRAIN and fresh
DEV data and all existing controls and gates. The audit and any contrast remain
diagnostic only: no quality certification, promotion, or route qualification.

