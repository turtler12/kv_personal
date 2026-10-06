# Next development experiment: lower learning rate for length adaptation

Status: prospective proposal; launch only after the completed length-adaptation-v1
results pass the repaired independent audit. The current development driver rejects
four frozen quality/control gates. The fresh final set remains unused.

The first length-adaptation run selects update64:496/512 short-context answers,
NLL0.1675737. Update96 falls to492/512 and0.1838446; update128 to491/512 and0.1855622.
The selected checkpoint has seen64 of128 training identities, with15/17/18/14
updates at1K/2K/4K/8K. The remaining64 updates add17/15/14/18 identities.
Thus the later loss of development accuracy occurs while completing coverage.
It does not by itself prove overfitting or identify the cause of individual errors.

The selected run improves sparse development counts from V13's63/61/60/57 to
63/63/61/59 of64 and removes the dense/sparse generated-output mismatch. However,
changed wrong-source controls at1K and4K remain14/16, and8K recall59/64 remains
below the frozen61/64 minimum. No quality or control requirement is relaxed.

Use a fresh `length-adaptation-src-v2` / `length-adaptation-v2` candidate on the
original209 host. The only scientific change from length-adaptation-v1 is AdamW
learning rate7.5e-6 →3.75e-6. Start again from the same immutable V13step1024
checkpoint, not the selected adaptation checkpoint. Freeze fitted affine weights,
normalization and layer mapping; train only the existing rank64 residual down/up.
There is no new ridge fit. Reload the parent and create fresh AdamW state after
an independent8K backward smoke.

Keep128 updates, all128 frozen training identities, exact1K/2K/4K/8K assignments,
order seeds202610041/202610042 and original/counterfactual contexts unchanged.
Require schedule/assignment/order hashes equal the completed v1 preparation.
Retain16 questions/32 supervised tokens per update, CE+0.05MSE, clipping1,
eps1e-6, weight decay0.001, foreach=False, checkpoints0/32/64/96/128, and every
runtime, precision, model-placement, selection, quality/control and latency rule.
The smaller nominal128×LR matches the prior64×LR, which motivates a test but is
not an equivalence claim for AdamW or a guarantee of improvement.

Bind the independently validated v1 rejection and its selection, raw rows,
training DONE and preparation hashes into the new policy and prelaunch guard.
Preserve all previous sources, checkpoints, failed audits and results. Hold the
campaign lock; admit only empty GPUs0–3; preserve all unrelated GPUs/services.
CPU preparation and independent schedule/tokenizer audit precede GPU work.

Development must use the unchanged512-row selector and256-case,3840-row paired
protocol. Do not add longer training, 8K oversampling, question-specific weighting
or a learning-rate grid. Any later change needs a separately recorded development
rationale. Final remains forbidden before independent development acceptance.
Report this as an adaptive experiment on synthetic recall, without a causal
length-benefit or general-language-capability claim.
