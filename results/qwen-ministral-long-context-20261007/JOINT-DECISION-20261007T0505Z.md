# Development comparison from the recovered nonlinear checkpoint

The248-update lineage completed all three segments without OOM. The broader
four-case-per-budget probe also completed both candidates. Exact mapped counts:
- affine:2/4 at2K,1/4 at16K,1/4 at32K;
- residual:4/4 at2K,3/4 at16K,0/4 at32K.
Native counts were3/4,3/4,4/4; shorter-budget prose failures retain the known
answer-format defect. No result meets any final gate. Target peak reached~66GB,
consistent with the known accumulation; the leak is not claimed fixed.

Next controlled development comparison uses the same fixed residual248 parent
for BOTH branches, same seed/data/curriculum and learning rate1e-5:
1. residual: continue learning only the rank64 nonlinear correction;
2. joint: also release the affine mapper weights, with both LMs still frozen.
The parent is chosen for its stronger16K development result;32K remains failed.
This tests whether allowing the base affine map to adapt from the nonlinear
initialization helps long-context retrieval at the same conservative step size.
The earlier pure affine baseline is preserved. No final checkpoint is selected.

Use already-approved v003 CLI only. Five fresh processes per branch:
train316–347 (32 updates),356–419 (64),420–443 (24),452–499 (48),508–571 (64).
All232 inputs per branch passed the earlier CPU-only512-input generator scan.
Omit eight-case blocks348–355,444–451,500–507 solely because each contains a
malformed counterfactual; this retains the original budget-cycle phase. No
training omission is based on model outcome; no evaluation data changes.

Resume each segment's last saved checkpoint, not best.pt. AdamW restarts because
v003 does not save its state; both branches follow the same reset schedule.
Checkpoint every32 and at segment ends, chunk512, dev_cases1. Resulting lineage
would contain480 actual updates (248parent+232new). Intermediate one-case probes
are telemetry only. Stop the chain if a segment fails; preserve every attempt.

This comparison is still constrained by the v003 fixed curriculum. Explicit
16K/32K-only training, corrected full evaluator, natural/source/causal controls,
and memory instrumentation are locally tested but remain behind the pending
seven-script upload approval. All original success gates remain required.
Run joint onGPU0/1 and residual onGPU2/3, under both existing resource locks.
