# Mapper development diagnosis — October 14, 2026

Read-only review of the joint128 full controls and joint256 continuation through
additional step 105. The selected continuation checkpoint at that snapshot is
additional step 64. No final outcomes were inspected.

Evidence: `transfer-lily-snapshot-20261014T025305556210Z.json` and
`transfer-lily-snapshot-20261014T032503953742Z.json`. Independent review was
performed by the `qwen64_readiness` agent; the parent saved this record.

The evidence supports a retrieval-fidelity bottleneck. It does not demonstrate
a general receiver-cache implementation defect. At 16K the earlier checkpoint
solves 3/4 lookup, 0/4 composition and 2/4 prose cases. At 32K it solves 1/4,
0/4 and 3/4 respectively. The continuation's selected checkpoint changes only
32K prose to 4/4. All 24 long-context mapped responses terminate.

At 16K, three failed composition responses retain one correct component. At
32K, all four composition responses have neither component correct. Failed
lookup responses have character edit distances of 10–12; these are not small
formatting errors. Near matches remain incorrect under the original exact gate.

Synthetic native and reconstructed native solve 12/12 at each length with
identical greedy IDs. Maximum first-logit errors are 0.28125/0.21875 and minimum
cosines are approximately 0.999911/0.999887. Mapped forward traces contain only
query suffix and single-token decoding. Both LM audits report zero trainable
parameters. Zero and no-context solve 0/12 at each length; wrong-source factual
following is only 2/12 and 0/12. These results fail the fixed quality gates.
Natural reconstruction failures are separately preserved and are not excused by
the successful synthetic reconstruction checks.

The reconstructed-source arm solves composition 3/4 at 16K and 2/4 at 32K.
Source difficulty alone therefore does not explain the mapped losses. This arm
is not a separate direct native-Qwen full-prompt baseline.

The inspected 105 fresh training examples are unique, with 17–18 examples per
task and budget. Mean CE is approximately 0.957 lookup, 1.045 composition and
0.133 prose. Lookup/composition CE improves over the segment, but remains high.
101/105 gradient norms exceed the clipping threshold of 1 (median 50.21,
maximum 278.57). Frequent clipping is observed; a clipping bug is not established.
The mean weighted cache-loss contribution is 0.01185; this does not establish
its gradient influence. No obvious teacher-detachment, label-shift or gradient-
disconnection defect was found in the inspected training path.

Plausible hypotheses are sparse supervision of short factual records, limited
training coverage, teacher-forced loss versus complete greedy accuracy, and
limited cross-token reconstruction by the pointwise mapper. None is yet proven
to dominate. The next bounded experiment will isolate fact-focused cache
supervision while preserving the model, optimizer and inference contract.

Clerical clarification: `train-joint256-fresh-preregistered.json` says “mean
greedy exact selection.” The unchanged deployed code actually maximizes minimum
16K/32K accuracy, then mean accuracy including 2K. Observed selection follows
that code. The original preregistration is retained; no selection rule changed.
