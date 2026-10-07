# Expand position coverage from the fixed joint480 checkpoint

Fresh development evaluation of joint480 produced 8/16 exact answers at both
16K and 32K, compared with native 14/16 and 12/16. All native failures were prose
format failures; they remain strict failures. The old four-case development
result was 3/4 at both lengths. These observations establish neither the final
quality gate nor general natural-document performance.

Inspection of all 480 training updates found a coverage gap: all 60 updates at
16K put the first queried fact in stratum 1; all 60 at 32K used stratum 3.
The fixed budget cycle and sequential case index alias with index modulo four.
Composition has an additional fact in the opposite stratum. This gap is real,
but it is not a proven explanation of the failures: fresh 32K lookup accuracy
was 2/4 for early positions and 2/4 for late positions.

Next: train two JOINT candidates from the same fixed joint480 checkpoint, with
learning rates 1e-5 and 3e-5. Both use the same 256 fresh, CPU-validated training
cases, chunk512, seed20261007, checkpoints every32 updates, and dev_cases1 for
telemetry. Both language models remain frozen. The last checkpoint, not the
single-probe best checkpoint, initializes each subsequent segment.

Existing v003 CLI offsets cover all four placement strata at every budget:
- start2000, 64 updates;
- start3001, 64 updates;
- start4002, 64 updates;
- start5003, 48 updates;
- start5059, 16 updates.
At each long budget this adds eight examples per stratum, 32 long examples per
budget. All 256 inputs passed actual-tokenizer validation. Block5051–5058 is
omitted solely because train5056/b16384 has a malformed counterfactual; no model
outcome informed that exclusion. The candidates would reach736 actual updates.
AdamW restarts at segment boundaries because v003 does not save optimizer state;
both candidates share the same reset schedule and data. New data and learning
rate changes prevent attributing any improvement solely to position coverage.

After training, use the same 16 fresh development cases per budget for selection
and inspect causal controls again as needed. Do not promote a candidate on the
three single-case telemetry probes. Final64-case, native, causal/source, natural
QA and systems gates remain unchanged; no final outcomes have been used.

The corrected per-budget index policy and explicit16K/32K-only curriculum are
implemented/tested locally for v004, whose seven-script upload is still blocked
pending explicit user approval. This next run uses only already-deployed v003
features, no private-source export or remote patch. GPUs0/1 run LR1e-5 and GPUs2/3
run LR3e-5, under the existing own and shared locks.
