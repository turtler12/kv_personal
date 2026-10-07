# Recovery after the synthetic generator failure

Both 256-update candidates stopped before update124 because train index183 at
8192 tokens could not fit the counterfactual prefix. All123 earlier gradients
were finite. Their first scheduled post-training checkpoint was128, so those
updates were lost. Preserve the failed attempts; do not call the error an OOM.

A CPU-only scan using the already-deployed v003 generator validated512 training
inputs under the original schedule. Invalid inputs were index183/b8192,
348/b2048,447/b8192,505/b16384. No model outputs or final data informed this scan.
The local generator fix fits both prefixes together and retains complete facts.
It is tested but cannot be deployed until the pending source-upload approval.

Permitted recovery invokes only existing immutable v003 code and CLI options.
Warm-start each mode from its completed64-update checkpoint. Continue with
56 updates on train indices124–179, then64 on188–251, then64 on252–315. The
entire eight-update block180–187 containing the malformed case is omitted so
all resumed runs retain the original budget-cycle phase. This training-only
omission uses generator validity, not model quality. No evaluation set changes.
Use fresh processes to bound the known inference retention issue, checkpoint
every32 updates and at each segment end, chunk512, dev_cases1. Preserve each
segment in a unique directory and resume its last checkpoint, not its probe-
selected best checkpoint. Stop the chain if a segment fails.

Affine resumes its earlier64-update LR1e-4 state with LR1e-5; residual retains
LR1e-4. Optimizer state was never saved by v003, so AdamW restarts at every
segment; record this explicitly. This is a development continuation, not a
clean learning-rate comparison. The final lineage would contain248 updates,
including64 from the parent and184 new updates. The failed123-update trial is
not part of either recovered lineage.

The three single-case probes are telemetry only. They cannot select/promote a
final checkpoint or meet any success gate. Native format, fresh64-case quality,
causal controls, natural-document QA and warm/cold latency gates remain intact.
Use only GPUs0–3 under both existing locks. Do not modify/upload remote source.
