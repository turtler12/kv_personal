# Next curriculum candidate: increase factual coverage at fixed update budget

This candidate is conditional on the completed `heldout-v1` audit. Do not prepare or train it until all eight held-out arms, source/target forward journals, source-zero and target-zero audits, lifecycle records, and scoring are complete and independently accepted. If wrong-source does not follow the swapped facts, zero controls retain the original answer above their frozen ceilings, source-only hooks show recipient prefix forwarding, or the run is otherwise invalid, diagnose that mechanism first. Those outcomes would not support a factual-coverage experiment.

The complete mapped counts currently available are 189/192, 177/192, 176/192 and 168/192 at nominal lengths 90, 256, 512 and 1,024, versus native counts 192, 191, 191 and 192. The native-minus-mapped gap already exceeds nine cases at 256, 512 and 1,024, and mapped is below 173 at 1,024. These are partial-run observations until the controls and audit finish. They suggest a length-sensitive generalization gap, but do not distinguish limited factual diversity from a transfer/control failure.

## One bounded experiment

Reset from the original frozen v8 adapter, with fresh AdamW state. Generate 64 new training fact sets and 32 new development fact sets using fixed new seeds, proposed as 20261005 and 20261006. Render every fact set at the same nominal target-prefix lengths 90, 256, 512 and 1,024 with the same neutral filler, placement rotation, chat prompt, suffix, tokenizer calibration and length-preserving counterfactual construction. This produces 256 training prefixes and 128 development prefixes. Expand every development prefix to all eight queries, producing 1,024 development questions.

Use the existing canonical sorted eight-fact identity. Exclude both original and swapped identities from every prior train, development, pilot and held-out artifact, explicitly including all 384 original/swapped identities in `heldout-v1/data-v2`. Keep train and development identities mutually disjoint, including counterfactual variants. The current held-out cases remain a test set: do not train on them, move them into development, generate near-duplicates, or use their case-level successes and failures to filter examples. Any later evaluation of this candidate requires a newly frozen held-out set.

Keep the fact generator distribution otherwise unchanged. Training still enumerates all eight genuine questions for each prefix. Balance the stored query position and answer color deterministically; for development, verify the complete all-query expansion has exact aggregate position and color counts in every length bucket. Reject only deterministic identity, token-boundary, context-limit, geometry or balancing failures before publication. Never retry based on model output.

## Fixed objective and schedule

Keep the source and recipient revisions, overlap alignment, rank 64 translator, BF16 source with SDPA, FP16 recipient with eager attention, unnormalized keys, sequential batch-one eight-query microbatch step, token-count-normalized CE, MSE coefficient 0.05, LR `1e-5`, AdamW epsilon `1e-6`, weight decay `.001`, gradient clipping at 1.0, and frozen base models.

Keep 512 optimizer updates and 4,096 supervised questions. Shuffle two complete epochs over the 256 rendered training prefixes; every update consumes all eight questions and steps once. The prior run used four epochs over 128 prefixes, so this changes independent factual coverage and repeat count while holding updates and supervised-question compute fixed. Preserve candidate milestones 0, 128, 256, 384 and 512 and the selection rule: complete mapped development accuracy, then lower first-token NLL, baseline wins an exact tie, otherwise the earliest exact tie. Freeze selection before controls.

Keep equal representation of all four lengths. Do not oversample 1,024, change the loss, continue from the held-out candidate, enlarge rank, add model-output curriculum, or loosen any threshold in this experiment. Those changes would confound whether more independent documents improve generalization.

## Finite resource bounds

The prior 32-base, 128-prefix capture corpus is 10,226,461,312 bytes: approximately 0.50 GB at 90, 1.39 GB at 256, 2.78 GB at 512 and 5.56 GB at 1,024. Linear scaling to 64 bases is approximately 20.45 GB total, with about 1.00, 2.77, 5.56 and 11.13 GB by bucket. Refuse capture unless measured free disk covers the exact projected artifacts plus checkpoints/journals while retaining the existing 30 GiB reserve; use 55 GiB free as the conservative pre-capture minimum. Do not reduce the reserve, delete frozen evidence, or silently shrink the dataset. Preserve disk-backed shards, per-load SHA/size/dtype/geometry verification, and the 0.75 MPS allocation fraction.

Training remains exactly 512 updates. Candidate selection is bounded to five complete mapped evaluations of 1,024 development questions, or 5,120 rows. Baseline and selected controls should cover the same predeclared native, mapped, wrong-source, source-zero, target-zero and no-context semantics with complete per-bucket rows and forward audits. No speed claim follows from this run.

## Development decision rule

Scale the already frozen development counts by four rather than weakening their rates: native at least 244/256 per bucket; long-bucket wrong-source swapped answer at least 208/256 and original answer at most 88/256; source-zero original answer at most 88/256. Require mapped improvement over baseline of at least 16 across the combined 512 long-bucket questions, with neither long bucket regressing and each short bucket losing at most 4/256. Apply the corresponding target-zero/no-context ceilings if included in the final protocol. Require complete cache/token hashes, suffix-only recipient forwarding for source-backed arms, frozen parameters and finite updates.

The main risk is that factual diversity is not the cause of the 1,024-token deficit; equal-length coverage may reproduce it. Two passes may also underfit relative to the previous four. The unchanged selection rule can retain the reset baseline or an earlier milestone, and failure remains useful evidence without exposing the current held-out set to selection. A successful development run still needs a fresh held-out evaluation and does not establish latency, broad-task quality or route qualification.
