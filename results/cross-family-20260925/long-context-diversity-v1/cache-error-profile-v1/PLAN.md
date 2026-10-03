# CPU profile of cache reconstruction error

This is a separate descriptive analysis of existing TRAIN captures. It does not change
the frozen GPU mechanism experiment or its resource requirements. No source/target LLM,
GPU, network transfer, new training, checkpoint selection or heldout outcome is used.

Use the same 24 outcome-blind, distinct training bases already selected and bound by
`mechanism-diagnostic-v1/prepared-metadata-v1.json`, six per length bucket. Load the
previously selected step256 translator on CPU in FP32, with four Torch CPU threads.
Open each selected, hash-verified compressed capture sequentially. Source content is
unrotated and overlap-aligned to target positions; stored native target content is
unrotated at the same positions. Both captures are BF16. Compare the archived translator's
FP32 prediction with this stored target in the training reconstruction space. Do not
construct a live target cache, apply RoPE or assume CPU predictions equal MPS outputs.

For every case, each of 36 layers, three row regions (all rows, queried fact rows,
matched nonfact rows), and two components (K first1024 channels, V last1024), record
count, squared/absolute/signed residual sums, and their standardized versions using the
frozen translator y_scale. Record centered standardized target energy using frozen
y_mean/y_scale. Derived metrics are MSE, RMSE, MAE and signed mean; residual-energy ratio
is null when its denominator is zero. Compute reductions in FP64, retaining the original
FP32 predictions/BF16 target values. These statistics describe loss-compatible coordinates,
not an exact replay of FP32 training loss. All inputs/scales/statistics must be finite;
scales must be positive. This produces 5,184 detailed records. No prediction tensors are saved.

Report all cases and per-layer, per-component, per-region pooled sufficient statistics.
Pooling adds counts and sums, never ratios. Primary comparisons are equal-case means of
case-level standardized MSE, by component/region/length, plus paired fact-minus-nonfact
standardized MSE within each case. Also retain the element-weighted pooled values with
their weighting explicitly labeled. Include every case, negative contrasts and zero
headroom; no filtering, ranking-based subset selection, fitting or promotion. Length
buckets contain different bases, so between-length comparisons are descriptive.

Query and control masks each contain154rows over24cases. Nonfact controls can include
instructions/headers and are not pure filler. Six short cases contain no filler. Capture
quantization, overlap alignment and translator error are inseparable here. Small raw or
standardized reconstruction error need not preserve attention logits or answers; large
error need not be causally important. This analysis can guide which layers/positions to
investigate, but cannot prove causal localization, long-context accuracy or route quality.

Bound CPU working memory conservatively at3GiB peak RSS, check system memory-free>=70%,
and keep a30GiB disk reserve plus maximum174,575,621-byte decoded spool,64MiB output and
1GiB headroom:33,527,681,029bytes minimum free before each case and after cleanup. Delete
only the task-created transient spool through the existing verified codec context manager.
No original artifact is deleted or rewritten. A separate bounded CPU process has a
1,200second timeout; exclusive output directories prevent duplicate execution. Preserve
partial outputs/failure records. Check CPU-only tensors, frozen translator state, exact
case/record coverage, all dependency hashes and empty scratch before successful completion.
The GPU experiment's39,617,495,045-byte launch threshold remains unchanged.
