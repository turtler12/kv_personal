# Fixed-block mapper arithmetic for the new length comparison

This prospective amendment is frozen before any 72B capacity test, scientific
training update, development output, or final output in the A100 campaign.
It defines a new numerical implementation; it does not turn a failed legacy
parity check into a pass.

The initial streamed implementation produced FP32 predictions differing from
legacy full-prefix GEMM by at most 1.49e-7 in the four-case crossing diagnostic.
Those differences changed four BF16 cache values. Independent converter
crossings were exact. Across the subsequent fixed 12-configuration test, all
FP32 strict checks and fresh full-reference controls passed, but BF16 cases
04/05 exceeded the predeclared AdamW update relative-L2 bound: up to 8.3817%
versus a 3% cap. Their gradients differed by at most 1.0097%, below the 2% cap.
The first-step AdamW update is sensitive to small gradient sign changes. All
failed sources, reports, thresholds and conclusions remain immutable.

The new mapper uses 1,024-token blocks anchored at prefix position zero. Every
block has exactly 1,024 feature rows; the final block is zero-padded before the
same FP32 normalization/affine/SiLU-residual calculation. Padded predictions are
discarded before cache assembly and loss computation. Requests for a smaller
interval compute its enclosing canonical blocks, then slice real positions.
Production's 1,024-token iteration therefore avoids redundant block work.
This keeps GEMM row geometry independent of the full prefix length. It does
not promise bitwise equality across hardware, PyTorch/CUDA versions, or unrelated
kernels.

The implementation remains bounded to a layer/block's mapper features and
predictions, uses detached CPU capture inputs for activation checkpointing,
and preserves BF16 base models, CPU captures and receiver caches. FP32 mapper
parameters, the rank-64 residual-only trainable surface, CE/EOS plus 0.05
normalized MSE plus 0.1 hardest-color hinge, optimizer and clipping remain the
same. No model weight, positional rule, training example or outcome threshold
changes as a consequence of this amendment.

An independently written full-graph reference must implement the block formula
without calling the production prediction helper. Reuse the full prospective
matrix: seeds 2026101001/002/003, prefix sets [7,9,6,8] and [17,19,14,16], requested
chunk sizes 3 and 8. Require all 12 configurations to pass capture/cache and
FP32 comparisons, fresh full-reference controls, finite/frozen-state checks,
and the unchanged 2% gradient / 3% AdamW update relative-L2 bounds for BF16.
CPU tests additionally cover actual 1,024-block boundaries and final padding,
including that padded tokens contribute no supervision. Report exact
per-configuration numerical results, including any strict elementwise failures.
Never retry only favorable seeds or silently raise the bounds.

If these checks pass, the separate random-mapper public 8B/72B capacity test must
use these same canonical helpers at every length, with AdamW moments resident
during backward. This is still neither a scientific quality result nor proof
of sustained training capacity. Scientific arms and paired inference must use
the same declared canonical arithmetic; the 8K training control and untouched
parent reference must also run under the new configuration. Compare training
lengths within this campaign. Old H100/legacy-kernel results remain historical.

The parent-checkpoint transfer question remains pending. This amendment does
not authorize its transfer or remove the requirement for an original-host full
freshness attestation of the regenerated dataset.
