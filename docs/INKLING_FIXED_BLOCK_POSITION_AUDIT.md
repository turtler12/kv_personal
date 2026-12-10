# Fixed-block position and lifecycle audit

Audit date: 2026-12-10. Frozen speed tickets are unchanged. This document separates the candidate's intended approximation from implementation mismatches.

## Position semantics

Both `scripts/inkling_fixed_blocks_dev.py` and `scripts/inkling_fixed_blocks_timing.py` construct each Small prompt as the original 12-token opening followed by a contiguous block with up to 128 preceding tokens. Small computes that prompt at consecutive **physical positions starting at zero**. Only afterward does `collect_chunk` / `overlay_block` copy its retained rows to their original document positions.

Thus `original_positions=True` describes **receiver cache placement**, not the positions used inside independent Small prefills. The development and timing routes agree on this approximation. They also agree on right alignment, selected block residues, native terminal local/convolution states, and Mini-mapped global gaps. The existing CPU retained-map proof compared all 128 global rank tensors on each of two recorded prompts successfully.

The pinned Inkling implementation uses query-dependent **relative attention bias**, not RoPE. No rotary key transformation is missing. Position nevertheless matters:

* Global query and relative-query projections use `tau(p) = 1 + 0.1 log(max((p+1)/8192, 1))`. Standalone prompts have at most 1,164 tokens, so their tau is always one. At original positions ending at 16K/64K/256K/1M, tau is respectively 1.0693/1.2079/1.3466/1.4852. These longer-context values are analytic, not measured quality effects.
* Repeating the opening adjacent to a later block changes its distance from the block's queries. Relative bias has extent 1,024. Early block rows can receive an opening bias that would be zero at the original distance; local layers can additionally attend to opening tokens that their original sliding window would exclude.
* Within the contiguous body, pairwise relative distances are preserved. At body phase 1,152, every opening token is outside the bias extent and this direct opening-bias difference is zero. Earlier differences can still propagate through later layers.
* The 128-token overlap supplies immediate retained history but does **not** establish equality with full-prefix native states. Multiple local layers extend the receptive field, and global layers omit preceding document content. The all-native-block arm is an independent-block control, not the full-context native Small baseline.

Pinned upstream evidence is saved in `inkling-block-position-audit-20261210/source-proof.json`: Small configuration has relative extent 1,024, log-scaling floor 8,192, alpha 0.1 and convolution kernel size four. NVIDIA `model.py::_log_scaling_tau`, `ops/attention.py::compute_log_scaling_tau`, `ops/sconv.py::shift_rel_proj`, and `attention.py::_attention` establish these operations.

## Measured frozen-query sensitivity

CPU-only replay used all 32 v4 calibration documents, all eight global visits, and TP rank zero's six query heads. The last captured native continuation query from each document was used. Untouched full-native readout replay had maximum relative squared error **7.925e-7** against the captured kernel output.

Holding the same native Q/K/V fixed, the audit compared identical opening-plus-body key subsets with correct original relative distances versus rebased opening distances. Body phases 256, 768 and 1,152 are counterfactual within-block phases, not newly captured prefill queries.

| Original length bucket | Documents | Opening-bias readout NMSE, phase256 | Phase768 | Phase1152 |
|---|---:|---:|---:|---:|
| ≤2K | 5 | 0.0292 | 0.0160 | 0 for the three documents long enough |
| 2K–4K | 13 | 0.0536 | 0.0331 | 0 |
| 4K–8K | 8 | 0.0604 | 0.0338 | 0 |
| >8K, at most9.1K | 6 | 0.0570 | 0.0363 | 0 |

Removing tau alone gives zero change below its floor and mean NMSE approximately **5.4e-5** in the six >8K documents (mean tau1.00339). Q and bias were captured after the native prologue, so dividing their already-rounded values by tau is an approximate arithmetic counterfactual. It does not undo all BF16 rounding. These results show positional sensitivity, **not** the actual fixed-block hidden-state error or answer quality; they do not support extrapolating measured NMSE to64K or beyond.

Raw result: `/home/ubuntu/inkling-block-position-audit-20261210/run-v2/summary.json` on Inkling. Reproduce with `scripts/inkling_block_position_audit.py`; no GPU is required. The source manifest, each dense tensor and each query shard are SHA-checked before replay.

## Receipts, memory lifetime and progress

The live connector synchronizes page copies, publishes generation-bound ready metadata, and releases imported CUDA handles. Overlay synchronizes all eight destination devices before releasing each block owner. Source and block arena pool keys differ. The main owner remains alive through Mini capture, mapping, receiver injection and optional saved-target export. Owner release checks for attached readers. I found no demonstrated use-after-free in the normal path.

Two proof gaps are handled by an independent post-run CPU audit without modifying frozen code:

1. `/blocks-capture` verifies each arena generation but does not explicitly require all eight worker request IDs to agree. Raw receipts are retained. `scripts/inkling_fixed_blocks_post_audit.py` verifies rank coverage, generation, request ID, prefix length and token hash convergence.
2. The live target gate uses `torch.equal`, which treats positive and negative zero as equal. The independent auditor compares BF16 tensors as int16 bits and checks every 48×6×8 tensor, signatures and original retained offsets. Its regression test demonstrates detection of a one-element signed-zero difference missed by numerical equality.

Failure cleanup has a bounded limitation: if the pending Mini future raises inside the client's `finally`, later explicit arena cleanup is skipped. The client process and independent lease guard terminate the attempt; this is not resumable in-process recovery. Raw partial summaries remain, and neither an incomplete summary nor a failed gate should be promoted.

Development preparation has a concrete resume bug: deterministic capture artifact names are reused, but `save_rank` rejects existing capture files. If preparation is interrupted before `prepared.json`, retrying the same root collides with the first completed capture. Remedy: validate and reuse complete eight-rank capture artifacts, checkpoint completed document manifests, and allocate a new attempt artifact for partial captures. Completed prepared runs already skip preparation. Timing intentionally requires a fresh output directory and fresh request nonces.

## Separate opt-in position-corrected candidate

An implementation can retain contiguous physical cache storage without adding a new GPU library:

1. Keep native physical positions for cache writes, convolution indices and block tables. Do **not** replace all positions with original offsets: that would address unallocated cache rows.
2. In a request-scoped Small worker hook, give only `_log_scaling_tau` the original-position map `[0..11, original_overlap_start..block_stop-1]`.
3. After the attention prologue, adjust the sheared relative-bias entries corresponding to opening keys. For each body query, use its original distance: global bias is zero outside extent; local opening entries become negative infinity when outside the original sliding window. Preserve body-body distances. Handle both prefill and decode kernel entry paths and verify the native contiguous no-gap case first.
4. Preserve a separate recipe identity, then capture all states and evaluate full-budget answers. Neither old development QA nor old timing applies. This correction cannot restore missing document context or repair earlier hidden-state differences after the fact.

Existing PyTorch indexing can implement the small head-column patch; a later fused kernel is optional. A short native-query replay plus an actual all-rank contiguous-control gate is required before GPU timing. The current frozen candidate remains the uncorrected block approximation.
