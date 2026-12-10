# Selector-free quality hillclimb, 10 December

The acceptance target is improved **actual answers** at lower total prefill cost
than native Small. Reconstruction and attention errors diagnose candidates;
neither is an answer-retention result. Every production candidate transfers the
entire mapped prefix at its original positions. Small reads a deterministic
12-token opening and document tail, then the original question. No selector or
native fallback substitutes easier items into a transfer score.

## Frozen inputs and development controls

The original generic capture pool contains 24 training documents and six
disjoint diagnostic documents, each sampled at stride 16 from a 32K-token
document. These six families include code, dialogue, web, puzzles and chat.
The original ridge uses all 24 training documents. The new attention corrections
use the first 18 for fitting and the other six for calibration; the six external
diagnostic documents never select their weights or epochs. Document IDs and
text hashes are in `quality-hillclimb-20261210/data-contract.json`.

Fresh synthetic retrieval development uses 12 original prompts: binding,
revisions and two-hop retrieval at four context sizes. Both native Mini and
native Small answered all 12 correctly. This is a synthetic development panel,
not an official benchmark. Its 192-token answer budget is shared by all arms.
Official evaluation keeps each benchmark's original full budget. A separate
confirmation panel must remain unopened until a candidate and policy are locked.

## Experiments

**Reduced donor depth.** Fit ordinary six-state ridge matrices for Mini stopping
after 12 or six logical visits, using all 49,152 training rows and FP64 normal
equations with a 0.01 identity penalty. Select the nearest two compatible source
visits using the original 48-visit normalized coordinates; never stretch early
depth across the full model. At depth six, the single available global visit is
used twice (`[5,5]`), rather than reading the unavailable visit 11. All maps whose
source pair changes are refitted. Unchanged maps are reused byte for byte.
The standard index declares `source_visit_limit`, and the live worker audits the
executed visits for every original input token.

**Attention-supervised, foldable residual.** Start from the trained 24-visit
checkpoint. For each target layer, train separate K-only, V-only and joint
updates. For input features `x`, predict `x W + (x / s) A B`, where `s` is a frozen
fit-only RMS scale and the update rank is 32. This is an input-conditioned
linear correction, not a nonlinear mapper. Fold it into
`W' = W + diag(1/s) A B`: serving adds no network, parameters or matrix products.
Calibration selects the epoch; saved matrices are checked using actual BF16
weight and activation products.

The loss combines native-query attention KL, relative attention-readout MSE,
and 0.05 times the updated K/V state's relative MSE. V-only omits the constant
KL term. All three arms get the same 60-epoch budget and optimizer settings.
Native queries, learned relative bias and sink logits come from the released
Small attention implementation. These probes cover 8K prefixes, 128 sampled
query positions, one query head per KV head, and stride-16 cached keys. The
readout target is reconstructed over **sampled keys**; it is not a recorded full
attention-kernel output or an end-to-end answer loss.

Freeze nine ablations: K-only, V-only or both, applied to all layers, global
layers only, or local layers only. The four convolution-state matrices remain
unchanged in these nine candidates. Reduced-depth fits separately refit all six
state types, so their effect must not be attributed solely to K/V corrections.

## Validation and artifacts

Native controls run once on the exact same original token IDs. Every candidate
runs every development item with the same generation settings. Save raw token
IDs, raw text, parsed final text, score, finish reason, output length, checkpoint
identity, donor-depth traces and all eight physical target-load receipts.
Report capped/empty answers as failures, not missing observations. Whole
continuation times include decoding and are separate from controlled TTFT runs.

The Inkling host root is `/home/ubuntu/quality-hillclimb-20261210`. Candidate
directories are under `candidates/attention24-{k,v,kv}-{all,global,local}`;
depth fits are under `depth{6,12}/ridge`. Complete flags and SHA-256 indices
define usable checkpoints. R2 backup root is
`r2:onetriangle-research/inkling-2/mini-to-small/quality-hillclimb-20261210`.
The first attention fit archive passed a download read-back check of all 360
files. New jobs stop at 17:44 UTC; the independent host guard restores the
previous long-context receiver while leaving its old supervisor paused for
coordinated recovery.

Implementation: `scripts/inkling_depth_fit.py`,
`scripts/inkling_folded_attention_fit.py`,
`scripts/inkling_folded_attention_assemble.py`, and
`kvt_vllm/inkling_retrieval_run.py`. The native Mini quality route explicitly
restores all 48 visits and prohibits loading transferred state.
