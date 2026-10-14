# Alignment collision diagnostic: completed, inconclusive

The fixed twelve-case DEV panel completed twice, covering 16K and 32K contexts.
The independent CPU audit passed. The preregistered mechanism decision is
**inconclusive**: forcing target cache positions that share one aligned source
position to share a mean caused one of four lookup/composition cases to fail at
each length, reproduced in both repeats. The decision required at least two
losses per length to support a material contribution; that threshold is unchanged.

At each length, full native and reconstructed native answered 6/6 correctly;
the collision-projected native arm answered 5/6. These six cases include two
lookup, two composition and two prose cases. Repeats do not enlarge the sample.
The intervention used privileged native target caches. It is neither a deployable
translator nor an accuracy upper bound, and these numbers are not mapper scores.
No source model weights were loaded; only its tokenizer/alignment was used.
There were no optimizer updates or FINAL evaluations.

At 16K, composition case `dev-b16384-composition-00037-B06FDCCDC6` changed from
`L0BYNSS9-REIE2YVH` to `L0OMMVY0-REIE2YVH`. At 32K, lookup case
`dev-b32768-lookup-00036-433ABAE0E9` changed from `NONCE-22KSH6TKGY7B.` to
`NONCE-22KSH6T6GY7B.`. Both changes reproduced exactly. All other case scores
were preserved, including both prose cases at each length.

## Native reconstruction remains a separate failure

The existing 32K prose case `dev-b32768-prose-00041-AF40440C28` again produced
`Bellweather in 2049.` in full native and `Bellweather in 2049` after native
reconstruction. Both are correct under the unchanged answer scorer, but their
greedy token IDs differ. The reconstruction gate therefore fails in both repeats.
First-logit cosine 0.9999371767044067 and maximum absolute error 0.1875 pass their
numeric gates. No criterion was weakened. All other eleven native comparisons
passed, in both repeats. The collision intervention's comparison against the
same reconstructed path remains a narrower development observation.

## Storage repair and resources

The first GPU attempt `alignment-collision-v001-lily-gpu-20261014T183255050544Z`
was intentionally stopped after the exact CPU estimate showed 17,840,537,600
bytes of tensor payload, exceeding the fixed 16 GiB (17,179,869,184-byte) cap.
It had already loaded the model and started the panel. Its files and termination
receipts are preserved; partial outcomes were not used to select the repair.

The logger had retained native collision rows, FP32 means and their BF16 casts
for both K and V at all forty layers, for twelve cases and two repeats. FP32
means can be recomputed from the native rows. Deployment v002 omits only those
redundant saved means; FP32 averaging and the BF16 values used by the model are
unchanged. A fresh CPU certificate estimated 10,952,048,640 tensor bytes plus
2 GiB overhead reserve, totaling 13,099,532,288 bytes before admission.

The repaired GPU attempt `alignment-collision-v001-lily-gpu-20261014T184158526697Z`
completed with exit zero in 275.07 seconds, with 11,280,002,876 recorded artifact
bytes. Its largest recorded per-case CUDA allocation was 44,595,987,456 bytes
on physical Lily GPU1; GPU0 allocation was zero. Group peak RSS was
29,148,729,344 bytes. The worker's final CUDA field records the last case, so
this report takes the maximum over all 24 case receipts. All fixed resource
limits were respected. Source tokenizer processing was CPU-only, and no cache
translation or cross-GPU handoff was performed by this diagnostic. Its duration
is not a cold-source-inclusive or warm-handoff latency benchmark.

## Independent verification and retained evidence

CPU audit `alignment-collision-v002-lily-cpu-audit-20261014T185023014810Z`
completed with exit zero in 90.70 seconds, using 807,956,480 peak RSS bytes.
It verified 2,160 artifact hashes, all 24 case/repeat records and 72 arm records.
It independently reconstructed alignment/fact intersections; rescored recorded
outputs; checked actual logits and position traces; and recomputed all 1,920
layer/K/V collision payload means. Every actual BF16 cast matched exactly.
Outputs, first/forced logits, actual traces and collision tensor values agree
across repeats. The reconstructed native cache equality and noncollision
preservation checks remain hash-bound runtime receipts rather than independently
retained full-cache tensors. Frozen-model metadata was checked; full parameter
bytes and gradient tensors were not saved. Exact text was rescored as recorded;
the audit did not independently retokenize/decode it. These limits remain explicit.

Immutable GPU deployment SHA256:
`1e6b227842a35391c26e54a4c78ddcac7a0ce12dc6b341a429cc034d1dc7fb02`.
Independent audit SHA256:
`9ea1286bf6855f75dcf889ca7354edcc806775a8a1646f6e791c7283388c0c93`.

Local evidence lives under `alignment-collision-diagnostic-v001/`:

- `transport-v002/status-20261014T185005602644Z/`: completed supervisor,
  worker, frozen-model and panel receipts.
- The adjacent status JSON contains hashes and sizes for every remote JSON
  artifact. Total JSON was 312,229,491 bytes, larger than the collector's old
  256 MB bound. The repaired read-only collector retrieves summaries and a full
  hash inventory; detailed JSON and tensor evidence remain preserved on Lily.
- `independent-audit-v002/status-20261014T185215636817Z/`: complete audit and
  its bounded CPU supervisor receipts.
- `completion-root-review.json`: independently checked completion summary.

All original plans, cases, scoring, model configuration and acceptance gates
remain fixed. The original failed attempt and previous collector are preserved.
The 48 core/operator tests and 39 audit tests passed before execution.

## Next development decision

This panel establishes reproducible individual sensitivity to alignment
collisions, but does not meet its preset criterion for a material contribution.
Do not select another expensive mapper training run solely on this result.
Use the preserved layer/forced-logit evidence for a bounded hypothesis review,
and address native full-versus-split numerical stability separately. On the
natural-task track, `NQ-SUPPORT-ORACLE-NEXT-STEP.md` remains only a proposal for
a gold-assisted DEV diagnostic; its CPU excerpt feasibility is recorded but
model token lengths, adapter round trips and immutable preregistration are still
required. It cannot establish long-context headroom or replace FINAL evaluation.
The campaign remains incomplete; 16K/32K transfer gates are unmet.
