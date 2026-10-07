# Controlled token-alignment experiment

Status: local preparation only. No new source export or GPU run is authorized by
this file. The existing v004 upload approval remains pending; its seven-file
payload is unchanged. All original scientific and systems gates in PLAN.md apply.

## Evidence and hypothesis

The best development checkpoint has10/16 exact answers at16K and9/16 at32K;
32K composition remains0/4. Learning-rate reductions improved three long-context
cases relative to joint480, but did not resolve the composition failures.
String similarity is diagnostic only; partial matches remain failures.

The current mapper gathers source states at the last shared token-end boundary.
The repository's earlier Llama-to-Qwen implementation also offers sparse
character-overlap alignment in
`research/router/research/real_kv_transfer/cross_family_alignment_fast.py`.
Overlap could expose direct constituent-token features when tokenizer boundaries
differ. This is a hypothesis, not an established cause of current errors: causal
source states can already summarize previous characters, and the existing16K
lookup diagnostic contains errors despite exact answer-character alignment.

For `NONCE-X7Q9`, source spans [(0,5),(5,7),(7,9),(9,10)] and target spans
[(0,6),(6,10)] give preceding-boundary indices [0,3]. Overlap instead mixes
source rows0/1 with weights5/6,1/6 for target0, and rows1/2/3 with weights
1/4,1/2,1/4 for target1. A one-hot feature test can prove this difference in
direct contributions; it cannot prove a quality improvement in a language model.

## Local prototype

New `alignment_lab.py` and `test_alignment_lab.py` reuse the existing sparse
planner/application implementation. The laboratory adapter filters zero-width
source byte-fragment character spans out of ordinary overlap edges. Zero-width
target rows use the current shared-boundary fallback, with explicit diagnostics.
It must not reinterpret arbitrary zero-width spans as paired special tokens.
The two tokenizers can split Unicode differently and need not have equal counts.

Required behavior: strict offset validation; preserved original token indices;
row-normalized positive sparse edges; subset/range selection without dense
matrices; duplicate-span semantics inherited from the existing implementation;
bounded chunked application and correct gradients. Record edge counts, maximum
degree, fallback rows and source edges crossing target right boundaries.
Check small cases against a dense oracle and32K/64K structural scaling on CPU.
These tests verify machinery only. They are not64K model-context validation.

The serving mapper and its checkpoints remain unchanged. This prototype has no
implicit deployment path and is not part of the pending v004 payload.

## GPU prerequisites and controlled comparison

1. After explicit approval, deploy the prepared v004 update, verify hashes, then
   run the corrected native contract and bounded repeated16K/32K memory checks.
   Validate the source baseline and natural-document native headroom. Do not
   assume the proposed cache cleanup fixes the observed GPU memory growth.
2. Integrate alignment as an explicit policy only in a separately versioned
   implementation. Use the same policy for calibration, training and evaluation.
   Lock checkpoints to mode, implementation identity/hash, offset unit and
   zero-width policy. Reject mismatches. Legacy checkpoints belong to the
   preceding-end policy and must not silently become overlap checkpoints.
3. Fit an independent ridge initialization for EACH alignment from identical
   frozen paired captures and identical sampled target rows. Keep layer neighbors,
   rank64, frozen LMs, objective weights, optimizer settings and data fixed.
   The only experimental difference is the alignment policy.
4. Train both on the explicit16K/32K curriculum with per-budget case counters,
   balanced positions and matched case hashes. Fix update count/checkpoint rule
   before observing evaluation. Do not select from single-case training probes.
5. Compare on a newly frozen development set, including lookup, composition,
   prose and appropriate causal controls. The repeatedly inspected16-case set is
   useful for regression checks, not strong evidence of generalization. Report
   the worse long length and paired changes; retain every failure.

Span overlap may use a source token extending past a target token's right edge.
That introduces future information relative to that individual target token,
within the already available context prefix. Construct offsets from the prefix
alone, before question/suffix handling; the plan must never access question or
generated-answer tokens. Report crossing-edge diagnostics and this semantic
change explicitly. Prove mapped receiver forwards remain suffix/decode only.

Sparse storage prevents a quadratic token-alignment matrix, but does not prove
fast GPU handoff. Include plan construction, subset/device preparation, weighted
gathers, mapping and transport in warm measurements. Preserve cold-source costs.
No final promotion,95% claim, natural-task pass or systems claim follows from
this prototype or from reconstruction loss. Original final gates remain fixed.
