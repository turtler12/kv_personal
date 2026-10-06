# Frozen alignment-identifiability diagnostic v1

This CPU diagnostic measures whether the existing character-overlap alignment
erases distinctions that the tokenwise mapper would need to represent. It makes
no mapper, inference, training, selection, checkpoint, or acceptance-gate change.
Results are descriptive geometry, not a claim that alignment causes answer errors.

## Admission and execution

Run only on the original host at
`/home/ubuntu/cross-family-scale72-20261003`. The SHA256 of the raw bytes of
`/etc/machine-id`, including its newline, must be
`02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251`.
The script holds the existing `h100-campaign.lock` exclusively, without waiting
for an occupied lock. It requires empty `CUDA_VISIBLE_DEVICES`, offline local
tokenizer loading, and CUDA to remain uninitialized. It loads no model or
checkpoint parameters and launches no subprocess or GPU operation.

The immutable source directory is `alignment-identifiability-src-v1`. Its
`deployment-manifest.json` has version `alignment-identifiability-src-v1` and
exactly two `files` entries: `audit_alignment_identifiability_v1.py` and this plan,
each with a SHA256 digest. The source must execute from that directory and match
both hashes before and after computation.

Admission requires the completed canonical record-order-v2 strict audit at
`record-order-evaluation-v2/independent-development-validation.json`, SHA256
`1ef88650fffb6849da27e15b02c78a8de4386e4be36278ada97f6cb1035e3f88`.
It must establish protocol validity with 256 cases, 3,840 rows and exactly 79
boolean gates. Its scientific rejection remains intact; scientific acceptance
is not a prerequisite. Existing final directories and final attempt artifacts
must be absent. No final data are read.

The diagnostic reuses the canonical audit and completed CPU proof to bind
selection, paired rows/cases/summary/verdict, training DONE/config, preparation
and private schedule/augmentation hashes. It rehashes the frozen src-v10 files,
public model manifest, local tokenizer/config files, and original training data.
The selected step-96 checkpoint digest is bound through the audited selection
and completed training metadata only: the checkpoint payload is never opened.
This does not repeat the existing checkpoint tensor or training audit.

## Fixed coverage and measurements

Use every prepared training update: 128 bases, 32 per assigned length, and all
four contexts in order original, counterfactual, permuted, permuted-counterfactual.
The recorded permutation changes only eight full FACT sentence spans. Rebuilt
prefix hashes and actual tokenizer lengths must match the frozen augmentation
records. This gives 512 training prefixes and 4,096 queried spans. Training has
no current outcome labels; it is always reported as unscored.

Use every development factset at 1K, 2K, 4K and 8K: eight factsets per length,
eight questions per factset, original and counterfactual contexts. Shared
prefixes are tokenized once per factset/context, giving 64 prefixes and 512
queried spans. There is no outcome-dependent sampling. Outcome stratification
uses repeat 0 only, after the canonical audit has verified all three repeats:
native/dense/sparse for original contexts and wrong-native/wrong-source for
counterfactual contexts. Active-context correctness and preceding-record-color
errors are recomputed from the recorded terminated answer. The existing
changed-counterfactual-answer boolean is checked and retained without labels.

Load the actual frozen `cross_family_alignment_fast.token_overlap_plan` and
the pinned fast tokenizers with `add_special_tokens=False` and actual offset
mappings. Construct only the sparse CPU alignment plan, never a dense matrix.
For each target-token row, measure:

- Exact row collisions involving distinct target token IDs. Equality means the
  same ordered absolute source-token indices and exact production FP32 weights,
  represented losslessly by hexadecimal floats. Equal rows with only one target
  ID do not count. A region counts every row in a qualifying prefix-wide group
  and the number of such groups represented in that region.
- Multiple-source averaging: rows with more than one nonzero source edge.
- Early, equal and lookahead endpoint mass: sum normalized edge weights whose
  source character endpoint is respectively less than, equal to, or greater than
  that target token's endpoint. Count rows containing early or lookahead mass.
  Zero-width special rows are counted separately and excluded from endpoint
  mass denominators. The three masses sum to the regular target-row count,
  subject to the existing FP32 weight rounding.

Report these quantities over all target tokens and over each queried FACT
sentence and its physically preceding FACT sentence. A target token belongs to
a fact span if their half-open character intervals overlap; a boundary token
can belong to both spans. The first record has no preceding fact, explicitly
counted rather than wrapped around. Query indices are zero-based current slots.

Per-factset metadata retains every success and failure. Length/context totals
count all-token geometry once per prefix, while question/outcome strata count
queried and preceding spans per dependent question and arm. Collision-group
counts sum prefix/region occurrences, not a global deduplicated group count.

## Artifacts and interpretation

The script creates `alignment-identifiability-v1` exclusively after valid
host/source/audit admission. All outputs use schema
`scale72-alignment-identifiability/v1` and exclusive creation:

- `RESERVED.json`: source/hash/host/audit binding, PID, lock inode and start time.
- `RESULT.json`: CPU/no-model/no-checkpoint/no-final/no-private-payload flags,
  input/source hashes, selected-checkpoint metadata, counts, factset geometry,
  outcome strata and limitations, bound to the reservation digest.
- `DONE.json`: success status, result digest and reservation digest.
- `FAILED.json`: immutable failure status and exception type, with reservation
  binding. Exception text and traceback are omitted to prevent private payload
  leakage. A failed or existing output directory cannot be retried in place.

Only these metadata artifacts may be retrieved. Raw prefixes, training IDs,
token IDs/offsets, labels, private arrays and tensors remain on the host. Training
base IDs are one-way hashes; development case IDs are already permitted and
retrieved evaluation metadata. Full tokenization is represented only by a hash.

Identical alignment rows imply identical pooled source features and hence
identical inputs to the current tokenwise mapper before target RoPE. They do
not imply equal rotated keys or necessarily incorrect answers. Source KV already
contains causal history; endpoint mass does not measure accessible latent
information. Exact FP32 plan collisions are sufficient structural collisions,
not an exhaustive count: BF16 application, rounding, or the realized contextual
features can introduce additional numerical collisions.

The development dataset is adaptive synthetic eight-record recall, with only
eight independent factsets per length and all 1K–8K lengths trained. Four training
contexts doubled exposure without a matched-compute control. Recorded terminal
EOS IDs remain omitted by the old producer. This audit has no new inference or
latency comparison; native used three H100s and transfer used four. It cannot
isolate K versus V causation or justify a new candidate without reviewing actual
prevalence across both successful and failed cases.

After review and deployment, the parent may launch once using the existing
original-host Python runtime with empty CUDA visibility. This preparation does
not launch the diagnostic or create scientific result artifacts.
