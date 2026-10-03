# Training-only cache intervention diagnostic

Status: CPU preparation is authorized. No GPU protocol is approved or launched.

The existing training/development token-span audit found approximately stable fact-token overlap incidence across context lengths. It cannot explain the long-context translation errors by itself. This diagnostic will compare local and distributed cache interventions using only training examples and the already selected translator. It will not alter any active heldout run or fit to its outcomes.

## Frozen design choices for CPU preparation

- Use24 distinct training bases:2 examples for each of4 target-length buckets ×3 filler placements, with3 instances of each query index and answer color. Select using deterministic metadata-only hashing and first-solution balanced search, before loading outcomes. The independently proposed ordered-ID hash is `b319475aba0c9d6bf2423c6c73d41fda0b244f724f1b5f03867cccb4025ead6f`; implementation must reproduce and validate it rather than trust a copied ID list.
- Validate the training-data and capture-manifest bindings, ordered case/capture identity and target-token geometry. The active heldout identities must not be introduced into this training-only selection. No captured tensors, checkpoint tensors, model construction or GPU access is needed for the CPU builder.
- Token rows for the queried fact are all nonzero-offset target tokens whose character intervals intersect that exact fact line. A boundary-crossing token is a whole-row intervention. Exclude every ID in the bound tokenizer's `all_special_ids` from queried and control masks, including literal chat-marker tokens with nonzero offsets and special-token-mask0. Also exclude zero-offset tokens. Record the exact special-ID set in the prepared metadata.
- Eligible control rows have nonzero offsets and overlap no fact line. This is a matched control outside the fact lines, not a pure neutral-filler control: it may include record headers or instructions, and the90-token examples have no inserted filler. Pick the same number of rows as the queried-fact mask, ordered by distance from token character-center to queried-fact character-center, then lower token index. Noncontiguous controls are allowed; store all row indices, distances and contiguity so this tradeoff stays visible. Insufficient eligible rows is a validation failure, never a silent reduction.
- Future donors will be the live native target cache after rotary position encoding. Copy both K and V at selected positions for every layer and head into a cloned predicted cache, preserving all unselected rows, dtype, geometry and source tensors. Captured native target content is BF16-quantized and is not the primary donor.
- The pure tensor helper accepts native/predicted tensors; it performs no model inference. It must reject noninteger/boolean row indices and donor/predicted dtype or device mismatch instead of silently converting them. CPU tests must cover every layer/head and both K/V, row boundaries, no aliasing, unchanged positions, invalid indices, mask exclusions, manifest reordering and exact sampling balance.

## Prospective GPU experiment; execution still requires a frozen protocol

Use the verified compressed capture store one shard at a time and the fixed selected step256 mapper. Captured source content has already been unrotated and aligned onto target-token positions. The mapper concatenates its selected-layer and layer0 features internally. Its output is target content-space K/V, reconstructed using the existing archived `cache_from_content` helper with key normalization disabled.

Load the target model only. A target-only native prefix prefill provides the oracle donor. Source-model inference, training, recapture and tensor upload are excluded. These oracle interventions cannot establish source-only communication or speedup. The90-token placement labels are inherited balancing strata without actual filler-position variation. Across-length comparisons have different selected bases; only the within-case arm contrasts are paired.

Proposed arms, identical suffix and decoding settings:

1. Native reference using the live native prefix cache.
2. Unchanged translated cache.
3. Translated cache with queried-fact rows replaced by native rows.
4. Translated cache with the matched rows outside fact lines replaced by native rows.
5. Full native cache cloned/repacked through the intervention helper.

The full-native clone must reproduce the live native reference before intervention results are interpreted. Each decode must receive independent cache storage so generation cannot mutate the donor or later arms. The captured-source baseline reflects the existing training representation; it is not assumed numerically identical to live source inference.

Gold first-token NLL is the primary descriptive measurement because training exact-answer accuracy may saturate. Exact answer+EOS is secondary. Report paired improvements for fact, non-fact and full-native interventions on all24 preselected cases, including negative effects and each length/placement. Do not drop examples for weak or negative oracle headroom. A fact-local improvement greater than the matched control outside fact lines would motivate a local mapping/loss hypothesis; full-native improvement alone would motivate a distributed/contextual hypothesis. Neither intervention identifies a particular architecture as the cause.

Before GPU execution, separately freeze the exact24-case artifact and source bindings, native parity tolerance, arm order and repeats, forward/cache provenance, planned summaries and any exploratory effect thresholds, model/runtime/checkpoint hashes, finite-value checks, resource budget, timeouts and lifecycle. Review the complete parent/child CLI path contract, not just a validation helper. Reuse the existing canonical MPS lock and preserve all earlier failures. Never launch alongside the current heldout recovery.

## Existing dependencies to verify

- Training cases: SHA256 `cd6149c1ae5e7a49d255a60edb81f431de88b1523686ccf3ab6f819304c9fe7c`.
- Diversity data manifest: SHA256 `6d7613c896e72b45fdf982dadcdece9839b67953969baf8281fb9be7c44c624e`.
- Capture manifest: SHA256 `057480920e2a0c5d83172c5974b9920be5165167e569c15366c7aa50acf9689c`.
- Archived execution helpers: SHA256 `1349c9239181f8c5f4dd40df1370268f6f1a7659094d8e9b893f2b0ab191ae73`.
- Selected step256 checkpoint:331,969,187 bytes, SHA256 `fe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae`.

This list is not an executable protocol. CPU preparation and an oracle diagnostic do not qualify any of the48 requested mesh paths.
