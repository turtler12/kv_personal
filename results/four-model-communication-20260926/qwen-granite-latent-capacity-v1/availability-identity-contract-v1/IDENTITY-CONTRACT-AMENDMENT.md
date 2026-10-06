# Availability identity-contract amendment

Status: **prospective implementation repair only**. This amendment does not accept an audit, select a case, authorize adapter implementation, inspect an outcome, or permit GPU execution. It authorizes at most one independently reviewed CPU-only retry of the latent-capacity DEV availability audit after the identity contract below is implemented and approved. All five qualification flags remain false.

## Preserved evidence

The original auditor, test, review, failure, and failure evidence are immutable:

- `availability-audit-v1/prepare_availability.py`: 27,859 bytes, SHA-256 `eb6a1177c1d092022df6769287de10c5807ab7b0d1f0476cf34f6a364147407c`;
- `availability-audit-v1/test_prepare_availability.py`: 11,426 bytes, SHA-256 `de0de55ad21861ba1cbb62a713708fbaa22f8bcaae0dfb13f1b7d5928348bed2`;
- `availability-audit-v1/code-review-v1.json`: 1,439 bytes, SHA-256 `b04a46c2d61cc060ae900db81f14e25604258086a11ef8411c4a9ca6376fa78c`;
- `availability-audit-v1/availability-audit-failure-v1.json`: 523 bytes, SHA-256 `4dc84456b1fbc04a989bf56fa0be7f8c312493a187ae31ba9a55a481eda235b4`;
- `availability-audit-v1/execution-failure-v1/evidence.json`: 2,251 bytes, SHA-256 `fad8f8bdb3c36c1c490752fffdc520f477dace5d5ba4a02b387118492c20af99`.

The fixed proposal remains `PROPOSAL.md`, 15,984 bytes, SHA-256 `ae6f8369c08fc357b8ef2da19bf04709b1e6b69cef510d0efdf16633e3e72ec2`, with independent review `proposal-independent-review-v1.json`, 800 bytes, SHA-256 `e3ae21d715b1a0cf2e52af7bc5a9bd0d7666c598e5042527f22df9aa8ed83816`.

The accepted precedent is `qwen-granite-matched-fresh-coverage-v1/data-audit-count-contract-v1/availability-audit-v1.json`, 70,970,556 bytes, SHA-256 `7c73eaaa80b0d549c479b3798d8fc0b1da61f2ac42b46a8713f307178ffab48c`, accepted by `availability-audit-independent-acceptance-v1.json`, 1,940 bytes, SHA-256 `d73e4f9a7637f624f743cba349d5884938b306b9de27b6ee3abfa35f6c3e6229`. That frozen audit records 1,789 coherent DEV case aliases across prefix buckets. It establishes that the loader's case ID and article hash identify the underlying article independently of the requested prefix geometry.

The failed latent-capacity audit performed no selection, tensor read, model forward, network access, GPU work, or outcome access. Its failure is an identity-category error in the new wrapper, not evidence about availability or model quality.

## Corrected candidate identity

An enumerated candidate is identified by the ordered pair `(prefix_bucket, id)`. The two prefix buckets intentionally render different prefix geometry from the same corpus article, so the same `id` may appear once in each bucket.

The repaired auditor must enforce all of the following before feasibility is reported:

1. Within each bucket, `id` is unique and `article_sha256` is unique.
2. Across the complete inventory, every repeated `id` maps to exactly one coherent corpus identity: identical `article_sha256`, `corpus_revision`, `source_file_sha256`, `split`, and `study_split`.
3. A repeated `id` with any disagreement in those fields is malformed and fails closed. A repeated article hash attached to different case IDs is also malformed and fails closed.
4. `document`, `document_sha256`, `continuation`, `continuation_sha256`, `render_checks`, and Granite-prefix quartile may differ across buckets because prefix length changes the rendered candidate. They retain the existing frozen enumerator's content-hash and rendering checks and must not be used to reject an otherwise coherent cross-bucket alias.
5. Exposure exclusion remains global by underlying `id` and `article_sha256`: if either identity is recorded as exposed, every bucket-specific candidate for that identity is excluded.

The audit inventory may retain both coherent bucket-specific candidates. It remains neutral metadata, contains no seed rank or selected marker, and does not choose which alias will enter a future cohort.

## Feasibility and later selection

The existing global matching proof is unchanged. It must prove that 64 slots—eight in each `(prefix_bucket, Granite-prefix quartile)` stratum—can be filled with globally distinct `article_sha256` values. No case or article assignment is persisted by the audit.

A later separately reviewed selector, if authorized after independent audit acceptance, must produce exactly 64 rows with globally unique `id` values and globally unique `article_sha256` values. It retains the fixed seed, 32-per-bucket and 8-per-stratum counts, complete exposure revalidation immediately before and after selection, and all existing corpus, tokenizer, renderer, quartile, order, and donor rules.

## Retry boundary

Implementation must be additive under `availability-identity-contract-v1`; the original producer, test, review, and failure artifacts remain unchanged. The repair may change only identity validation and the corresponding tests and lineage bindings. It may not change the corpus, split, bucket or quartile definitions, candidate counts, exposure inputs, dependency pins, feasibility matching, thresholds, seed policy, or no-fallback rule.

Before execution, an independent review must bind this amendment, every immutable artifact listed above, the repaired producer and tests, and prove hostile coverage for incoherent cross-bucket aliases, repeated articles under different IDs, within-bucket duplicates, exposures, and final global matching. That review may authorize one CPU-only retry. A second failure remains preserved and authorizes no further retry.

The retry remains outcome blind and selection free. No data selection, adapter implementation, tensor read, model forward, GPU phase, threshold change, or qualification may occur unless the repaired audit succeeds and is independently accepted under the original proposal's sequential authorization boundary.
