# NQ exact document grouping candidate

Prepared locally; **51 synthetic CPU tests pass**. No corpus audit, SSH, deployment,
network, model, GPU, or model-case work was performed. Independent review remains
pending. The input inventory describes the completed v003 SQLite with 7,830 rows
and 7,400 original document payloads; these are prior inventory counts, not newly
observed grouping results.

`protocol.json` binds the corrected preregistered design, exact input inventory,
implementation bytes, existing parser/allocation helpers and original seven-error
ledger. `run_audit.py` requires the independently reviewed protocol and inventory
SHA256 values. The output directory must not exist. No automatic retry/resume or
launch/deployment operator is provided.

## Grouping contract

Every row participates in the existing observed URL/title/full-visible-hash
unions before eligibility filtering. `observed-identity-edges.jsonl` records a
spanning set of those identity edges with their observed keys; it preserves the
same equivalence relation without expanding every redundant pair. Original
URL/title mismatches remain unresolved and quarantined. No web redirect lookup,
external identity resolution, or exhaustive semantic-duplicate claim is made.

Full original visible text is read from each original zlib document payload.
Document SHA256, visible SHA256, shared-row metadata, and payload inventory must
agree; missing or inconsistent duplicates fail the audit. The original token
sidecar receives a separate hash. Normalization uses NFKC, then casefold and
Unicode `\w+` only for duplicate comparison. Inference text, token coordinates,
annotations, and prefix metadata are never rewritten. Each nonempty document is
represented by unique SHA256-first-64-bit hashes of contiguous five-word windows;
shorter documents contribute one complete window. Zero-word documents are
quarantined and retain all observed identity unions.

The join is exact **over those hashed sets**: one global document-frequency/hash
order; prefix length `n-ceil(4*n/5)+1`; increasing cardinality with the exact
`ceil(4*n/5)` lower bound; all prefix-sharing candidates; then full sorted-array
intersection and integer `5*intersection >= 4*union`. There is no approximate
candidate discovery, sampling, edge cap, or threshold fallback. Hash collisions
can alter Jaccard in either direction; collision-free lexical recall is not
claimed. Connected components are transitive, so distant endpoints in one
component need not themselves exceed 0.80.

All inferred edges retain full-document and visible-text hashes, both
cardinalities, exact intersection/union, and Jaccard. Different original document
objects are compared even when their complete visible text hashes match; repeated
questions referencing one original document payload share one shingle set.

Original input-failure, unresolved-identity and empty-document quarantine, plus
shard 0 ordinals 0–199 pilot reservation, propagate through the final components.
Only afterward is strict-support capacity recomputed. The exact reviewed v003
`allocation_witness` function is AST-extracted under its frozen source hash;
24 DEV and 64 untouched FINAL documents per budget, with its existing cross-budget
sharing rules, are unchanged. Witnesses are not adopted splits. No weaker cohort
is substituted after observing capacity.

## Resource and input boundaries

The actual runner requires Linux, limits the worker to at most two allowed CPUs,
and installs 8 GiB address-space/RSS limits, a CPU-time limit and file-size limit.
It checks peak RSS and cumulative new scratch/output disk, reserving 64 MiB for
receipts. The supervisor kills the worker process group at the 3,600-second wall
bound; normal work stops 120 seconds earlier for final hashes and receipts.
SQLite temporary files are directed into the bounded output directory. A single
decompressed payload is capped at 256 MiB; capacity exhaustion fails explicitly
rather than skipping that document or reducing candidate recall.

Per-document shingle sets use compact little-endian uint64 disk arrays. Global
frequencies and prefix postings use scratch SQLite with a 16 MiB page cache;
only one document's ordered frequency pairs, candidate IDs and one comparison
array are needed at a time. Actual corpus time/disk feasibility has **not** been
established by the synthetic tests. If these exact computations exhaust the caps,
the retained partial evidence must be reviewed before any new attempt.

The input SQLite is opened `mode=ro&immutable=1` with `query_only`; SQLite WAL,
SHM and journal files are refused. Every bound source file is hashed before and
after, including failure paths when resources permit. Changed or unverifiable
inputs block completion. Original source files are not copied into scratch or
mutated. The parent must ensure the input remains quiescent throughout the run;
file hashing is not an OS lock against an unrelated writer.

The worker imports no model/GPU libraries, clears GPU visibility, sets thread
limits, and rejects socket/child-process audit events. This is a reviewed CPU
program boundary, not a claim of a kernel network sandbox. The supervisor starts
only the same frozen worker. No download or corpus acquisition path exists.

## Output for subsequent review

- `documents.jsonl`: complete-document, visible-text, compressed-payload and
  coordinate-sidecar hashes, plus lexical/shingle counts and representative IDs.
- `observed-identity-edges.jsonl`: observed identity unions across all rows.
- `near-duplicate-edges.jsonl`: every verified distinct-document similarity edge.
- `grouping-result.json`: final components with `cluster_id`, `example_ids`,
  observed identities, `pilot_reserved`, `quarantine_reasons`,
  `strict_support_budgets`, and `eligible_case_ids_by_budget` (`16384`/`32768`).
  Quarantined components retain every member but have empty eligible lists.
  `strict_support.allocation` is the existing deterministic feasibility witness.
- `input-before.json`, `input-after.json`, `worker-status.json`, and
  `supervisor-status.json`: byte-integrity/resource/completion evidence.
  A successful worker receipt binds the result SHA256, reviewed protocol and
  input inventory. Both worker and supervisor must complete successfully.

Failure leaves logs, scratch, receipts and any `grouping-result.pending.json`
for inspection. A result filename alone is insufficient: require its successful
hash-bound worker receipt and supervisor completion. Review, cohort adoption,
disjointness certification, final split creation, and model admission flags remain
false. The inherited allocation helper's `near_duplicate_review_pending` flag is
retained until the separate independent review.

Validation:

```sh
research/kv-transfer/.venv/bin/python -m pytest -q results/qwen-ministral-long-context-20261007/nq-document-grouping-v001/test_grouping.py
```

Tests cover exhaustive and randomized exact-join/brute-force agreement, inclusive
0.80 and cardinality boundaries, global-order ties, Unicode normalization,
transitivity, quarantine/pilot boundaries, duplicate payload/metadata integrity,
compressed-data limits, unchanged existing allocation, and tiny synthetic SQLite
worker completion/input-mutation/resource-failure paths. Worker sandbox setup is
mocked in local macOS tests; real Linux admission remains an integration check.
