# NQ document grouping before model outcomes

This stage examines original complete articles before adopting a natural DEV or
final split. The v003 complete prefix audit is fixed at7,830 rows and strict-support
capacity583/137 provisional clusters. No NQ model outcomes have been read. Keep
strict support as the sole primary cohort; preserve all existing annotation,
length, headroom, sample-size and reconstruction gates. Do not select a weaker
cohort after seeing grouping counts.

Reuse the complete, hash-bound v003 SQLite ledger read-only. Preserve every existing
canonical URL/title and exact complete-visible-text hash edge across all rows,
including rows that are not eligible at either length. Use full original visible
text for duplicate detection, never retained-prefix hashes. Normalize NFKC,
case-fold and tokenize Unicode word runs solely for comparison; inference text,
original coordinate sidecars and gold annotations remain byte-for-byte unchanged.

Represent each document by a set of contiguous five-word shingles; a document with
fewer than five words has one whole-document shingle. Empty normalized documents
are quarantined. Shingles use the first64 bits of SHA256 as stable compact identities;
collisions can alter set cardinalities and Jaccard in either direction. Exact
threshold recall is asserted for the hashed sets, with the residual lexical
collision risk explicitly disclosed; no collision-free lexical guarantee is made. Add an undirected edge whenever exact set Jaccard is at least0.80.
The candidate algorithm must have complete threshold recall: global-frequency
ordered set-prefix join, prefix size n-ceil(0.80*n)+1, with cardinality bounds and
exact intersection verification. Approximate MinHash/LSH candidate discovery is not
admitted. Test the complete join against brute force before any corpus run. Edge
records retain document hashes, cardinalities, intersection/union and score.

Recompute connected components across ALL rows, then propagate every prior
unresolved identity/input failure and every shard0 source ordinal0 through199
pilot reservation. A component containing a quarantined row is not eligible.
Every question, article version, prefix and budget variant stays together. Existing
URL/title mismatch handling preserves observed redirect uncertainty; no claim of
live external redirect resolution or exhaustive semantic duplicate detection is
made. Record identities and all inferred text edges for review.

Only after grouping, recompute the existing deterministic witness for24 DEV and
64 untouched FINAL documents per budget, reporting all cross-budget overlap.
This stage does not adopt those witnesses as a split and does not generate model
outputs. Later manifests must bind grouping, input provenance, all original
annotations, exact prefix/scorer/framing protocol and split identity before a
native/no-context DEV baseline. Final model outcomes remain protected.

Run in a new immutable CPU-only attempt with two CPU cores,8GiB RSS/address-space
and added disk, one-hour wall cap, zero downloads and no model/GPU imports. Hash
the complete input ledger before and after; preserve all failures and partial
progress in the new directory. Reuse existing resource reservations for CPU audit
operators and inspect current processes before launch. Do not alter the v003 ledger.
