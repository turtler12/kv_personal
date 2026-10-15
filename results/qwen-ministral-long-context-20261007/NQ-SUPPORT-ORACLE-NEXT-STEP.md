# Proposed native development diagnostic after prompt v002

Status: recommendation only; not preregistered, implemented or admitted.
The alignment-collision GPU panel has completed; its independent CPU audit is running.

An independent read-only review recommends a fixed support-oracle NQ diagnostic
before another prompt change. Native v002 combines invalid answer serialization
with valid but incorrect answers. All no-context responses are fenced JSON, so
their zero strict score does not establish absence of factual knowledge.

Use all 48 existing DEV identities, questions and complete annotation arrays.
Derive one continuous excerpt per case spanning every retained positive
annotation's complete long-support region and short spans. Preserve intervening
text byte-for-byte. Boundaries depend on annotations, never model outcomes.
Keep original NQ token indices while shifting character offsets; mark tokens
outside the excerpt absent. First verify, on CPU, that gold span sets can still
be expressed by the unchanged quote/occurrence adapter and scored against the
complete original annotation array. These are adapter fixtures, not predictions.

Run native, split-native and no-context with the exact v002 prompt, original
strict scorer, frozen BF16 receiver, SDPA, unconstrained greedy decoding and
256-token cap. Preserve the original budget labels only as provenance and
report actual excerpt lengths; these inputs are not 16K/32K benchmark cases.
Retain actual logits, token IDs, EOS, positions, immutable input bindings and
every failed case.

Before execution, freeze a descriptive decision rule: a gain of at least 4/24
exact answers at an original budget supports a contribution from the long-document
retrieval burden. Report paired changes and separate formatting, boundary and
valid-but-incorrect failures. Persistent projection failures show an answer-contract
problem even with supplied support. Mixed results remain mixed. Do not tune
prompt, excerpt selection or scorer after viewing results.

These are explicitly gold-assisted inputs. They are ineligible for training,
benchmark adoption, headroom certification or FINAL use. They cannot repair the
current long-context headroom or reconstruction failures, replace the unchanged
answer-independent full-prefix contract, or establish mapper quality. The same
full-length gates still have to pass later.

Implementation feasibility, exact annotation/sidecar transformation, immutable
design and resource limits require review before any run. Suggested execution
uses target-only Lily CUDA1 under the existing four locks, after the current job
finishes, with the existing 2700-second/64-GiB process-group bounds. Preserve all
original long-context results and stop after the fixed development panel.

## CPU feasibility review

The read-only review found support excerpts feasible for all 48 fixed DEV cases.
It checked 240 annotations, including 187 positive annotations and 243 short
spans. All short-span endpoints are unambiguous and match the original NQ token
sidecar. All 187 long-support projections cross removed HTML or carry projection
ambiguity; the retained visible text is available, but original table/HTML
structure is not certified. Twenty-two cases need an interval spanning multiple
long-support regions. Preserve the complete annotation arrays.

For original 16K cases, excerpt character lengths are 240 / 3,125 / 36,445
(minimum / median / maximum); for original 32K cases, 240 / 1,978.5 / 45,393.
Corresponding visible NQ token counts are 49 / 585 / 6,808 and
49 / 389.5 / 8,208. These are not model tokenizer counts: exact model lengths,
adapter round trips and resource certification remain to be checked before
preregistration or admission. See `nq-support-oracle-feasibility.json` for the
manifest hash, schema paths, limitations and required transformations.
