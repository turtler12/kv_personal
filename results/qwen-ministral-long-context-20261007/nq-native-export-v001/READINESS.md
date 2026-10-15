# NQ native DEV export v001 — local preparation

This payload exports exactly the existing strict-support witness's 24 DEV components per budget (16,384 and 32,768). Within each selected component/budget it chooses the lexicographically smallest eligible original example ID. It reserves the witness's 64 FINAL components per budget as metadata only. It does not select by model outcomes, answer location, or new eligibility criteria.

Implementation and fixture validation are complete. Independent review, a real corpus export, and model admission are **not** supplied by this preparation. The external operator must provide both positive reviews bound to the exact grouping result, grouping protocol, input database and original inventory. Test fixtures contain explicitly synthetic approvals; the implementation creates no approval.

## Preserved provenance

The exporter copies the original audit policy, inventory, complete grouping result, grouping protocol and both reviews byte-for-byte into the bundle. Complete component membership is preserved, including unused/quarantined components. Full DEV reservation is the union of all pilot components, additional DEV reservations and selected DEV panels; FINAL reservation is the exact witness panel union. The pinned original deterministic allocator is recomputed. Source SQLite row coverage and shard-0 ordinals 0–199 pilot propagation are checked independently.

The SQLite database is opened `mode=ro&immutable=1`, with `query_only=ON`; live SQLite journal/WAL/SHM files are rejected. Every referenced input and every original inventory sidecar is hashed before and after export. Source row, document and visible-text hashes are checked against the audited report. The full document is reconstructed from original tokens to verify the visible text and original-index character sidecar. Prefix text remains exactly `full_text[:cutoff]`; original question, prompt, query hash, cutoff, lengths and prefix metadata are preserved. Cutoffs inside a visible token or separator fail. HTML `None` entries and original token indices remain in the sidecar through the last whole retained visible token.

All per-annotation values in `report.annotations[].original` are preserved, with an array hash and individual annotation hashes. Every nested short-answer column is transposed losslessly to an ordered span list. Text, additional fields, duplicate spans, overlapping spans and null annotations are retained. Count, ID order, yes/no ledger and retention counts are checked. The outer annotation container was already list-expanded by the audited parser: these are exact preserved **per-annotation values**, not original outer-columnar-container bytes. The original source-row SHA remains the upstream HF row binding; the database does not contain the complete original outer row for a second independent reconstruction.

The native contract independently revalidates the exported manifest and cases before `manifest.pending.json` is promoted. The runtime consumer must independently tokenize to verify the preserved source/target document, query, framing and total counts. No tokenizer or model is loaded here.

## Bounded runner

`run_export.py` reuses the frozen grouping runner's Linux CPU affinity, memory/CPU/file-size restrictions, cooperative aggregate-output/RSS/wall checks and network/subprocess-denial hook inside the worker. The supervisor sets empty GPU visibility and kills the worker at 3,600 seconds. Limits are two CPUs, 8 GiB address space/RSS, 8 GiB per-file and cooperatively checked aggregate output. It preserves partial files and failure receipts. It does not retry, weaken gates or alter existing outputs. Local fixture tests substitute the Linux resource setup explicitly; Linux enforcement itself is inherited from the already reviewed grouping runner and is not exercised on macOS.

The output directory must not exist. Success requires matching `supervisor-status.json`, `worker-status.json`, `bundle/export-status.json` and the SHA-bound `bundle/manifest.json`. A pending manifest or a failed/missing receipt is not admitted. Failure artifacts remain available for review.

The external `--inputs` JSON contains exactly these seven references, each an absolute nonsymlink regular-file `path` plus `sha256`: `database`, `input_inventory`, `grouping_result`, `grouping_protocol`, `audit_policy`, `cohort_review`, `grouping_review`. Both reviews require `approved_for_native_dev: true` and exact `grouping_result_sha256`, `grouping_protocol_sha256`, `input_database_sha256`, `input_bindings_sha256`. Cohort review must adopt `strict_support`; grouping review supplies `near_duplicate_review_complete: true`, `dev_final_disjoint: true`, and exact full `dev_cluster_ids`/`final_cluster_ids` arrays.

After independent review, the operator can use the following shape with actual externally reviewed paths and hashes:

```text
python run_export.py --inputs /absolute/export-inputs.json \
  --inputs-sha256 REVIEWED_INPUT_REFERENCE_SHA \
  --protocol-sha256 REVIEWED_EXPORT_PROTOCOL_SHA \
  --output-dir /absolute/fresh-export-directory
```

This preparation did not execute that command against the corpus. Dependencies listed in `protocol.json` must be deployed at their preserved relative locations.

## Integration limits

“Near-duplicate review complete” means review of the fixed observed-identity plus exact hashed-shingle-set protocol. SHA256 truncation to 64 bits can alter Jaccard in either direction, and no external redirect resolution was performed. The copied grouping limitation statement remains in the manifest; this is not a claim of exhaustive semantic disjointness. FINAL output contains member IDs and panel reservation metadata only, with no FINAL prefix, question, annotation, model case or outcome.

Preparation evidence is in `preparation-verification.json`. Changes after review require a new protocol hash and fresh review; no corpus-derived artifacts are included in this source payload.
