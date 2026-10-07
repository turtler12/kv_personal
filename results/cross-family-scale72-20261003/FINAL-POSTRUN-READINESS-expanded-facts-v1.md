# Expanded-facts fresh-final post-run readiness

Status: **local fail-closed draft; final remains unused**.

`run_completed_expanded_facts_fresh_final_audit_v1.py` is the original-host CPU proof. It
requires the inherited `EXPANDED_FACTS_LOCK_FD`, the pinned runtime interpreter and machine,
`CUDA_VISIBLE_DEVICES=''`, the frozen final source, the accepted-development canonical audit and
four completed CPU proofs, and one immutable successful final attempt. All unresolved final
artifact pins are checked before helper imports or any private final path is opened.

The auditor exclusively creates `expanded-facts-fresh-final-v1/audits-v1` with:

- `final-cpu-audit-RESERVED.json`
- `final-cpu-audit.json` and `DONE.json` on success
- `final-cpu-audit-FAILED.json` with only error type and error hash on failure

The proof reuses the manifest-bound expanded-facts CPU tokenizer, production teacher-forcing,
and generated-row decoder helpers. Private final cases remain on the original host. The only
case-level export is an ordered projection containing the authorized row case ID, length bucket,
and SHA-256 values for base, original identity, and counterfactual identity. The proof contains no
prefix, suffix, raw case answer, token array, checkpoint, tensor, or final-case file.

The remote proof establishes 256 cases, 3,840 rows, 64 cases per length, 64 shared fact sets with
one case at each length, 128 stable factual identities, exact test-split ownership, zero
train/development/warmup identity overlap, and zero historical-exclusion overlap. It independently
checks tokenizer boundaries, 512 factual/counterfactual teacher-forcing answer-plus-EOS pairs,
row token geometry, and the initial target traces that distinguish native full-prefill,
split-native prefix caching, and the tokenized empty-context control. It reuses the frozen
development raw-geometry verifier for all 3,840 rows. Before tokenization it also rehashes the
expanded config, V13 adoption and five inherited splits, exclusion registry, public/staging model
manifests, and every source/target tokenizer-model file against the completed development
tokenizer proof. Correctness and the selected step-512 checkpoint are then checked. Runtime
placement, numerical policy, model dtype, final receipts, source, development acceptance, and
post-run metadata rehashes are all bound.

Generated runtime EOS and supervised EOS are deliberately separate claims. The target generation
configuration and teacher-forcing labels prove the supervised EOS ID. The producer omits a
terminal EOS ID from `generated_ids`, so the decoder verifies the stored termination flag and
forward/cache trace and compares dense/sparse behavior as `(generated_ids, terminated)`; it does
not claim to recover an omitted terminal token.

`validate_expanded_facts_fresh_final_v1.py` reads transferred metadata and authorized final rows
only. It refuses any retrieved private final cases. It validates the CPU proof/source/reservation/
DONE chain. Retrieval contains the two-file final source manifest but not copies of the evaluator
or supervisor; the validator rehashes the reviewed local scripts and requires their hashes to
match that exact transferred manifest. It reconstructs minimal cases from row gold fields plus
the one-way projection, and uses
the hash-pinned V13 row contract to check the full arm/repeat/order product, raw geometry, paired
latency and quality metrics, summary, and all 79 final gates. Scientific quality may pass or fail;
protocol validity is reported separately.

Known immutable bindings are populated for the frozen final source, selected checkpoint/training,
canonical accepted-development audit, and completed development CPU proofs. These values remain
unresolved and keep both entrypoints fail-closed until one final and its CPU proof exist:

- the seven terminal final artifact hashes
- the post-final CPU auditor source manifest and script hashes in the local validator
- reservation, final CPU proof, and post-final CPU DONE hashes

Deployment and retrieval should use a one-file CPU audit source, retain the inherited campaign
lock across the complete child lifetime, hide CUDA, reserve source/output/client attempts
exclusively, transfer no log or private input, and retrieve only the source manifest, safe
projection proof, DONE/reservation, final metadata/rows/summary/warmup, and terminal receipts.
