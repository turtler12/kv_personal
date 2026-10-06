# Expanded-facts postrun CPU audit drafts

Status: local implementation in progress; no deployment, source freeze, runtime
proof, scientific result or final access is authorized by this document.

The source is `completed-expanded-facts-audit-src-v1`, containing exactly
`run_completed_expanded_facts_audits_v1.py` and
`run_completed_expanded_facts_decode_audit_v1.py`. Output is
`expanded-facts-evaluation-v1/audits-v1`. The first phase reserves
`completed-cpu-audits-RESERVED.json`, then writes
`development-tokenizer-audit.json`, `checkpoint-hash-validation.json`, and
`completed-cpu-audits.json`; the second reserves
`generated-token-decode-audit-RESERVED.json`, then writes
`generated-token-decode-audit.json`. Each phase has its corresponding FAILED
marker. Any prior output, reservation or failure refuses another attempt.

All four success outputs contain the identical strict object
`expanded_training_preparation_validation`, schema
`scale72-expanded-facts-preparation-rehash/v1`. Its exact fields are:

- Identity/admission: `schema_version`, `validation_passed=true`, `cpu_only=true`,
  `config_sha256`, `policy_sha256`, `training_source_manifest_sha256`,
  `prepare_done_sha256`, `preparation_audit_sha256`, `registry_sha256`,
  `registry_done_sha256`.
- Prepared file hashes: `schedule_sha256`, `additions_sha256`,
  `record_order_augmentations_sha256`, `record_order_augmentation_audit_sha256`,
  `hardest_color_negatives_sha256`, `hardest_color_negative_audit_sha256`.
- Retained prefix: `retained_schedule_sha256`, `retained_augmentations_sha256`,
  `retained_negatives_sha256`, `retained_schedule_rows=128`,
  `retained_augmentation_rows=128`, `retained_negative_rows=512`,
  `retained_prefix_unchanged=true`.
- Product: `schedule_rows=512`, `unique_base_ids=512`,
  `unique_factual_identities=1024`, `retained_bases=128`, `added_bases=384`,
  `contexts_per_update=4`, `questions_per_update=32`,
  `supervised_tokens_per_update=64`, `total_contexts=2048`,
  `total_questions=16384`, `total_supervised_tokens=32768`,
  `assigned_length_counts={"1024":128,"2048":128,"4096":128,"8192":128}`,
  `context_order=["original","counterfactual","permuted","permuted_counterfactual"]`.
- Reconstruction hashes and counts: `augmentation_policy_sha256`,
  `objective_policy_sha256`, `augmentation_records_sha256`,
  `negative_records_sha256`, `eligible_questions=16384`, `total_negatives`,
  `min_negatives`, `max_negatives`, `permutations_checked=512`,
  `fixed_positions=0`, `preserved_directed_adjacencies=0`,
  `normalized_config_comparison_passed=true`.
- Hashed runtime identity checks: `hashed_training_identities_checked=true`,
  `training_identity_rows=512`, `training_identities_sha256`,
  `hashed_smoke_identities_checked=true`, `smoke_identity_sha256`,
  `smoke_selected_update`,
  `smoke_selection_rule="largest_8k_max_target_tokens_then_earliest_update"`.
  The training digest uses canonical `hash_json` of the ordered list of
  `{step,base_id_sha256,case_id_sha256,counterfactual_case_id_sha256,context_id_sha256}`.
  The smoke digest uses the same selected object without `step`.
- Registry disclosure: `registry_identities=1428`,
  `registry_projection_previously_audited=true`,
  `final_identities_covered_by_test_superset=true`,
  `registry_development_bytes_read_for_exclusion`,
  `registry_test_bytes_read_for_exclusion`,
  `preparation_audit_development_bytes_read_for_exclusion`,
  `preparation_audit_test_bytes_read_for_exclusion`,
  `held_out_text_materialized_by_json_parser=true`,
  `held_out_text_fields_inspected_for_exclusion=false`,
  `held_out_identities_used_only_for_exclusion=true`,
  `postrun_registry_projection_rerun=false`,
  `postrun_preparation_audit_rerun=false`.
  The four byte counts are inherited exact integers from the hash-bound registry
  DONE and independent preparation audit, not a claim that no held-out bytes
  were ever read. This rehash does not reopen their held-out source JSON files.
- Privacy: `private_arrays_rehashed_on_original_host=true`,
  `private_arrays_transferred=false`, `private_arrays_emitted=false`,
  `private_training_ids_emitted=false`, `final_data_bytes_read=false`.

The local validator can independently assemble this whole object from config,
preparation DONE/audit, registry DONE, aggregate audits and hashed events/smoke
metadata. It must never read or request the private arrays. On-host code checks
those arrays against all declared hashes, recounts their products, independently
checks deterministic permutations and retained prefixes, and binds hashed live
training identities before emitting the object.

The other preparation object, `expanded_facts_training_preparation`, retains the
new evaluation supervisor's `verify_training_preparation` return verbatim.
Completed CPU proof separately binds the evaluator's full returned training
provenance and the terminal development supervisor's verified_training record.
All four success outputs also retain source_version/source_manifest_sha256,
audit_source_sha256 and attempt_reservation_sha256.

Actual config, train DONE, five checkpoint and ten training terminal-proof pins,
evaluation source hashes/manifest and development result pins stay unresolved
until actual completion. The checkpoint set is exactly 0/128/256/384/512.
Preparation audit is never rerun. CPU checkpoint loads use weights_only, mmap
and map_location=cpu; neither model instantiation nor CUDA initialization is
allowed. The original-host lock is held throughout and exported as
EXPANDED_FACTS_LOCK_FD for expanded preparer/evaluator admission.

Scientific decode and tokenizer contracts remain unchanged: five ×512 selector
rows, 256 paired questions/3840 rows, exact terminal-product hash map, normalized
correctness, all controls, complete forward/cache traces, frozen tokenizer and
answer/wrong-answer/EOS packing. Existing omitted-terminal-EOS and selector
product-level provenance caveats remain explicit. No likelihood or speed is
recomputed by inference, and no final file is opened.
