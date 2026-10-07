# Expanded-facts postrun CPU audit drafts

Status: local drafts implemented and checked; no deployment, source freeze, runtime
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

Actual config, train DONE, all five checkpoints, ten training terminal proofs,
and the two-file evaluation source hashes/manifest are bound from reviewed
completion metadata. All five development-result pins are now also bound to the
completed original-host evaluation artifacts retrieved in the terminal snapshot. The checkpoint set is exactly 0/128/256/384/512.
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

Local verification completed: **52 focused tests passed**; Ruff passed and
Pyright reported zero errors/warnings. Tests execute both CLI phases under one
inherited `EXPANDED_FACTS_LOCK_FD`, preserve that descriptor and lock ownership,
and reject unlocked/wrong-inode, wrong-runtime/host and CUDA admissions. Failure
receipts contain an error type and hash only; no private exception text.

A complete synthetic 512-base fixture exercises retained prefixes, all 2,048
contexts and negative records, all four proof outputs, 2,560 selector rows and
3,840 paired rows. Mutations cover stale cadence/counts, deterministic
permutations, token geometry, exclusion membership, runtime identity hashes,
largest-8K smoke tie selection, source origins, truthful byte disclosures,
integer-as-boolean claims, failed attempts and terminal/final firewall behavior.
The emitted preparation object equals the local validator's independent metadata
assembly exactly; removing every private input from that fixture does not affect
the local assembly. Scientific tokenizer, packing, paired/decode and selector
functions also match the immutable predecessor by AST comparison after names
are adapted.

The actual aggregate preparation snapshot confirms the observed schema and
counts (512 bases, 2,048 contexts, 16,384 eligible questions, 68,960 negatives,
range 2–6; development/test exclusion byte counts 940,966/3,757,134). This is
preparation evidence only. Completed training metadata has since been reviewed,
including all 27 transferred artifacts and the nine immutable source files.
Known training, evaluation-source and all five terminal development pins are
populated. The diagnostic result snapshot is
`expanded-facts-evaluation-v1-status-1791320922551245000.json`, SHA
`0b922928a773f66b0697ea3249020fd681fc01d9e9a8e0863146d8a278eb53bd`.
All 20 allowlisted result artifact hashes match. Explicit tests clear each
individual development pin and verify refusal before any runtime output.

The new independent training metadata review is
`remote-evidence/expanded-facts-independent-training-metadata-review-v1.json`.
It records exact event arithmetic, retained-prefix metadata, source/config/state
and five-stage chronology checks. The original-host CPU preflight receipt
`096903f8b314b9cc0866fa51dbf913a8e848e8c9f28b22a2931c08a7e307b251`
also matches all local declared checkpoint and training hashes; its 55-field
returned provenance equals the independent local metadata assembly. No checkpoint
or private array was read locally. Development is now terminal with status
`development_complete_independent_audit_pending` and exit 0. Its recorded
verified training matches the completed CPU preflight exactly. The terminal
receipt binds all ten selector products (five checkpoints × 512 rows), 3,840
paired rows and their completed result hashes. The on-host paired-cases digest
matches the existing local V13 copy; no new frozen data was transferred.
Scientific acceptance still requires the independent postrun CPU proofs and
local strict validator. These two CPU sources are ready for root review/freeze;
this task created no manifest and performed no deployment or remote execution.

The decoder's `artifact_sha256` map adds `schedule`, `additions`, `registry`,
`registry_done`, `prepare_done` and `preparation_audit` to the inherited result
and four preparation artifact bindings. Parent operations must pass the same
held lock descriptor to both sequential CPU commands and separately bind their
terminal wrapper receipts. Current draft review hashes (not deployment pins):

- `run_completed_expanded_facts_audits_v1.py`: `12f56af4a5b5849d35cdeb8c2f977f1b59b6f81ba04174519f0d32c4154f6da7`.

- `run_completed_expanded_facts_decode_audit_v1.py`: `ddbbc0ed458a732e654b16d3e7d8c87babdd5e813b153ba20d13fa15bbbd14f7`.

- `test_run_completed_expanded_facts_audits_v1.py`: `8aef74d354e867e84b3ce5cd903e6f89fc07cfdf850070c502a51c8997886ce3`.

- `test_run_completed_expanded_facts_decode_audit_v1.py`: `358aa86acd030a0938328b3a5e4cc64de399660283e16a4d19f309dc8694622b`.

Actual final development bindings:

- `expanded-facts-evaluation-v1-development-supervisor.json`: `21c1506f71e06a48165fa83c2ceb52c4120942e404e7a7b75ae8ecf5d22709d0`.

- `expanded-facts-evaluation-v1-development-exit.json`: `30badf977702e1bd125bb7c4170a0c95a83e163b7c6d8863d184feeb4843a6db`.

- `expanded-facts-evaluation-v1/development/DONE.json`: `3be3637a2eb3cd58cba5aeebf5874bd6c24f20adeee12a2151e9d566b5726f65`.

- `expanded-facts-evaluation-v1/development/paired-rows.jsonl`: `5b01d6d9a85cb90e52787377496158714b6cfb8fb26b94f24cb7d505141bff37`.

- `expanded-facts-evaluation-v1/provenance.json`: `8ec5f9d5211a8127bf3de3a1fd53386d458560cd2d8e5f6a22f53f83f62ae1af`.

