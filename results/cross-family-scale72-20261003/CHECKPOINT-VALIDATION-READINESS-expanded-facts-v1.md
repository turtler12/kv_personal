# Expanded-facts checkpoint and development validation readiness

This is a read-only implementation map, written on 2026-10-05. It is not a
completed training, checkpoint, preparation, or development validation. The
current run was launched with supervisor PID 2655757; actual preparation and
training terminal artifacts were not available to this review. No remote
commands, private data retrieval, final-file access, checkpoint loads, or GPU
work were performed. No frozen source was changed.

## Smallest safe continuation

Keep the completed hardest-color scientific evaluation/decode checks. Implement
new expanded-candidate adapters for training admission, preparation rehash,
terminal receipts and local provenance; do not change scientific thresholds or
mutate constants in preserved modules. The new evaluator is separately owned.
After terminal development, retain the existing two-phase CPU proof sequence:

1. On the original host, verify the completed expanded training and all five
   checkpoint payloads, rehash private preparation inputs in place, and write
   the tokenizer, checkpoint-hash and completed-CPU receipts.
2. Decode all five selector products and completed paired rows using the pinned
   local tokenizer; bind the first phase, terminal development products and
   source manifests in a separate decode proof.
3. Locally validate transferred aggregate metadata and already-authorized
   development rows, independently recompute selection/quality/controls/latency
   and all 79 gates, then write a new canonical development audit. Require both
   CPU phases before declaring protocol validity. Acceptance and protocol
   validity remain distinct; a valid rejection is an expected outcome.

Suggested successor identities are `completed-expanded-facts-audit-src-v1`,
`expanded-facts-evaluation-v1/audits-v1`, and schemas beginning
`scale72-expanded-facts-`. These are prospective names, not existing evidence.
The two CPU source hashes and their manifest must be frozen after the evaluator
is final. Keep missing pins explicit and fail closed.

## Frozen source and policy bindings available now

The exact nine-file training manifest is
`deployment-manifest-expanded-facts-v1.json`, SHA256
`2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d`.
Its version is `expanded-facts-src-v1`; validate its complete inventory and each
file, including the bundled `independent-early-layer-validation.json`.

- Training driver: `68e960ad8b5b2772d8b161fc5d2373c7846142f22bf4f352ea1145a3fd70de35`.
- Preparer: `526936d386d01ef6175d7aa78d07c9fb34d55e08208dc56070e7703f8ad32c7d`.
- Independent preparation auditor: `f17508eeb65d3d6c99a9c55afcae1e5c8a0e16758dc08ff8bd227d8fdea79b2c`.
- Identity projection helper: `a468f072cf4a66bbf6c7a4ef5c06bf4c41af64a22c9586ef3cc7fd926483200e`.
- Training supervisor: `deff61712ad04869cf8521129c1de25ae8a849c4ffa21708e241290c270ea41f`.
- Policy: `88a831a77866a538a1b5e6a242cf7ad0016e8c0984e44669773478a23a99ff03`.
- Prospective plan v15: `f0ed226167b5effac6bc6849b0e72dbc137c9528842f58f9a7b29f1a645eaa29`.
- Bundled canonical early-layer diagnostic audit: `a86be4c7551b1fc1720ddeea10394ebecf304bbfc063af542ba6560915acfc11`.

The executable dependency is still the immutable
`hardest-record-color-src-v1` manifest
`06565608728663d20a3c27aa3e07f6a679faa989eeee91b79dfa0d8e5b761184`:
its trainer is `97e577a13588abad28771913c56467cf5e462b779a9961ec1e315d20d99aa1d0`
and hardest-color objective is
`7cf537fddec68c75c2d48d9552636bbf7f5e886864a634de60abf9a4ec1f0def`.
The production implementation remains `src-v10` manifest
`58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6`.
The fresh original V13 step-1024 parent remains
`3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5`.

These are three different source origins: expanded orchestration/preparation,
frozen hardest-color training/objective helpers, and frozen production/model
loading/packing. Record each separately. There is no new expanded objective
file, and the expanded driver has neither `_load_bound` nor `objective_module`.
Use its preparer's verified admission API rather than calling the prior
trainer's 128-row `_load_bound` against expanded outputs. Verify sibling module
`__file__`/spec origins before use, reject wrong cached origins, and keep
`sys.dont_write_bytecode=True` across all dynamic imports and validation.
The expanded preparer's `load_prepared` requires canonical original-host paths,
`runtime-v2/bin/python` and the held `EXPANDED_FACTS_LOCK_FD`, including CPU use.

## Preparation proof adapter

Consume the existing `expanded-facts-v1/config.json`,
`prepare/DONE.json`, `prepare/independent-audit.json`, both reservation receipts,
and both aggregate audits. The independent schema is
`scale72-expanded-facts-preparation-audit/v1`. Do not rerun its `audit()` after
training: it exclusively reserves an attempt and refuses existing audit markers
or a preparation failure. Rehash/recount the successful prepared inputs without
creating another preparation attempt.

The six prepared artifact fields are `schedule_sha256`, `additions_sha256`,
`record_order_augmentations_sha256`, `record_order_augmentation_audit_sha256`,
`hardest_color_negatives_sha256`, and `hardest_color_negative_audit_sha256`.
The registry fields are `registry_sha256` and `registry_done_sha256`.
Match each actual on-host hash to config, preparation DONE and independent
proof; only digest/count metadata is transferable. The schedule/additions,
permutation/candidate arrays and registry remain on the original host.

Require 512 unique bases, 1,024 factual identities, 128 retained + 384 added,
128 assigned bases per length, 512 schedule/augmentation rows, 2,048 ordered
negative-context rows, 16,384 eligible questions and 32,768 answer/EOS labels.
Per update remains four contexts, 32 questions, 64 labels, equal weights 0.25.
Recount all candidate sets/aggregate values, including zero collision and zero
ineligible-context counts. Bind actual aggregate candidate totals; do not reuse
the predecessor's 17,504 negatives or assume every base has the same count.

The retained 128 schedule objects, first 128 augmentation records and first
512 negative records must match their separately hash-bound predecessor
prefixes. The combined files have new hashes. Do not retain the old whole-file
byte-identity assertion against record-order files or compare the new combined
schedule SHA to `neighbor_margin_schedule_sha256`: inherited predecessor fields
continue to describe history. New `schedule_sha256` describes current training.

Recompute the complete allowed config delta from the hardest config, including
new artifact/registry/predecessor hashes and generation/assignment/order/count/
cadence fields. Preserve all other keys and types. Policy training values are
nested under `training`; augmentation is `training.augmentation`, not the old
top-level policy field. Preparation uses `assigned_length_counts`,
`minimum_negatives`/`maximum_negatives` in its independent proof, and
`min_negatives`/`max_negatives` in the negative aggregate. It does not emit the
old `record_order_config_comparison`, `augmentation_records_sha256`, or
`negative_records_sha256` as top-level independent-proof fields; compute the
latter two from on-host arrays and compare their aggregate-file counterparts.

Bind the registry's successful DONE and source hash. Its 1,428 exclusions are
424 current stored identities plus 1,004 historical exclusions. The frozen final
pool is covered through the hash-bound test-superset derivation proof; never
open `final.json`. Do not copy the old blanket claim that no held-out file bytes
were read: registry construction and independent preparation audit explicitly
read development/test JSON bytes only for stored-identity exclusion. Preserve
the exact byte ledger and fields declaring JSON-parser text materialization,
no text-field inspection/ranking/outcome access, no training on held-out
examples, and zero final-file bytes read. Postrun checks can bind and rehash
these existing proofs/registry without another held-out JSON projection.

## Training receipts, smoke and five-checkpoint proof

The current supervisor writes **one**
`expanded-facts-v1-supervisor.json`. Terminal success must have
`status=training_complete_evaluation_pending`, `stage=complete`, correct
candidate/source/policy/manifest, no failure claims, and exactly these completed
stages in order: `registry`, `prepare`, `audit`, `smoke`, `train`.
Each stage is duplicated exactly in `expanded-facts-v1-{stage}-exit.json` with
integer exit code zero, worker PID, finite ordered `started`/`finished`,
admission, and **`terminal_sha256`**. That field points respectively to registry
DONE, preparation DONE, independent preparation audit, smoke DONE and train
DONE. The old split prepare/audit/GPU supervisors and `done_sha256` receipt
adapter do not apply. Require chronological stage completion and terminal
supervisor completion before evaluation or result transfer.

Smoke metadata chooses `selected_update` by the largest maximum of all four
context target-token lengths among 8K cases, tie-breaking by earliest frozen
update. The literal rule is
`largest_8k_max_target_tokens_then_earliest_update`. Recompute it on-host from
schedule+augmentations; the predecessor's first-8K rule is wrong here. Match
hashed base/case/context identities and candidate counts to that exact row.
Require scratch-runtime-only, fresh parent before smoke and train, finite
nonzero residual gradients/state change, exact BF16 numerical/placement
controls, all four positive GPU peaks and no capture artifacts.

Require exactly these checkpoint filenames, in this order:
`step-00000.pt`, `step-00128.pt`, `step-00256.pt`, `step-00384.pt`,
`step-00512.pt`. Reject the old 0/32/64/96/128 set even though both sets have five
files. Rehash all five in place, and load each only on CPU with
`weights_only=True`, `map_location="cpu"`, `mmap=True`; never instantiate model
weights or initialize CUDA for this proof. The legacy save helper stores the
**expanded config supplied by the new driver**, with state_dict, step,
source/target, rank and alignment `overlap`; it does not stamp a legacy training
candidate into these payloads.

For every payload, bind the exact expanded config and step, rank 64,
source/target paths, complete tensor-state keys/shapes/dtypes, finiteness and
actual tensor hashes. The seven frozen names are weight, bias, selected,
x_mean, x_scale, y_mean and y_scale; they must stay bit-identical to step zero
and each state-proof report. Verify down/up hashes against each report, with
training checkpoints changed from the initial residual state. The entire
step-zero mapper tensor state must equal the hash-bound original V13 parent;
its file SHA need not equal the parent's or any prior run's serialized file.
Recheck smoke's before-state against the same parent. The proof schema remains
`scale72-expanded-facts/v1` with five reports, the exact new step list,
`all_floating_state_finite=true`,
`frozen_state_bit_identical_all_checkpoints=true`, and
`cross_run_bit_identity_required=false`.

Require exactly 512 events and coverage rows with integer sequential steps
1–512, 512 unique hashed bases, 128 per length and all four hashed context IDs.
On-host checks tie these hashes to prepared private records. Recompute finite
`loss = ce + 0.05*mse + 0.1*hinge`, the unchanged hardest-color margin and
32-question/32-forward/64-label gates, context geometry and negative totals.
Train DONE uses `updates=512`, `unique_training_bases=512`,
`total_contexts=2048`, `total_questions=16384`,
`total_supervised_tokens=32768`; it binds config, policy, preparation audit,
current private artifact hashes, smoke DONE, five checkpoints and these exact
metadata hashes: `events_sha256`, `coverage_sha256`, `state_proof_sha256`,
`models_sha256`, `training_policy_sha256`. Preserve residual-only policy,
frozen models, placement and numerical checks; no cosine term is introduced.

## Selector, paired results and local validator

Keep five selector products, each with 512 unique frozen development questions:
2,560 total selector rows and ten row/summary file hashes. Only their checkpoint
step filenames change. Recompute the exact maximum-accuracy, minimum-gold-NLL,
earliest-step rule. Require candidate checkpoint paths/hashes and terminal
`selection_products_sha256` for all five. Preserve the existing caveat that
selector rows omit per-row stage/checkpoint provenance; optional such fields
must not contradict product-level provenance. Do not invent missing fields or
choose a different checkpoint based on paired outcomes.

Keep the same 256 paired development questions from eight fact sets per length,
3,840 rows and exact case/arm/repeat product: native/dense/sparse three balanced
repeats each, six controls once each. Preserve native/transfer answer and
termination parity, first-answer-logit timing, fresh-source/cold-metadata
boundaries, raw total latency recomputation, precision/chunk 8, cache/forward
geometry, native three-H100 versus transfer four-H100 placement, literal-zero
and counterfactual controls. All 79 gates must remain complete strict booleans
in recomputed, stored verdict and independent audit claims. Keep the existing
EOS limitation: these rows omit the terminal EOS ID, so tokenizer decoding plus
trace/termination checks cannot recover that omitted ID.

The local strict validator should replace only candidate training/preparation/
receipt/provenance adapters and pin sets. It must independently assemble and
compare the new on-host preparation-rehash proof on all four CPU success
outputs, including registry/additions/count/prefix/smoke-identity claims.
Preserve source/attempt/wrapper hashes, terminal status/exit semantics,
exclusive RESERVED/FAILED handling, final firewall and no-retry behavior.
No current-candidate failed-evaluation recovery lineage exists or should be
invented. Historical source/evidence references remain their real names.

Current `inspect_expanded_facts_v1.py` intentionally does not retrieve
`train/events.jsonl`, `coverage.json`, `models.json`, or
`training-policy.json`. A future completed-training metadata-only retrieval
extension is needed for local arithmetic/placement validation; it must require
terminal training and verify these files against train DONE before transfer.
Do not broaden it to datasets, additions, schedules, registries, permutations,
candidate arrays, checkpoints, model files, tensors or logs. Development result
retrieval and original-host tokenizer access remain separately controlled.

## Pins still unknown; admission must refuse until resolved

At this review, no actual expanded config, preparation, smoke or train
completion digest is claimed. Required future bindings are:

- Actual config SHA, prepare DONE/reservation SHA, independent preparation
  audit/reservation SHA, both aggregate audit SHAs, six private artifact SHAs,
  and registry DONE/reservation/registry digests with their successful exits.
- Smoke DONE/result/reservation and smoke exit; train DONE/reservation, all
  five exact checkpoint SHAs, event/coverage/state/models/policy SHAs, train
  exit and terminal supervisor SHA. These must come from actual completed
  artifacts, not hashes of prospective schemas or copied predecessor values.
- Final expanded evaluator/supervisor hashes and evaluation manifest; actual
  preflight receipt, development supervisor/exit/DONE, provenance, selection,
  all selector products, paired rows and paired-case/data lineage hashes.
- Final two-file postrun CPU source hashes/manifest, deployment/launch and
  exclusive reservation hashes, all four successful proof hashes, both CPU
  terminal exits and wrapper DONE. Unfinished or failed phases do not qualify.

This map establishes adapter readiness only. Actual 512-base original-host
preparation, fresh-parent tensor validation, training completion, scientific
quality, timing and controls remain unobserved here. Any future conclusion must
retain synthetic/development/adaptive-selection limitations and the inseparable
changes in training diversity, fourfold compute and checkpoint cadence.

## Review evidence

The inspected completed predecessors were
`run_completed_hardest_record_color_audits_v1.py`
(`283c9e98348a5b91a04b3d068e692c93f84c858bf25b9b0cac44e8db3f8f5716`),
`run_completed_hardest_record_color_decode_audit_v1.py`
(`7b7592c70cf2538ed63ec208d15201cd0423c889554117a0710e8dbf4fc6b9a9`),
and `validate_hardest_record_color_development_v1.py`
(`a3c5dc583b6e67229783e0ecbd25e7abf6b52e474184c4f0d4f7102dc439ddd2`).
Relevant interfaces are the CPU adapter's `verify_training_with_evaluator`,
`verify_record_order_preparation`, `verify_training_identity_hashes`,
`terminal_evaluation` and `run_completed_audits`; decoder
`audit_selection_products`; local validator `_training_receipt_hashes`,
`_validate_candidate_preparation`, `_validate_training` and
`_validate_objective_metrics`; expanded preparer's `config_for`,
`verify_prepared` and `load_prepared`; expanded trainer's `choose_smoke`,
`run_update` and `execute`; and supervisor `run_stage`/`stage_terminal`.
These references explain the proposed adapter boundaries, not new production
validation results. Documentation creation was the only filesystem mutation.
