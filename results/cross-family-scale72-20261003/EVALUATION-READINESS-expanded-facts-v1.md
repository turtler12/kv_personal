# Development active after successful CPU preflight

The frozen bundle was deployed once. Original-host CPU preflight passed, and
fixed development launched at2026-10-06 20:10:34UTC (supervisor2739647,
worker2739866). The subsequent records below preserve earlier phases; do not
repeat them. Exact receipts and current status are in CONTINUATION.md.

# Actual training pins bound; development code deployed

The 17 completed-training pins are now populated from the rehashed actual
terminal metadata. Evaluator SHA eb7d24f62c372b61dca9267aa5aeaa068c2746225474bb791b0e0b3b94c523a2.
The two-file source manifest is d9a79e658128c45d30eb6d66d928b7465dd17eb163ea62a422ffa983e26d2128;
source deployment completed under lock inode26062851. CPU preflight is running;
GPU development has not launched. Independent local metadata adapters pass.
93 evaluator/retriever tests pass with missing-pin tests explicitly injecting
None; scientific functions and all79gates are unchanged. Runtime tensor checks
remain on the original host. Final remains disabled. Exact review evidence:
remote-evidence/expanded-facts-actual-training-binding-review-v1.json.

The original draft-readiness record below is preserved history.

# Expanded-facts evaluation draft readiness

This is a local draft for `expanded-facts-evaluation-v1`, using prospective source name `expanded-facts-evaluation-src-v1`. It has not been deployed, admitted, or run. It produces no results until the completed training pins below are resolved and the separate evaluation supervisor and operations are reviewed. No acceptance is claimed.

The scientific result schema remains `scale72-length-adaptation-evaluation/v1`. The frozen development implementation is unchanged from `evaluate_hardest_record_color_v1.py`: 512 short development questions per checkpoint, five checkpoints (2,560 selector rows), the same accuracy/NLL/earliest-step selector, 256 paired cases, 3,840 paired rows, all 79 boolean gates, controls, three repeats, warmup, fresh source prefill, cold metadata, placement and first-logit timing. Only the checkpoint cadence changes to 0/128/256/384/512, as fixed in plan v15. AST regression tests compare those function bodies directly.

Training admission uses the actual expanded APIs. `verify_training(root)` returns `(config, checkpoints, provenance)`. `verify_expanded_facts_training(root, config, policy_path)` binds the nine-file training manifest, loads the pinned expanded preparer, and calls `load_prepared`; it never reruns the preparation auditor. The existing independent audit is hash-bound and the private schedule, augmentations, and negative records are rehashed and checked in place. The immutable hardest trainer supplies the existing metric contract and verified sibling objective loader. No predecessor globals are patched.

The new proof covers 512 unique bases, 128 per assigned length, 2,048 contexts, 16,384 questions/target forwards, and 32,768 supervised tokens; each update retains 4 contexts/32 questions/64 labels. It binds all 512 event and coverage rows, hashed identities, candidate counts, and four-device memory peaks. Smoke selects the 8K update with the greatest maximum target-token count across its four contexts, breaking ties at the earliest update. CPU tensor checks verify all five checkpoints against the selected V13 parent, including payload alignment `overlap`, identical tensor shapes/dtypes, finite values, exact step-0 state, frozen state, and reported residual-state hashes.

The training supervisor uses one terminal receipt with five ordered phases: registry, prepare, audit, smoke, train. Each phase exit must equal the corresponding completed row and bind its terminal via `terminal_sha256`. Admission verifies stage chronology and supervisor completion time. GPU telemetry may contain all eight GPUs and unrelated jobs on 4–7; only 0–3 must have distinct UUIDs, at least 74,000 MiB free, and no compute process. Conflicting failure artifacts refuse admission.

Known training source manifest `2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d` and policy `88a831a77866a538a1b5e6a242cf7ad0016e8c0984e44669773478a23a99ff03` are bound, along with their actual local component hashes. The following **17 terminal pins remain `None`**, and admission refuses before reading inputs or loading tensors:

- Training config and training DONE.
- Checkpoints at 0, 128, 256, 384, and 512.
- Registry DONE, preparation DONE, independent preparation audit, smoke DONE, and terminal training supervisor.
- Registry, preparation, audit, smoke, and train exit receipts.

Prospective integration still needed: a reviewed evaluation supervisor must pass its held campaign-lock FD as `EXPANDED_FACTS_LOCK_FD` to both CPU preflight and evaluation, because frozen `load_prepared` enforces canonical host, interpreter, root, and lock. The evaluator source manifest, evaluation operations, original-host postrun CPU proofs, and independent local validator are not supplied by this draft. Completed metadata retrieval must include events, coverage, state proof, models, training policy, smoke result/DONE, and all five terminal phase receipts; private arrays and checkpoints stay on the original host.

Final is explicitly disabled at the CLI, direct `final()` entry, and `verify_training(allow_final_data=True)`, before any final-file read or output marker. The retained final scientific body is unreachable. A future accepted development result still needs an independent full 79-gate audit and a separately reviewed final-admission integration: the frozen expanded preparer deliberately refuses final attempt artifacts, so that boundary cannot be bypassed by changing globals or dropping the firewall.

Verification: 61 focused CPU tests, Ruff and Pyright. Tests include a complete synthetic 512-update admission with real small checkpoint tensors, rejection mutations, source-origin checks, and scientific AST parity. The combined fixture stubs the original-host/import boundary; source hash checks are tested separately. No actual expanded terminal evidence, production tokenizer/model integration, GPU evaluation, timing, or scientific outcome has been verified by this draft. Transformers is absent locally; no dependency was installed. No remote action or final-data access occurred.

Scientific scope remains adaptive synthetic eight-record recall over trained 1K–8K lengths, with eight dependent fact sets per development length. Native uses three target H100s and transfer uses four H100s total. The expanded recipe changes both diversity and training compute/checkpoint cadence; it is not a matched-compute attribution study. Held-out identity exclusion is covered by the existing registry proof and its truthful dev/test byte-read disclosure, without accessing final files.
