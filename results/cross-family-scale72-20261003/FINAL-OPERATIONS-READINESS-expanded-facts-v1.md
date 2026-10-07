# Expanded-facts fresh-final operations readiness

These utilities are ready for local integration review. They have not been deployed or run against the original host. Their source and admission pins are now bound to independently rehashed local evidence. Missing-pin mutation tests prove every operation refuses before SSH when a required binding is unresolved.

## Interface and immutable scope

- `deploy_expanded_facts_fresh_final_v1.py deploy|preflight|final` targets only `ubuntu@209.20.157.40`, `/home/ubuntu/cross-family-scale72-20261003`, source `expanded-facts-fresh-final-src-v1`, and output `expanded-facts-fresh-final-v1`.
- The source inventory is exactly `evaluate_expanded_facts_fresh_final_v1.py`, `supervise_expanded_facts_fresh_final_v1.py`, and the root-created two-file manifest. The utility does not create that manifest.
- Deploy additionally installs only the canonical aggregate `expanded-facts-evaluation-v1/independent-development-validation.json`, at its reviewed hash. Identical existing bytes are preserved; differing bytes refuse. No final dataset, checkpoint, tensor, or private training array is uploaded.
- Preflight calls `verify_sources()`, `evaluator_module()`, and `metadata_admission(evaluator)`. It never calls `bind_fresh_final_cases`. The actual four-field `verified_training` schema and the added `pinned_admission_sha256` object are tested against the core supervisor. Operations independently rehash the ten training proof receipts plus source/config/DONE and CPU proof metadata; the core handles in-place checkpoint validation.
- CPU admission uses empty CUDA visibility, pinned `runtime-v2/bin/python`, offline Hugging Face, `src-v10/research` on `PYTHONPATH`, and no bytecode writes through every dynamic import/guard. Metadata admission receives 900 seconds; source deployment receives 180 seconds.
- The original `h100-campaign.lock` stays held from metadata/GPU admission through `Popen`, and its same descriptor is inherited by the final supervisor. GPU admission is rechecked before launching only GPUs 0–3. The final supervisor then keeps that lock through its evaluator.
- Local and remote phase receipts are exclusive. Existing attempts/failure markers and predecessor final attempts refuse. Final admission failure creates an immutable launch failure marker; no failed phase is silently retried. Launcher logs have a distinct name and are never retrieved.

## Completed-only inspection

`inspect_expanded_facts_fresh_final_v1.py` uses the same fixed-host pinned-runtime SSH transport. Incomplete status returns only a whitelisted supervisor summary and the latest valid `progress.jsonl` `{stage: fresh_final, completed, total}` object. This is the actual path written by frozen `base.event`; progress text, IDs, answers, and log contents are not returned.

The exact complete allowlist has 14 artifacts: the fresh source manifest; source deployment reservation and receipt; preflight reservation and receipt; final launch reservation and receipt; final terminal supervisor and exit; output provenance; final DONE, warmup, rows, and summary. It excludes source scripts, logs, progress files, final input data, selector inputs, checkpoints, and private training arrays.

Completion checks require exit 0, process identity/chronology, the same metadata admission before and after execution, both core postrun rechecks, selected step 512 with checkpoint `6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2`, 3,840 rows/256 cases, exact 79 boolean quality gates, and every output hash. Both a passed and a failed final quality result can be retrieved after successful protocol execution; no acceptance marker is invented. All allowlisted bytes are snapshotted, validated, and rehashed before return.

The local installer uses its own `fresh_final` receipt schema because the historical generic installer rejects that kind and reports that no final artifacts were transferred. The new receipt truthfully states `final_result_artifacts_transferred=true`, `final_input_data_transferred=false`, and no frozen dataset/checkpoint/private-array transfer. It prevalidates all bytes and existing destinations before any write, refuses altered evidence, and preserves identical files.

## Bound admission evidence

Root supplied and operations independently rehashed the two-file final source manifest `3c8daec236fba00a8ee661e6a5e9f62519698650d600307348e8a5e009f4075d`, evaluator `a7c397c4c8cb6b104e527a3bedeb89147c47f8ad8627d01f2fffbd5e58579cf2`, supervisor `c20d8261ff82d4db58ab64ad5bd108c3070c56dd09929f1d04a05881945e9d66`, and accepted canonical development audit `6f9dcd8ffad1b918bc0eb6a63e4bd72582c6496094b60ea625874796de96352b`.

The five CPU bindings match the final evaluator exactly: audit source manifest `089c19556dc6d3d7705ee4154183c0b70791927a5610df9fb0a97bed070635f5`; tokenizer `f7701f51ba0c6737d0855c73b469cd5adcd4a4de1ff00b5eeda876d677311270`; checkpoints `b9ba2f850d4676c50532801ff35ee396bbe05c7fe747bd69ebc4965b1aedd3e0`; completed CPU `62f34bf7dab29897eba9ed30df1beeee8f42b2a01c2fd008f60c263be67334dd`; decode `2abfd4f337177f2ad5343c6d7e232e7d1e94fd4a4915788294cdae8b3efb863d`.

The operations metadata guard passed against the actual retrieved source/config/training/CPU/development aggregate metadata, without reading private arrays or checkpoint payloads. Root owns remote integration, deployment, and launch. No fresh-final production result or terminal receipt exists in this readiness claim.

## Local validation

Fresh focused verification: 53 tests passed; Ruff passed; Pyright reported zero errors/warnings. Tests execute the generated remote deploy and collector scripts in local fixtures, assert lock continuity/no bytecode through every guard, reject unresolved pins before network access, trip on any preflight final-data binding, exercise actual core admission shape, preserve canonical metadata, verify both final quality outcomes, mutate gate/terminal/provenance contracts, and reject non-allowlisted transfer payloads before writing. No original-host or GPU integration was performed by these tests.

Reviewed utility bytes:

- `deploy_expanded_facts_fresh_final_v1.py`: `e601808554b95e9487bc316bf58ec2bbe8e25932e3f6ab87a5271124a0725b6a`
- `inspect_expanded_facts_fresh_final_v1.py`: `1d4627426468b4f437d79f62c17e23fe8473fde44edc9703248cf825454a03a4`
- `test_expanded_facts_fresh_final_operations_v1.py`: `710c3cf32aa53c6d6ce709d68b895e8129a4ff1154bdf3b872636e548359c48b`
