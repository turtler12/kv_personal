# Expanded-facts fresh-final CPU operations readiness

Local implementation is ready for review. No remote command, deployment, launch, source manifest creation, or evidence retrieval was performed. The original GPU final operations and frozen sources are unchanged.

## Admission and execution

`deploy_completed_expanded_facts_fresh_final_audit_v1.py deploy|launch` targets only the original campaign root on `ubuntu@209.20.157.40`, using the existing fixed-host SSH transport and pinned `runtime-v2/bin/python`. The original machine-id hash uses raw bytes, retaining its newline. The one-file source is `completed-expanded-facts-fresh-final-audit-src-v1/run_completed_expanded_facts_fresh_final_audit_v1.py`. Root supplies `deployment-manifest-completed-expanded-facts-fresh-final-audit-v1.json`; this utility never creates it.

The wrapper namespace is `completed-expanded-facts-fresh-final-cpu-audit-run-v1`. Both phases require exact hashes for all seven completed final artifacts, the three frozen final source files/manifest, accepted development and CPU admission metadata, training config and DONE, and selected step-512 checkpoint metadata. Admission requires successful final protocol completion and permits either boolean quality outcome. It does not perform scientific selection or require final quality to pass.

Deploy installs only the reviewed public auditor and its one-file manifest, under exclusive source reservation and failure receipts. Launch rechecks source and terminal metadata while holding `h100-campaign.lock`. It creates only the wrapper directory and reservation, then invokes the auditor's `require_pins`, `require_cpu_admission`, `verify_source`, and `verify_terminal` under hidden CUDA and no-bytecode imports. A failed admission leaves a permanent failure marker; existing source/run/audit attempts refuse. The wrapper never creates `expanded-facts-fresh-final-v1/audits-v1`; the auditor owns that exclusive directory and all proof attempt markers.

The identical locked open-file descriptor is passed continuously from launch to wrapper to auditor with `EXPANDED_FACTS_LOCK_FD`. Each verifies that it names the held original campaign lock. CPU children use empty `CUDA_VISIBLE_DEVICES`, offline Hugging Face, `src-v10/research` on `PYTHONPATH`, pinned runtime, no bytecode, and eight CPU threads. No GPU job or service is touched.

Wrapper command: `runtime-v2/bin/python -u completed-expanded-facts-fresh-final-audit-src-v1/run_completed_expanded_facts_fresh_final_audit_v1.py --root /home/ubuntu/cross-family-scale72-20261003`.

Wrapper metadata consists of `RESERVED.json`, `launch.json`, `auditor-launch.json`, `auditor-exit.json`, and `DONE.json` (or hashed `FAILED.json`). The terminal record binds the auditor proof and auditor DONE hashes, source, all final terminal hashes, and accepted development admission proofs. Process command/pid, chronology, lock inode, successful exit, proof schema and source/reservation chain are verified. Failure exception text and logs remain on the host.

## Completed-only retrieval

`retrieve_completed_expanded_facts_fresh_final_audit_v1.py` returns only whitelisted scalar receipt summaries while incomplete. It retrieves no partial proof, private data, or logs. The exact completed allowlist contains 12 files:

- Auditor script, one-file source manifest, source deployment reservation and receipt.
- Wrapper reservation, launch, auditor launch, auditor exit, and DONE.
- Auditor `final-cpu-audit-RESERVED.json`, `final-cpu-audit.json`, and `DONE.json` under the audit directory.

The public source file is included because the local scientific validator independently rehashes it. The wrapper runner, logs, checkpoint payloads, final cases, private text, token arrays, and private training arrays are excluded.

The proof projection is restricted to exactly `case_id`, `bucket`, `base_id_sha256`, `original_identity_sha256`, and `wrong_identity_sha256`. Every case ID must already occur in the hash-bound 3,840 final result rows. The 256-case projection, digest, source, terminal metadata, decode geometry, and privacy flags must agree. Base and factual identities are one-way hashes. Recursive payload checks reject raw prefixes/suffixes/answers, token IDs, tensors, schedules, and error text. The previously encountered schedule false positive is avoided with one exact exception: root-level `artifact_sha256.schedule` may contain a lowercase SHA256 digest; schedule arrays, malformed digests, and the same key elsewhere still refuse.

The local installer validates the complete exact file set, hashes, sizes, public source and proof contracts, privacy restrictions, and all existing destinations before writing. It preserves byte-identical evidence and refuses replacement. Its receipt truthfully discloses existing public case IDs, one-way hashes, and public auditor source transfer, with no private final text, token arrays, checkpoint/tensor payloads, or logs.

## Pending pins and validation limits

`MANIFEST_SHA256`, `AUDITOR_SHA256`, and all seven `FINAL_ARTIFACT_SHA256` values intentionally remain `None`. They must be populated from root-reviewed source and actual terminal artifacts after the final GPU run; every operation refuses before SSH while any required pin is missing. The auditor owner is still making review repairs, so its earlier draft hash is not treated as frozen. Known final source/development/training pins are already explicit. Root owns all pin integration, manifest creation, original-host execution, and production verification.

Fresh focused checks: **34 tests passed**, Ruff passed, and Pyright reported **zero errors/warnings**. Tests execute rendered deployment/collector/wrapper code locally, exercise both final quality outcomes, lock continuity and hidden CUDA, prove that the auditor alone creates its output, refuse admission failures and repeat attempts, verify exact metadata collection/installation, reject mutated terminal/process/proof chains, and cover privacy projection plus the exact schedule-digest exception. No full original-host tokenizer or final-data audit was run by these tests.

Review hashes (prospective, not deployed):

- `deploy_completed_expanded_facts_fresh_final_audit_v1.py`: `f9586dec3ac67f3038325c9ec92c4d0ebbbd3107dad7790660748ca3f2f49f60`
- `retrieve_completed_expanded_facts_fresh_final_audit_v1.py`: `388f1dd10282138dc6a57b33983bb2f4061c75d8b1d15803245940e8fb9ab91d`
- `test_expanded_facts_fresh_final_cpu_operations_v1.py`: `f8968720ef1b72c8a3dde273529fa54770d8cc904b516a3fd429c4c1f3b18b1b`
