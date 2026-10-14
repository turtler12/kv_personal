# Fast-8 GPU evaluation successor

This source successor is not a training or evaluation completion receipt. Keep
installed evaluation-src-v1 and the abandoned unlaunched v2 drafts unchanged.
The direct training-v5 launch is the active lineage; no controller5 exists.

`admit_training_checkpoints_v4.py` requires externally verified actual hashes for
`source_resolution_receipt`, `supervisor_done` and `training_launch_receipt`.
These refer to mapper-training-source-resolution-v5.json,
mapper-training-supervisor-v5/DONE.json and mapper-training-launch-v5.json.
The complete direct source9/deployment/phase chain, preparation, selected parent,
capacity proof and 45 checkpoints remain mandatory. Each train arm uses the
first eight of the 64 prepared bases in unchanged order; smoke uses one base.
Future supervisor completion must come from actual terminal bytes.

Build `evaluation-src-v3-deployment.json` with `build_evaluation_source_v3.py`
only after all source pins are resolved. It preserves the exact resolved source9
donor, including verifier4's already resolved capacity-DONE literal, and adds an
explicit public-source closure. Builder and deployer perform source-text/AST/hash
bookkeeping only. They do not import model/runtime modules, run tests or launch
a CPU-only preflight. `deploy_evaluation_source_v3.py` requires the reviewed
builder SHA and externally reviewed payload hash, installs exclusively and
reports `source_installed_gpu_worker_admission_required`. Root owns execution.

Use runtime-v3 Python with PYTHONDONTWRITEBYTECODE=1, offline model flags,
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True and the new source plus its
research directory on PYTHONPATH. The existing GPU lease supervisor owns the
campaign and all eight GPU leases. Each phase command starts with the Python
path followed immediately by its source script. Do not insert interpreter flags
before the script or pre-hold the supervisor's locks. No retries, overwrite or
termination of other workloads are authorized by this note.

The development GPU phase calls `run_evaluation_campaign_v3.py` with root,
source manifest/hash and the actual three-key training-terminal map/hash. Output
is fixed to `evaluation-campaign-v3`. It admits training/models/preparation,
freezes the prospective protocol, runs smoke and all 28,800 development rows,
then calls `audit_evaluation_stage_v3.run(host, runtime, ...)` in the same worker.
The verifier independently reconstructs expected cases and provenance and reads
serialized stage products. It checks exact EOS/output, geometry, controls,
latency arithmetic, warmups, transitions and live source/runtime/leases outside
the measured timing interval. Receipts are in `development-verification`.

There is no standalone CPU verifier CLI. The verification receipts truthfully
record execution_mode=gpu_evaluation_process, separate_process=false,
cpu_only=false, actual CUDA state, PID, source-manifest hash and lease digest.
EXECUTION.json binds that stage's actual worker; its verifier must match that
worker. This is independently reconstructed, source-reviewed verification
within one process, not process-isolated verification. Tokenization, hashing
and JSON bookkeeping still run on CPU within the GPU worker.

Final is a separate GPU phase/process. Supply real externally verified protocol,
development-stage DONE and development-verification DONE hashes to
`run_final_evaluation_v3.py`, together with the same source/training roots.
Use --verification for the development-verification directory and
--expected-verification-done-sha256 for its actual terminal digest. The final
gate replays the historical development worker/hash graph without equating its
PID or lease descriptors to the new final worker. Current final host/leases are
verified independently, with honest pre-model CUDA state. No final private path
is derived, hashed or read before this gate and the one-shot measurement guard.

Final output is `evaluation-final-campaign-v3`. After all 28,800 final rows and
the actual final stage DONE, the same final GPU worker calls
`audit_final_evaluation_stage_v3.run(host, runtime, ...)`. Its measured-DONE-bound
verification reads final input only for reconstruction, compares all outputs
and leaves the original final measurement marker unchanged. Receipts are in
`final-verification`. The shared `evaluation-final-attempt-v1` marker remains
the one-shot guard across source versions.

All six configurations, five lengths, 64 development/final bases, three paired
repeats and controls are mandatory. Quality does not gate completion or select
configurations. Report the eight-base training pilot, shared-base dependence,
synthetic recall, unequal tokens/compute at fixed updates, YaRN2, placement and
fresh-source/cold-metadata timing. Preserve failed outcomes.

Validation limit: these successor wrappers have received source/ABI and syntax
inspection only under the user's no-CPU-job instruction. No pytest, lint/type
process, runtime import preflight, model load or GPU test was executed for them.
Source packaging is bookkeeping, not evidence of runtime integration success.

The reviewed source-only payload is `evaluation-src-v3-deployment.json`, with
95 source files plus its manifest. All 70 donor source files were preserved
byte-for-byte. Payload SHA256:
`89c0f37107f99089e5caa4760a1c477969ad56926a7a45200d2782652c6e8b55`.
Manifest SHA256:
`c8ee62eb26f131afd730c05997c6c8e867400c463b3dfdb1d58dd66cff9a5e87`.
Builder SHA256:
`74f2cb8a0f5334791cce7f556101c99c3bb15689dcbe0c1cbb574a71297c8aa1`.
Deployer SHA256:
`5d3c7903d2a02df7eeb371904f66fda18b8b158495af5f2e486e13f74ad38867`.
The final bookkeeping parsed packaged Python and the remote installer as Python
3.10 syntax and rechecked every manifest digest. It did not import campaign
modules or run validation jobs. Source installation is independent of later
evaluation admission, which still requires actual completion and process exits.
