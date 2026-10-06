# Length adaptation: training complete, development evaluation launched

The bounded training candidate completed128/128 updates with exit0. Its evaluation wrapper and
supervisor passed 14 focused tests, Ruff, Pyright, compilation, root integration
review and independent critic review. The frozen source manifest is
`deployment-manifest-length-adaptation-evaluation-v1.json`; validation evidence
is `remote-evidence/local-length-adaptation-evaluation-v1-validation.json`.

The two reviewed scripts and manifest were staged once at1791162027.2205107 into
immutable `length-adaptation-evaluation-src-v1` while training continued. See
`remote-evidence/length-adaptation-evaluation-v1-deployment.json`. No evaluation
worker had launched at staging time; do not stage or mutate this source again.
The development supervisor subsequently launched once at1791165610.6956139,
PID2508965. See remote-evidence/length-adaptation-evaluation-v1-development-launch.json
and CONTINUATION.md. Inspect the live supervisor before any action; never duplicate.

After the training supervisor records `training_complete_evaluation_pending`,
inspect and retrieve only completed metadata. Rehash actual checkpoints on the
original host; never transfer them. The evaluator's CPU proof checks all five
checkpoint payloads, exact selected-parent to step-0 state, finite/frozen state,
128 schedule entries/events/coverage, policy, models, and fresh loading after
smoke. The separate preparation audit binds the schedule and actual tokenizer.

Rehash the staged source and ensure no evaluation output/receipt exists before
launch. Use runtime-v2 Python because CPU guards import Torch. The supervisor
holds the nonblocking h100-campaign.lock and admits empty GPUs0–3 only. Other
workloads occupy GPUs4–6; preserve them. The launch command, after prerequisites:

```sh
/home/ubuntu/cross-family-scale72-20261003/runtime-v2/bin/python -u /home/ubuntu/cross-family-scale72-20261003/length-adaptation-evaluation-src-v1/supervise_length_adaptation_evaluation_v1.py --phase development
```

Selection remains512 frozen short-context questions, highest accuracy, lowest
first-token NLL, then earliest step among0/32/64/96/128. Full development keeps
the same256 cases,3,840 paired/control rows and unchanged acceptance gates.
Success stops at `development_complete_independent_audit_pending`; rejection
stops at `development_rejected`. There is no automatic final.

## Independent completed-result validation

The independent validator is reviewed and ready for the completed `length-adaptation-evaluation-v1` evidence bundle. Eleven targeted tests, Ruff, Pyright, compilation and independent critic review pass; root also validated actual completed-training and parent-data metadata. Validator SHA256 is3fecbb22b639ca43638ec674947c5600c20497baa2e53bce9524a5f38ca861c9. Full result validation remains pending. It reads metadata and JSON/JSONL products only; it does not load models, checkpoint tensors, development text outside the retrieved frozen products, or final data.

It will validate all five checkpoint-selection products (512 rows each), the selected-checkpoint tie break, all 3,840 paired/control rows, exact row identities and recorded EOS behavior, recomputed quality/control/latency metrics and gates, the single development verdict, training schedule/provenance, frozen parent split exclusions, and byte-identical V13 paired cases.

Before emitting `independent-development-validation.json`, it requires four original-host CPU audit artifacts inside `length-adaptation-evaluation-v1`: `development-tokenizer-audit.json`, `checkpoint-hash-validation-v1.json`, `completed-cpu-audits.json`, and `generated-token-decode-audit-v1.json`. These bind tokenizer geometry, decoded outputs, five in-place checkpoint hashes, the selected checkpoint, and the completed development products without transferring model or checkpoint payloads.

A rejected run remains protocol-valid when every artifact is complete and internally consistent. `scientific_acceptance_passed` is computed from the frozen gates and is never inferred from process success.

Run after all evidence is retrieved:

```sh
python validate_length_adaptation_development_v1.py \
  --evidence-root remote-evidence \
  --output remote-evidence/length-adaptation-evaluation-v1/independent-development-validation.json
```

The output is created exclusively and refuses to overwrite an earlier audit.

An accepted audit must use schema
`independent-scale72-length-adaptation-development-validation/v1`, campaign
`length-adaptation-evaluation-v1`, protocol_valid and scientific_acceptance_passed
both true, exact acceptance_gates, and these top-level SHA256 bindings: selection,
paired_cases, paired_rows, paired_summary, selected_checkpoint, verdict,
provenance and candidate_train_done (each with the `_sha256` suffix).
Only then may the same supervisor run once with `--phase final`. It rechecks
the exact development supervisor/exit/DONE, independent audit, all training and
source bindings, and selected checkpoint before reading final data. Never create
acceptance metadata merely to satisfy the interface.

The reviewed CPU auditors were staged once at1791165709.9988046 into immutable
completed-length-adaptation-audit-src-v1. Their deployment manifest SHA256 is
047f6f1260c1a5d5857c6d5fe5fcace626ce84cdce3e432f0ea2343924a9b240;
see remote-evidence/completed-length-adaptation-audits-v1-deployment.json.
Fifteen tests, Ruff, Pyright, compilation and independent critic review pass.
They have not run. CPU audits must run after GPU timing finishes, on the original
host under the same lock. Do not transfer dataset/schedule/capture/checkpoint payloads. Preserve
failed audits. The producer omits terminal EOS IDs: verify recorded termination
and trace geometry without claiming the omitted ID was independently decoded.

After confirming a terminal development supervisor and no existing audit launch
or output, run the following sequentially with runtime-v2 Python, CUDA hidden,
eight CPU threads and exclusive launch/log/exit receipts:

1. completed-length-adaptation-audit-src-v1/run_completed_length_adaptation_audits_v1.py
2. completed-length-adaptation-audit-src-v1/run_completed_length_adaptation_decode_audit_v1.py

The first script produces tokenizer, checkpoint and completed-audit JSON. Only
after its successful exit may the second decode all2560 selection and3840 paired
rows. Both acquire h100-campaign.lock nonblocking. Retrieve completed metadata and
generated result rows only; reuse the already-local paired cases after matching
the remote hash. Rejected development still requires independent validation and
reporting; it never authorizes final. Do not rerun either script after outputs
exist. Preserve a failed partial audit and repair into a new source/output version.

This adaptive candidate tests synthetic eight-record recall. All four lengths
are represented in adaptation;2K–8K are no longer unseen training lengths. It
does not isolate a causal length effect or establish general-language capability.
Preserve V13's rejected outcomes and graphs.
