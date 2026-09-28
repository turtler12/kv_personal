# Memory3 launcher and probe-verifier review

## Verdict

The launcher uses the final reviewed sources, preserves the two failed memory runs, restarts from the original V2 warm start, and writes only new memory3 paths. The phase-journal verifier matches the final campaign event order and fails closed on missing, late, duplicate, or row-inconsistent events. The source hashes are:

- campaign `c9dfb8e74fd0d99c6e340918e82acf3003cc4e42c9160aeee74a6a7be64a496f`;
- adapter `35accbea3d1d27eba1dd5c710c60a5de76845d5a06688e2846e4c0ebec674070`;
- launcher `c3f6e6791845312ebf711ebd997a850a74520d5c7b980e05c49b9a9d5f130958`;
- verifier `4c97fd442c8a254567530a54cc2a5f82e2b858edf6ce97176a58d7b773cfaf06`.

The two provenance/readiness gaps found in the initial review are repaired. The verifier now binds the probe launch to the exact launcher, readiness map, complete config arguments, and duplicate-free command. The full launcher now requires and records a schema-checked operational review bound to the probe result, log, memory samples, and summary. No code blocker remains; the probe remains fail-closed until final readiness assembly.

## Correct launcher behavior

[`run-multiquery-memory3-v1.py`](run-multiquery-memory3-v1.py) checks the live campaign and adapter against the memory3 amendment, checks the unchanged scientific hypothesis, and verifies every entry in the prelaunch `frozen_files` map before starting a process. Its command preserves FP16/eager target execution, online supervision, equal eight-query training, the 0.75 MPS cap, empty-cache cadence one, seed 20260926, and the original `mps-qwen-phi-train-v2/best.pt` warm start.

Probe and full outputs are new memory3 directories. The probe uses the new stress capture and old eight-case development capture; the full run uses the frozen scale-v1 train and development captures. The full branch reruns the verifier and rehashes every file listed in the probe result. Probe checkpoints are never supplied to the full command.

The launcher reads the prior memory2 launch and exit records only. It does not write into the memory2 directory or its evidence files. The final readiness map should include the memory2 launch, exit, `FAILED.json`, failure report, training journal, and log hashes as planned. That makes the preserved failure proof immutable at launch rather than relying only on the exit-code value.

The new output directory and launch/log files are protected against collision. The exit record uses `write_text` rather than exclusive creation, but the new output/launch checks make accidental reuse unlikely; this is not a memory2-evidence risk.

## Phase-journal verification

The final campaign emits `query_start` before each query, `prefix_mse_backward_complete` after query-zero MSE host materialization, and `train` after the optimizer step and cleanup. [`verify-multiquery-memory3-probe-v1.py`](verify-multiquery-memory3-probe-v1.py) consumes exactly that grammar:

1. each recorded training step must have query starts in index order;
2. exactly one MSE-complete event must immediately follow query-zero start;
3. its finite MSE must equal the training row's MSE;
4. later query starts must follow, if present;
5. the terminal train event, excluding only `event` and `time`, must equal the complete `training.jsonl` row;
6. no extra selected phase event may remain.

The count identity `query_total + 2 * training_steps` is correct: one start per query, one MSE-complete event per prefix, and one train event per prefix. It also handles single-query natural and comparison steps correctly. A malformed JSON phase line is ignored, but if it was a required event the order/count contract then fails. The result hashes the complete phase log alongside launch, exit, config, training rows, checkpoint, development rows, amendment, hypothesis, selection, audit, and verifier.

I added [`test-verify-multiquery-memory3.py`](test-verify-multiquery-memory3.py), which builds a complete synthetic probe and executes the real verifier in a fresh process. The valid campaign journal passes. Missing MSE, MSE after query one, duplicate MSE, train-event/row mismatch, config-cap drift, duplicate command options, and prelaunch-hash drift all fail without writing a result. Eight tests pass. The preserved test log SHA256 is `7862e3e2f519df663d4f8d010e2b25ffd60fd52e8ea7bd5f1e40a5e19c619593`; test source SHA256 is `56ef38a591997f50e9fa7cd7966f99bed3497628ca323eb2768b450f58436ba7`.

## Resolved: launch and config binding

The verifier checks `launch.output`, `launch.prelaunch_sha256`, and `launch.launcher_sha256`, revalidates every current readiness-map file, and requires the complete campaign argument dictionary including defaults. Device, dtype, attention, supervision-switch flag, rank, residual rank, learning rate, seed, MPS fraction, empty-cache cadence, manifest, case/capture paths, checkpoint, and output are bound to the intended probe contract.

The launch command is parsed separately. Its executable/module prefix must be exact, its option set must be complete, no option may repeat, the switch flag must be valueless and true, and each other parsed value must equal the corresponding frozen argument. The synthetic config-cap, duplicate-option, and readiness-binding checks confirm this contract fails closed.

The config execution-source hashes and copied bytes retain the campaign/adapter checks. The result hashes the launch record, which durably carries the reviewed launcher and readiness hashes. This repair is sufficient for the frozen workflow.

## Resolved: post-probe operational review for the full launch

Exit zero and the verifier establish functional completion under the MPS cap. The recorded allocator values are explicitly non-peak observations and cannot exclude sustained host paging or system-wide memory pressure. The full branch now requires a separate process/system sampling review.

The required artifact must contain:

- schema `mesh-multiquery-operational-review/v1`, `quality_certified=false`, and `operational_pressure_acceptable=true`;
- hashes of the probe result, phase log, process/system sample journal, and memory summary;
- a nonempty rationale for the pressure assessment.

The launcher requires hashes for the probe result, probe log, memory-sample journal, and memory summary, validates every listed evidence hash, and records `operational_review_sha256` in the full launch record (`null` for the probe launch). This criterion permits incidental swap activity. It rejects sustained operational pressure that makes a 6,144-step run unsafe or impractical, without inferring acceptability from MPS allocator counters alone.

## Additional observations

The verifier uses Python `assert`; the launcher invokes it with the ordinary interpreter and no `-O`, so checks are active in this frozen workflow. Explicit exceptions would be stronger for standalone use but are not the present blocker.

The expanded selection and derived capture now exist: 53 cases, 212 steps, and 1,472 query losses; selection SHA256 `743e824d54de4dbb0c823ed74557a538f7c1eb307b425c33acd47d70541cf3f6`. Detailed dataset/geometry validation is owned by the preparation lane and is outside this autograd/launcher review. The final prelaunch readiness file is not yet present, so the launcher remains fail-closed. Once assembled, readiness must bind the final launcher, verifier, amendment, hypothesis, source files, selection generator/plan, capture metadata, data audit, both implementation reviews and test logs, and immutable memory1/memory2 failure evidence.

The verifier correctly marks probe quality uncertified and checkpoint promotion disallowed. Passing the execution and operational gates authorizes only a clean restart from the original warm start; it does not support a quality claim or reuse of a failed/probe checkpoint.

The separately preserved memory3 scorer log records 15 passing tests and has SHA256 `2ec997243ab7357694dc6efc13016025e5b6d5e0c2922e7b76b97f81e91e5ca8`. Ruff and Pyright pass across the launcher, verifier, synthetic verifier test, scorer, and scorer test.
