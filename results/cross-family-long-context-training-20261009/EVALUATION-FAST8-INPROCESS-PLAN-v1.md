# Fast-8 evaluation successor and in-process verification

This is a continuation plan, not an execution receipt. The user selected eight
updates at each of five training lengths and requested GPU jobs without further
separate CPU-only jobs. Continue implementation autonomously once the new GPU
training queue is verified; this document adds no approval step. No runtime code,
test, audit, build, deployment or remote job was run to write this plan.

Preserve installed `evaluation-src-v1` (manifest
`a57245646a271cbf92d15378dba8cd31460e6498e8195afcacaf734fd4fb143b`)
and the abandoned, unlaunched evaluation-v2 drafts byte-for-byte. All subsequent
changes use new source/output names. The CPU-stopped training-v4 attempt and every
older failed attempt remain preserved; neither authorizes a completion claim.

## Training being compared

`run_training_v9.py` retains runtime7, canonical mapper math, native Qwen MLP,
placement, objective, optimizer, selected parent and token-chunk size 1024.
Each arm validates all 64 prepared training bases and takes the first eight in
their existing file order; smoke takes the first one of the two smoke bases.
This is the fixed `first_8_of_64_in_prepared_file_order` policy, not outcome-based
selection or a new dataset. The same eight base identities recur at all five
budgets: 8192, 16384, 32768, 49152 and 65536. All other prepared bases remain unused
for training in this shortened campaign.

Admission must reconstruct and compare `prepared_base_order_sha256`,
`selected_base_order_sha256`, `selected_base_id_sha256`, available/effective/unused
counts and each update's ordered four-context geometry. Preserve the strict
source/target bounds, longest-question-suffix plus eight-token reserve, hashed
identities, finite/frozen-state checks, residual tensor shape/dtype and exact
VJP/attention counters. There are five one-update smoke phases and five eight-update
training phases: **45 residual checkpoints** in their complete update chains.
Each trained arm starts from the same selected parent with fresh AdamW state;
the admitted evaluation checkpoint is update 8. No arm continues from another.

Keep all six evaluation configurations: untouched parent plus five trained arms.
Development and final retain all 64 prepared bases each, all five budgets, three
paired repeats and all controls: **28,800 measured rows per split**. Retain the
existing 900 smoke rows and 18 separately disclosed warmups per execution stage.
Do not select checkpoints, remove configurations, tune on development/final
outcomes or add a quality threshold. Fixed updates do not equalize tokens or
compute across training lengths; eight shared training bases are a small pilot.

## Actual direct-launch contract

The authoritative producers are `build_direct_training_v5.py` and
`deploy_direct_training_v5.py`; do not synthesize a controller receipt. Their
metadata schema is `direct-long-context-training-deployment/v5`. Paths are under
`/home/ubuntu/cross-family-long-context-training-20261009`:

- `training-src-v9/source-manifest.json`: version `training-src-v9-resolved`,
  SHA `a22129acdc5b4a61d81836d20cebccb0c166cb71ba4b3e4dccb0853965ff617c`.
- `mapper-training-deployment-config-v5.json`: SHA
  `ddd042fec07bacae425eeefd09c10b13a6479254f23c42b5adcbe9fa40ce66c2`.
- `mapper-training-source-resolution-v5.json`: SHA
  `59af50c8b956cf0c1755b0a1165d815bb2e50e6474782e6a7f8ab37c47080e38`.
- `mapper-training-phases-v5.json`, `mapper-training-deployment-reserved-v5.json`
  and `mapper-training-launch-v5.json` bind the fixed ten-phase launch.
- `mapper-training-v5/RESERVED.json` precedes the ten child phase directories.
- `mapper-training-supervisor-v5/{RESERVED,ADMITTED,DONE}.json` and each
  `<phase>-started.json` / `<phase>-exit.json` use unchanged
  `gpu_lease_supervisor.py` receipts. Failure remains terminal with no retry.

The source resolution preserves the template8 donor, adds trainer9 and changes
only verifier4's one allowed capacity-DONE literal. It binds template manifest
`2cddcfc43612d9c2c68b69555fa4b49f04a670c11f8b0929dfefa1046bcf5606`,
actual capacity9 DONE
`5d22874980e636fab8c9f78c1bbad218144972f6e7d41af088a0c3ed7108c21b`,
trainer9 `9b4751d18acbbb2e974d39e6efda51827e495d64c42b16293f657d082ba05bde`,
and resolved verifier4
`3509347f40b0491ba14153b0a74dd60ec1a203745d439a50bd1c48ff8ba0babe`.
Verify donor preservation and the normalized-AST single-literal exception;
do not relabel source8 as source9 or discard the older source closure.

The launch's common fields bind source/config/template, user-eight-update
approval, all nine stopped-v4 artifacts, completed capacity/qualification/parent
evidence, builder/deployer hashes, phase counts and retained worker verification.
The actual launch adds phase/source-resolution/deployment-reservation/training-
reservation/supervisor hashes and its PID, command and start time. It truthfully
records `controller_created=false`, `separate_cpu_only_job=false`,
`successor_full_preflight_performed=false` and reuse of the already successful
v4 source/import preflight. `gpu_admission_pending=true` in this launch receipt
is not a completed lease or training proof.

The new checkpoint admitter requires three externally verified actual roots:
`training_launch_receipt`, `supervisor_done`, `source_resolution_receipt`.
Rehash their complete graph, configuration, source files, capacity and parent
bindings; compare supervisor admission, all ten commands and chronological
started/exit records, completed phase DONEs and all 45 checkpoints. Refuse any
conflicting failure or partial phase. Do not require nonexistent controller5,
`CPU-ADMISSION.json` or an invented training DONE. Training terminal hashes must
come from completed bytes; none is asserted by this plan.

## Minimum immutable successor closure

Author these nine successor roles from the preserved v2 drafts:

1. `admit_training_checkpoints_v4.py`: direct receipt graph, eight-update chain,
   first-eight prepared-data join, update-8 overlays and honest public proof.
2. `evaluation_host_admission_v3.py`: source9/trainer9/admitter4 bindings and the
   three actual direct-launch roots; retain model, host and lease admission.
3. `execute_evaluation_stage_v3.py`: import the new checkpoint and gate modules;
   keep numerical execution, row schedule, EOS, controls and timings unchanged.
4. `run_evaluation_campaign_v3.py`: new `evaluation-campaign-v3`, prospective
   verifier source binding, development execution followed by inline verification.
5. `run_final_evaluation_v3.py`: new `evaluation-final-campaign-v3`, actual
   development verification roots and final gate replay before any final access.
6. `audit_evaluation_stage_v3.py`: callable in-process verification, no standalone
   CPU job scheduled; independent expected-data and serialized-output checks.
7. `audit_final_evaluation_stage_v3.py`: measured-final-DONE-bound verification
   called inside the GPU final worker, with no measurement-marker mutation.
8. `build_evaluation_source_v3.py`: explicit new source closure, preserving the
   resolved source9 donor and all byte-identical computational dependencies.
9. `deploy_evaluation_source_v3.py`: exclusive `evaluation-src-v3` source-only
   installation; no separately scheduled CPU-only import/full-audit job.

Three additional successors are necessary for truthful in-process verification:

10. `final_evaluation_gate_v2.py`: retain every scientific/reconstruction predicate
    but replace the old CPU-isolation receipt ABI with a frozen in-process
    verification ABI and actual CUDA/process observations.
11. `admit_evaluation_cases_v3.py`: pin/import gate2 and preserve the final-read
    firewall and one-shot measurement reservation.
12. `materialize_admitted_evaluation_v5.py`: pin/import the new final case admitter;
    preserve case identity, geometry, tokenization and materialization semantics.

The additional three are required because gate1 explicitly demands
`cpu_only=true` and `cuda_initialized=false`, and the old final case admitter
pins that gate. Never forge these fields, mutate old module globals or relax a
source-origin check to reuse the old ABI. Keep the unused canonical
`evaluation-final-attempt-v1` marker as the shared one-shot guard unless a
separately justified correction becomes necessary; merely upgrading software
does not grant another final attempt.

Reuse unchanged `evaluation_rows_v3.py`, `audit_evaluation_v4.py`,
`long_context_evaluation_adapter_v4.py`, `long_context_runtime_v7.py`,
`EVALUATION-CASE-POLICY-v1.json`, development case admission and scientific
generation/packing/alignment helpers. Propagate the new module names through
protocol source maps, executor/verification producer hashes, wrapper imports,
source allowlists and CLI roots. Do not change computational source to repair
receipt wiring. Freeze all predicates and source identities before results.

## Verification inside GPU jobs

The implementation should keep GPU training/evaluation as the only launched
work phases. Hashing, JSON handling, tokenization and host checks still execute
on the CPU within those GPU workers; this is not a claim that every instruction
runs on a GPU. Do not schedule pytest, a CPU controller, a capacity-replay
subprocess, a standalone CPU audit or a separate full CPU preflight under this
instruction. Existing admission's subprocess-based capacity replay must become
an origin-checked, namespace-isolated call within the GPU worker, preserving the
full raw proof replay and restoring imports; do not silently skip its checks.

Before inference, derive expected configuration states and independent case/
geometry/provenance from the admitted immutable preparation. After each measured
stage closes its real DONE, read its serialized rows and artifacts and run the
unchanged full audit4 predicates against that independent expected input. Verify
all 20 provenance fields, complete row product, exact decode and terminal EOS,
geometry, timings, controls, all 18 warmups, all configuration transitions,
runtime/static source bindings and actual model/checkpoint placement. Rehash
inputs after verification. Keep actual runtime counter observations without
applying training-backward thresholds to inference.

Record a new verification RESERVED/report/DONE hash chain outside measured
timing. Its frozen ABI must say, for example,
`execution_mode="gpu_evaluation_process"`, `separate_process=false`,
`cpu_only=false`, and the actual observed CUDA initialization state. The GPU
worker's source, PID, lease binding and measured-stage terminal hash identify
the producer. This is independent reconstruction and source-reviewed validation
within one process, **not process-isolated independent validation**.

Preserve three real final prerequisites: frozen protocol, completed development
stage DONE and completed in-process verification DONE. Final admission must
replay their actual hash graph and full report before deriving, hashing or
reading final inputs. Require an externally verified set of these roots for
the subsequent final phase; generating a receipt is not self-granted authority.
After final measurement, the verification-only reader requires the actual final
stage DONE and the already admitted development roots. It neither remeasures
nor changes selection, outcomes or the original final-read marker.

## Continuation and reporting

Once root confirms the single training-v5 GPU queue, implement this successor
without waiting for another permission round. Keep source review and unavoidable
inline admission bounded. Do not automatically restart CPU-only test/audit/build
jobs. Source hashes and completed-terminal roots must be supplied from actual
reviewed artifacts; pending roots fail closed. No final file is read while
authoring or reviewing this plan or its successor source.

Report all five arms and the untouched parent, all failed quality outcomes,
shared 64-base dependence, synthetic eight-record recall, only eight shared
training bases, fixed updates versus unequal tokens/compute, YaRN2 at longer
contexts, the established GPU placement and timing boundary, and the weaker
process independence of inline verification. User-requested speed changes the
training budget and job organization; it does not justify dropping controls,
claiming unperformed CPU isolation or tuning on final results.
