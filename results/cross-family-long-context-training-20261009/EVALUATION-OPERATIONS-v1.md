# Long-context comparison: remaining execution order

This is an operational handoff for the admitted evaluator. It does not assert
that training, development or final measurement has completed. Read the latest
CONTINUATION.md first. The only executing host is ubuntu@82.70.210.241 and the
remote campaign root is `/home/ubuntu/cross-family-long-context-training-20261009`.
Never rerun an existing source, supervisor, materialization or output namespace.

## Source installation

Installation is complete as of 2026-10-10 09:03:14 UTC. Do not rerun the builder
or deployer against an existing namespace. The frozen source manifest is
`a57245646a271cbf92d15378dba8cd31460e6498e8195afcacaf734fd4fb143b`;
deployment receipt SHA is
`43ad43f6cb8f694394528d69c1b085b32e63b1e9ccb055d771c6be77d898b4db`.
The following paragraphs explain its provenance, not pending deployment work.

`build_evaluation_source_v1.py` preserves the exact reviewed training-template-v7
files and adds an explicit public-text evaluator allowlist. Its output includes
an immutable source manifest. Before freezing it, finish the checkpoint-admitter
review and update `evaluation_host_admission_v1.CHECKPOINT_ADMITTER_SHA256`.
Run the integration tests and extracted import/source preflight on those exact
bytes. Do not publish a payload while its source files are still changing.

`deploy_evaluation_source_v1.py` takes the completed payload and its externally
reviewed SHA256. It installs `evaluation-src-v1` exclusively and performs a
CUDA-hidden import/source/runtime-version preflight on the actual A100 host.
It launches no GPU work, reads no scientific cases/checkpoints and writes no
future success hashes. Preserve any failed namespace and its failure receipt;
a repair must use a new source/deployment version. Retrieve only its completed
metadata receipts and compare the returned source/receipt hashes.

## Environment for every remaining launch

Use the isolated `runtime-v3/bin/python`. Set `PYTHONDONTWRITEBYTECODE=1`
before starting the supervisor or any standalone CPU process: imports happen
before source admission, and a new `__pycache__` violates the exact source
inventory. Set `PYTHONUNBUFFERED=1` for logs; do not insert Python `-B` or `-u`
into a phase command, because the supervisor requires its second element to be
the script path. Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on CPU
audit processes too; their isolated capacity proof replay checks this policy.

Common environment (these names are task-specific):

```sh
CAP_CAMPAIGN_ROOT=/home/ubuntu/cross-family-long-context-training-20261009
CAP_EVAL_SOURCE="$CAP_CAMPAIGN_ROOT/evaluation-src-v1"
CAP_PYTHON="$CAP_CAMPAIGN_ROOT/runtime-v3/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$CAP_EVAL_SOURCE:$CAP_EVAL_SOURCE/research"
export USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

Hide CUDA for standalone audits with `CUDA_VISIBLE_DEVICES=`, not for GPU
supervisors. The GPU supervisor sets visibility to devices 0–7 for its worker.
Do not independently pre-hold campaign/GPU locks before invoking the supervisor:
it acquires all nine nonblocking leases itself and passes their descriptors to
its child. A conflicting existing lease is a failed admission, never permission
to terminate its holder. The source and output namespaces remain exclusive.

## Complete training admission

Inspect the actual training-v3 launch and all documented successors first.
Controller DONE means `training_supervisor_admitted`, not finished training.
Evaluation requires the actual `mapper-training-supervisor-v3/DONE.json`, all
five smoke and all five 64-update training phases, no conflicting failures and
actual supervisor/worker exit. The current checkpoint admitter independently
checks all 325 phase checkpoints and the fixed parent/reset/optimizer lineage.

The three externally verified terminal pins are named exactly:

- `controller_done`: `pending-training-controller-v3/DONE.json`.
- `supervisor_done`: `mapper-training-supervisor-v3/DONE.json`.
- `training_launch_receipt`: `mapper-training-launch-v3.json`.

Save their actual SHA256 values in a new immutable metadata-only JSON map with
exactly these three keys. Record its own SHA256. Do not infer the pins from
prospective filenames, invented DONE receipts or a controller success alone.
Full admission also verifies the actual resolved `training-src-v7`, real
capacity proof, parent transfer, freshness attestation and prepared train/smoke
geometry. No old H100 artifacts or private payloads need copying.

## GPU smoke and development

Use the existing reviewed `gpu_lease_supervisor.py` with a new exclusive phase
manifest and supervisor output, the frozen evaluator source manifest, inherited
campaign plus eight GPU leases, and fresh host/occupancy checks. Set the required
expandable allocator before Python/CUDA. Preserve native placement and all other
jobs. One phase calls `run_evaluation_campaign_v1.py` with:

- `--root`: the fixed remote campaign root.
- `--source-manifest` and `--expected-source-manifest-sha256`: the admitted evaluator bundle.
- `--training-terminal-pins` and `--expected-training-terminal-pins-sha256`: the actual immutable map above.

The phase-manifest JSON has this operational shape (replace descriptive
placeholders with verified absolute paths and actual hashes):

```json
{
  "source": "<absolute evaluation-src-v1 path>",
  "source_manifest_sha256": "<actual frozen source manifest SHA256>",
  "phases": [{"name": "smoke-development", "command": [
    "<absolute runtime-v3/bin/python path>",
    "<absolute evaluation-src-v1/run_evaluation_campaign_v1.py path>",
    "--root", "<absolute campaign root>",
    "--source-manifest", "<absolute evaluation source-manifest.json>",
    "--expected-source-manifest-sha256", "<actual source manifest SHA256>",
    "--training-terminal-pins", "<absolute immutable terminal map path>",
    "--expected-training-terminal-pins-sha256", "<actual terminal map SHA256>"
  ]}]
}
```

After verifying no launch/successor already exists, freeze this phase manifest
in a new namespace. Launch the reviewed supervisor with `--root`, `--manifest`
and `--output`, for example output `evaluation-development-supervisor-v1`.
Record its actual PID, launch time, command, source manifest and phase-manifest
hashes in an exclusive launch receipt. This document itself launches nothing.
Use a detached process with file-backed logs so the worker survives a closed SSH
session. Each command's first two elements must be the isolated Python and the
verified source script; executable flags cannot precede the script.

```sh
"$CAP_PYTHON" "$CAP_EVAL_SOURCE/gpu_lease_supervisor.py" \
  --root "$CAP_CAMPAIGN_ROOT" \
  --manifest "$CAP_CAMPAIGN_ROOT/evaluation-development-phases-v1.json" \
  --output "$CAP_CAMPAIGN_ROOT/evaluation-development-supervisor-v1"
```

This runner exclusively creates `evaluation-campaign-v1`, verifies the complete
host/model/checkpoint/preparation chain, freezes `frozen-protocol.json` before
CUDA construction, then runs 900 smoke rows and all 28,800 development rows.
Each stage includes 18 separately disclosed warmups. It performs no checkpoint
selection and applies no quality threshold. A scientific negative result must
remain in the report, not become a reason to retry or remove an arm.

## Separate development CPU audit

After the GPU runner and supervisor finish successfully, record the actual
protocol SHA and `evaluation-campaign-v1/development/DONE.json` SHA. Run
`audit_evaluation_stage_v1.py` in a separate process with CUDA hidden and the
same immutable evaluator source. Supply the three actual training terminal
pins individually and the source/protocol/development terminal pins. Paths are:

- Output: `evaluation-development-cpu-audit-v1`.
- Protocol: `evaluation-campaign-v1/frozen-protocol.json`.
- Development: `evaluation-campaign-v1/development`.
- Materialization: `evaluation-campaign-v1/materialized-development`.
- Smoke materialization: `evaluation-campaign-v1/materialized-smoke`.

The audit reconstructs development from the independently admitted preparation,
rehashes public tokenizer/model sources and verifies complete raw rows, exact
outputs/EOS, controls, timings, all configurations, warmups and state/placement
transitions. It reads no final cases. Require its real successful DONE and report
before any final measurement admission.

The development CPU CLI requires individual training pins rather than the JSON
map used by the development GPU runner. Required path flags are `--root`,
`--output`, `--source-manifest`, `--protocol`, `--development`,
`--materialization` and `--smoke-materialization`, using the paths above. Its
required SHA256 flags are:

```text
--expected-source-manifest-sha256
--expected-protocol-sha256
--expected-development-done-sha256
--expected-training-controller-done-sha256
--expected-training-supervisor-done-sha256
--expected-training-launch-receipt-sha256
```


## Fresh final measurement and independent audit

Record all three actual final gate pins: frozen protocol, development stage DONE
and development CPU audit DONE. Run `run_final_evaluation_v1.py` once under a
new reviewed eight-GPU lease supervisor, supplying these pins and the same
source/training terminal pins. Its fixed output is `evaluation-final-campaign-v1`.
It independently replays the development gate before final private-path
derivation, hashing or loading. Every configuration and length is mandatory.
The selected configuration set, dataset, recipe and final measurement do not
change in response to development quality.

The final GPU runner also requires the three individual training SHA256 flags
listed above, not `--training-terminal-pins`. Required path flags are `--root`,
`--source-manifest`, `--protocol`, `--development` and `--cpu-audit`; the last is
`evaluation-development-cpu-audit-v1`. Its remaining SHA256 flags are
`--expected-source-manifest-sha256`, `--expected-protocol-sha256`,
`--expected-development-done-sha256` and `--expected-cpu-audit-done-sha256`.
Use a new exclusive phase manifest/supervisor, for example
`evaluation-final-phases-v1.json` / `evaluation-final-supervisor-v1`, with the
same JSON structure and environment as development. There is no `--output`
flag on the final GPU runner; its campaign output is fixed internally.

After the final campaign and supervisor complete without conflicting failure,
run `audit_final_evaluation_stage_v1.py` in a separate CUDA-hidden process.
Use an exclusive output `evaluation-final-cpu-audit-v1` and the actual final stage
DONE SHA, in addition to every previous external source/training/development pin.
Its final paths are `evaluation-final-campaign-v1/final`,
`evaluation-final-campaign-v1/materialized-final` and
`evaluation-final-campaign-v1/materialized-smoke`. This is verification-only;
it never repeats measurement or writes a fresh measurement permission marker.

The final CPU CLI uses `--development-cpu` (the development CPU audit directory)
and `--expected-development-cpu-done-sha256`, unlike the final GPU spelling.
Its path flags also include `--root`, `--output`, `--source-manifest`,
`--protocol`, `--development`, `--final-stage`, `--final-materialization` and
`--smoke-materialization`. Supply `--expected-final-done-sha256` for the actual
measured final stage, plus the source/protocol/development SHA256 flags and all
three individual training SHA256 flags. Use the exact paths above and the
same common environment with CUDA hidden. Reinspect actual entrypoint CLI and
current receipts before execution; every future pin must come from real bytes.

## Retrieval and reporting

Review a completed metadata/output allowlist before retrieving anything. Include
all raw generated-output/timing rows, final/development audit reports, terminal
and source provenance, control rows, warmups and configuration transitions.
Exclude every private input JSONL, selected-case payload, tensor and checkpoint.
Compare original-host and local hashes for every retrieved file. Keep failed
attempts and their immutable evidence alongside the successful lineage.

Produce real PNG/PDF quality/time figures from independently audited final rows,
complete raw JSON and a separate results report. Report all six configurations
across all five lengths, uncertainty clustered by shared base rather than timing
repeats, exact accuracy and paired first-logit latency including fresh source
prefill and cold metadata. Explain synthetic recall, shared held-out bases,
larger-context training versus extrapolation, fixed updates rather than equal
tokens/compute, YaRN2 and transfer eight A100s versus native seven A100s. Preserve
the completed H100 studies as historical results. Pause the follow-up only after
the new comparison's validated report and artifacts are delivered.
