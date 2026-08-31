# Resumable NF4 ridge sweep integration

`run_ultravox_ridge_multiarm.py` replaces only the eight-arm loop. It does not
replace or relax the existing 90-second acquisition, process-group guard, driver
lock, supervisor lock, contention marker, or quarantine behavior.

## Safety and resume contract

- The candidate set is fixed to the eight registered `(K, lambda)` arms and the
  only readable cache rows are OpenBookQA train `0-319` and selection `320-383`.
  There is no CLI that can open burned row 384 or any prospective VoiceBench row.
- The runner requires the live `GUARD_PID` from `guard_exclusive_window`, checks
  that it remains in the runner's process group, and performs its own fail-closed
  `nvidia-smi` and `bash -s` ownership checks every second. The existing
  three-second outer guard remains authoritative and active.
- Any foreign compute PID, scheduler PID, dead parent guard, failed ownership
  query, pre-existing contention marker, or observation gap over three seconds
  latches a violation. The witness creates `.contention-abort` and terminates only
  its own runner, causing the existing driver and supervisor to quarantine and
  retry normally.
- Fit and evaluation are separate atomic stages. Each seal records every clean
  ownership observation for that stage, exact configuration and input-manifest
  identity, artifact sizes and SHA-256 hashes. An evaluation seal binds the exact
  fit seal. The output JSON is copied last, so the existing selector cannot see a
  partially materialized arm.
- Checkpoints live outside `$RUN`, while materialized outputs remain under the
  existing quarantined `nf4-ridge-sweep`. On contention, completed sealed stages
  survive, partial hidden attempt directories are never resumable, and the next
  clean attempt verifies and rematerializes completed arms before doing GPU work.
- The fixed input manifest hashes all 768 development cache files on first use.
  Later attempts verify the frozen file metadata and baseline digest. A code,
  model inventory, path, input, candidate, or protocol change fails closed rather
  than mixing stages.

## Exact integration

Do not edit a currently owned remote script in place. First wait for or stop only
the audio driver through its normal supervisor lifecycle. Re-read the deployed
`run_remote_campaign.sh`, merge the small replacement below against that current
copy, and retain every unrelated owner change. `supervise_remote_campaign.sh`
needs no edit because its current quarantine list already moves
`nf4-ridge-sweep` but not the new checkpoint root.

Deploy the runner to the same repository revision used by the campaign, then run
the one-time CPU-only preflight before reacquiring GPUs:

```bash
ROOT="$HOME/ultravox_campaign"
RUN="$ROOT/overnight-audio-20260831"
REPO="$HOME/kv_cache"
PY="$REPO/research/kv-transfer/.venv/bin/python"
CHECKPOINT="$ROOT/resumable-checkpoints/overnight-audio-20260831/nf4-ridge-sweep"

CUDA_VISIBLE_DEVICES="" PYTHONPATH="$REPO/research" \
  "$PY" "$REPO/research/kv-transfer/ultravox_audio/run_ultravox_ridge_multiarm.py" \
  --output-root "$RUN/nf4-ridge-sweep" \
  --checkpoint-root "$CHECKPOINT" \
  --contention-marker "$RUN/.contention-abort" \
  --parent-guard-pid "$$" \
  --preflight-only
```

The `--preflight-only` branch returns before checking the placeholder PID and
before importing Torch, Transformers, safetensors, or any router runtime module.
It does not initialize CUDA.

In the latest `run_remote_campaign.sh`, replace exactly the block beginning with
`progress "screening eight additional` and ending with
`echo "NF4 ridge sweep aggregate exit code: $SWEEP_RC"` (currently lines
107-135) with:

```bash
progress "running the sealed resumable eight-arm NF4 ridge sweep on rows 0-383"
SWEEP="$RUN/nf4-ridge-sweep"
CHECKPOINT="$ROOT/resumable-checkpoints/overnight-audio-20260831/nf4-ridge-sweep"
mkdir -p "$SWEEP" "$CHECKPOINT"
CUDA_VISIBLE_DEVICES=0 \
  "$PY" "$REPO/research/kv-transfer/ultravox_audio/run_ultravox_ridge_multiarm.py" \
  --source-root "$ROOT/source-70b-nf4-openbookqa-dev" \
  --target-root "$ROOT/target-8b-openbookqa-dev" \
  --baseline-path "$ROOT/native-8b-openbookqa-dev.json" \
  --model-path "$ROOT/patched-8b" \
  --output-root "$SWEEP" \
  --checkpoint-root "$CHECKPOINT" \
  --contention-marker "$RUN/.contention-abort" \
  --parent-guard-pid "$GUARD_PID" \
  --guard-poll-seconds 1 \
  --device cuda:0 \
  > "$SWEEP/multiarm.log" 2>&1
```

Also add the new runner path to the existing `sha256sum` environment capture.
Do not add `|| true`, background the runner, lower the sustained acquisition
count, remove the outer guard, move `CHECKPOINT` under `SWEEP`, or add the
checkpoint root to `quarantine_attempt`. Before relaunching, run `bash -n` on the
merged driver and compare its diff against the just-read remote owner copy.
Existing selection code remains compatible because the runner materializes the
same `normalized-k*-ridge-*-train0-319-eval320-383.{json,safetensors}` names and
exits successfully only after all eight outputs verify.

After final campaign completion, archive the external checkpoint tree and its
seals with the run artifacts. Do not delete it until the campaign manifest and
selection have been independently verified.

## Expected restart savings

The old loop loads rows `0-319` eight times and loads the 8B evaluator eight
times, in four parallel waves. The new process performs each load once, removing
`7/8 = 87.5%` of repeated cache-load and evaluator-load process work. Its clean
wall-time change is:

```text
old approximately 4 * (cache_load + model_load) + 1/2 * arm_compute
new approximately 1 * (cache_load + model_load) + arm_compute
```

The one-GPU implementation intentionally favors interruption resilience over
unsealed two-lane throughput. It is faster on a clean pass when three eliminated
wave-load overheads exceed half of total arm compute. Regardless of clean-pass
speed, interruption loss is bounded to the currently unsealed fit or evaluation:
if `n` arms are sealed, all `n` survive every later contention. A late
interruption therefore preserves up to `7/8 = 87.5%` of candidate evaluations,
and an interruption after all fit seals avoids all refitting. A retry still pays
one evaluator load when evaluations remain, but never reloads training caches
once all fit stages are sealed.
