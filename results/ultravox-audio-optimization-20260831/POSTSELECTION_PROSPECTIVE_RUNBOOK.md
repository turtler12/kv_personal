# Locked post-selection prospective campaign

`run_postselection_prospective.sh` is a separate, opt-in entry point used **only
after** the baseline `selection-summary.json`, or the optional fallback
`selection-summary.json`, has completed. Neither this wrapper nor
`postselection_prospective_control.py` is sourced or called by the live baseline
or fallback drivers.

No prospective data was materialized or opened while implementing or testing
this control plane. Tests use synthetic JSON and replace every external runner.
No GPU or remote process was launched.

## What is frozen

The `freeze` action reads development-only evidence. It fails closed unless:

- a baseline summary reports both frozen two-candidate waves complete, or a
  fallback summary reports bounded completion and hash-verifies its seal and
  original completed baseline summary;
- a fallback summary exactly matches the persisted `run-config.json` for both
  registered lanes, uses the two canonical output directories, and its embedded
  outcome records hash every file currently present in those directories;
- every fallback candidate reproduces the actual producer metadata: the large
  lane's `config.json`, validation configuration, model pins, mapper identity,
  and `checkpoint.pt` metadata, or the small lane's `run_manifest.json`, copied
  summary fields, model pins, mapper identity, geometry, and `best.pt` metadata.
  Checkpoints are read with PyTorch `weights_only=True` on CPU during `freeze`;
- every summarized candidate path exists and matches its lowercase SHA-256;
- every summary promotion flag reproduces the frozen gate: 70B→8B must beat
  56/64, or tie at 56/64 with lower teacher KL and stability; 8B→1B must beat
  22/64 with stability;
- the published winner is the unique best `(correct, tie-breaker)` candidate.
  Equal top ranks are rejected rather than resolved by list order;
- the selected 70B→8B validation is a complete 64-row result and binds the
  supplied mapper through `sample_manifest.json`;
- the selected 8B→1B summary and selected-epoch validation are complete, bind
  `best.pt`, and bind the campaign's fixed mapper SHA-256
  `a4450f3628b31f47aaf0209717bd14c10a40f3fee5a756293cc53e0a90282cfa`.
  A fallback 8B→1B candidate must additionally reproduce a zero aggregate
  invalid-output rate and an explicit `invalid_output: false` on every row;
- the evaluation plan, amendment, materializer, evaluator, scorer, and latency
  source files exist. The amendment must hash-bind the plan, pin the official
  scorer, and require lengths 16/64/128/256 with 3 warmups and 12 repetitions.

It writes at most one record per profile:

- `promotion-70b-to-8b.json`
- `promotion-8b-to-1b.json`
- `promotion-lock.json`
- `promotion-lock.json.sha256`

It also atomically creates `prospective-promotion-freeze.json` beside the sealed
baseline summary. That marker prevents either the baseline summary or a later
fallback summary over the same baseline from minting a second promotion lock.

Each record binds the summary, gate artifact, mapper, residual checkpoint,
model revisions, and profile-specific quality arms. `promotion-lock.json`
additionally hashes every runner and governance source file, including the
control plane, shell entry point, and reused dual-GPU lease helper. For fallback
selection it also binds the registered configuration, baseline seal, bounded
outcomes, every lane artifact, and sealed development data. The lock directory
must not already exist. No manifest is created by `freeze`.

If neither profile has a candidate that passes all gates, `freeze` exits without
creating a lock. A profile with no winner is omitted. The other profile can
still be locked.

## One-shot execution behavior

`execute` requires the explicit lock SHA-256 and a new `RUN_ROOT`. Before creating
that directory it rehashes the lock, every promotion record, every source file,
the selection summary, both selected artifacts, and all selected evidence. The
shell acquires the campaign's temporary 16 GiB-per-H100 anti-starvation
reservation, proves four exclusive checks over 90 seconds, and runs a continuous
same-process-group ownership
witness. Query failure, lease loss, or a foreign CUDA compute PID terminates only
the dedicated prospective process group. Parked `bash -s` schedulers are recorded
as non-owning intent; any CUDA process they later launch is rejected by the
compute-owner guard. Immediately before
lock consumption, the control plane verifies that the live lease and witness
PIDs both have the dedicated shell as their actual parent and share its PGID.
When the first same-PGID CUDA worker appears, the lease helper atomically replaces
each reservation with a one-byte witness before model placement continues.
The shell relays TERM, INT, and HUP to the complete PGID, including an active
evaluator child, before releasing the guard and lease.

After all non-prospective preflights pass, `execute` atomically creates
`promotion-lock.consumed.json` beside the lock before `RUN_ROOT` or the manifest.
That non-overwritable record makes the lock one-shot globally, not merely once
per output directory. A second execution with any other `RUN_ROOT` is rejected.

It then performs, in order:

1. Before creating `RUN_ROOT`, verify the official VoiceBench checkout commit and
   every pinned evaluator source hash. The official scorer repeats this check.
2. Run `freeze_voicebench_sample.py` exactly once and validate that the result is
   metadata-only, contains only MMSU/BBH/IFEval, contains exactly 64 rows per
   subset and 192 unique identities total, and reproduces the preregistered
   selection hash for every identity.
3. For each locked profile, run `evaluate_prospective_voicebench.py` once with
   the exact manifest, mapper, residual, and hashes. The quality arms remain
   `native70/native8/transfer70to8` for 70B→8B and
   `native8/native1/transferred8to1` for 8B→1B.
4. Run `score_prospective_voicebench.py` once. That scorer independently verifies
   the official VoiceBench checkout commit and pinned evaluator source hashes.
5. Run `ultravox_multi_length_latency.py` once with the profile, the locked
   mapper, `--lengths 16 64 128 256 --warmups 3 --repetitions 12`. Its arms remain
   `native_small/transfer/native_large`.

The latency audio must be a separately approved, non-prospective audio file
outside `VOICEBENCH_DATA_ROOT`. Prospective rows are never repurposed for
latency.

Before every subprocess, `execution-state.json` durably records the phase as
started. A failure is persisted as `failed_closed_non_resumable`. A completed,
failed, or interrupted run directory cannot be reused. Do not delete it and
retry. Preserve it for audit and obtain explicit study-owner approval for a new
lock/run policy if recovery is scientifically justified.

## Deployment

These commands are documentation only. Do not run step 2 until the caveat below
has been resolved and the final lock has been independently reviewed.

### 1. Freeze after development summaries complete

Use the fallback summary only if that optional wave actually completed.
Otherwise use the completed baseline summary.

```bash
export REPO=/path/to/kv_cache
export PYTHON_BIN=/path/to/campaign-venv/bin/python
export SELECTION_SUMMARY="$HOME/ultravox_campaign/overnight-audio-20260831/selection-summary.json"
# If fallback ran to bounded completion, instead use:
# export SELECTION_SUMMARY="$HOME/ultravox_campaign/development-fallback-wave-20260831/selection-summary.json"
export MAPPER_70B_TO_8B="$HOME/ultravox_campaign/overnight-audio-20260831/selected-nf4-mapper.safetensors"
export MAPPER_8B_TO_1B="$HOME/ultravox_campaign/8b-to-1b-ridge-arms/normalized-k4-ridge-10-train0-319-eval320-383.safetensors"
export LOCK_DIR="$HOME/ultravox_campaign/prospective-lock-20260831"

bash "$REPO/results/ultravox-audio-optimization-20260831/run_postselection_prospective.sh" freeze
cat "$LOCK_DIR/promotion-lock.json.sha256"
```

Copy the printed 64-hex lock digest into the deployment environment through an
independent channel. Review the candidate names, paths, hashes, arms, and model
revisions in the lock without accessing prospective data.

### 2. Irreversible execution on the two-H100 host

The evaluator requires two visible CUDA GPUs. The latency runner additionally
enforces exclusive physical H100 GPUs 0 and 1. The official checkout must be at commit
`3c3b0d3a7a956f745305eb348f5e03ce7ec73dad`; the scorer verifies its commit and
all preregistered source hashes.

```bash
export REPO=/path/to/kv_cache
export PYTHON_BIN=/path/to/campaign-venv/bin/python
export LOCK="$HOME/ultravox_campaign/prospective-lock-20260831/promotion-lock.json"
export LOCK_SHA256=<64-hex-digest-reviewed-in-step-1>
export VOICEBENCH_DATA_ROOT=/path/to/hlt-lab-voicebench-b02edcef
export VOICEBENCH_CHECKOUT=/path/to/VoiceBench-3c3b0d3
export LATENCY_AUDIO_FILE=/path/to/approved-non-prospective-latency.wav
export RUN_ROOT="$HOME/ultravox_campaign/prospective-one-shot-20260831"
export LOCAL_FILES_ONLY=1
export ENABLE_PROSPECTIVE_OPEN_ONCE=1

setsid bash "$REPO/results/ultravox-audio-optimization-20260831/run_postselection_prospective.sh" execute
```

`RUN_ROOT`, `LOCK_DIR`, and every per-profile output must be new. Never precreate
or recycle them.

## Current CLI caveats and pre-deployment blocker

1. **8B→1B residual loading is now profile-generic, but requires a new lock.**
   The reviewed evaluator capability
   `ultravox-prospective-residual-profiles/v1` dispatches `_load_residual` with
   the selected campaign before the selected-row loop. It preserves the exact
   mapper digest, source/target pins, checkpoint metadata, and 32-layer × 8-head
   × 128-head-dimension checks for 70B→8B, while enforcing the official v0.5
   8B→1B pins and 16-layer × 8-head × 64-head-dimension target geometry. The
   control plane still verifies the explicit marker, loader argument, and
   profile-aware call before materializing the manifest. Any lock created before
   this fix pins the old evaluator hash and must not be used. Freeze, separately
   review, and explicitly approve a new lock before irreversible execution.
2. **Residual-aware latency still requires H100 validation.** The pinned latency
   CLI now receives the exact locked mapper and residual paths and hashes, rejects
   profile, mapper-digest, model-pin, architecture, and geometry mismatches before
   model or data execution, and includes residual compute in the `transfer` arm.
   Its arm names remain `native_small/transfer/native_large`, and standalone use
   remains mapper-only unless both residual path and hash are supplied. The code
   and non-GPU integration tests are reviewed, but the complete path has not yet
   run on the required exclusive physical H100 GPUs 0 and 1.
3. The 70B→8B evaluator deliberately forbids a promotion-record argument because
   it retains its direct-candidate contract. The control plane still creates and
   verifies an exact 70B→8B promotion record, but passes only its mapper/residual
   hashes to that evaluator. The 8B→1B record is passed to and checked by both
   evaluator and scorer.
4. This nightly 192-row MMSU/BBH/IFEval sample remains the preregistered nightly
   confirmation, not the full original protocol.
