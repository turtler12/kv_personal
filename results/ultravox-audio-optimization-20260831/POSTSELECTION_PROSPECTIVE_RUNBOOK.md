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
  `a4450f3628b31f47aaf0209717bd14c10a40f3fee5a756293cc53e0a90282cfa`;
- the evaluation plan, amendment, materializer, evaluator, scorer, and latency
  source files exist. The amendment must hash-bind the plan, pin the official
  scorer, and require lengths 16/64/128/256 with 3 warmups and 12 repetitions.

It writes at most one record per profile:

- `promotion-70b-to-8b.json`
- `promotion-8b-to-1b.json`
- `promotion-lock.json`
- `promotion-lock.json.sha256`

Each record binds the summary, gate artifact, mapper, residual checkpoint,
model revisions, and profile-specific quality arms. `promotion-lock.json`
additionally hashes every runner and governance source file. The lock directory
must not already exist. No manifest is created by `freeze`.

If neither profile has a candidate that passes all gates, `freeze` exits without
creating a lock. A profile with no winner is omitted. The other profile can
still be locked.

## One-shot execution behavior

`execute` requires the explicit lock SHA-256 and a new `RUN_ROOT`. Before creating
that directory it rehashes the lock, every promotion record, every source file,
the selection summary, both selected artifacts, and all selected evidence.

It then performs, in order:

1. Run `freeze_voicebench_sample.py` exactly once and validate that the result is
   metadata-only, contains only MMSU/BBH/IFEval, contains exactly 64 rows per
   subset and 192 unique identities total, and reproduces the preregistered
   selection hash for every identity.
2. For each locked profile, run `evaluate_prospective_voicebench.py` once with
   the exact manifest, mapper, residual, and hashes. The quality arms remain
   `native70/native8/transfer70to8` for 70B→8B and
   `native8/native1/transferred8to1` for 8B→1B.
3. Run `score_prospective_voicebench.py` once. That scorer independently verifies
   the official VoiceBench checkout commit and pinned evaluator source hashes.
4. Run `ultravox_multi_length_latency.py` once with the profile, the locked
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

bash "$REPO/results/ultravox-audio-optimization-20260831/run_postselection_prospective.sh" execute
```

`RUN_ROOT`, `LOCK_DIR`, and every per-profile output must be new. Never precreate
or recycle them.

## Current CLI caveats and pre-deployment blocker

1. **8B→1B residual loading is not currently profile-generic.** The inspected
   `evaluate_prospective_voicebench.py` accepts the 8B→1B profile and promotion
   record, but `_load_residual` currently checks the 70B→8B source/target pins
   and 32-layer, 128-head-dimension target geometry unconditionally. A promoted
   8B→1B `best.pt` uses different pins and 1B geometry, so the evaluator will
   fail before the selected-row loop. The control plane detects the non-profile-
   aware loader and refuses **before creating `RUN_ROOT` or materializing the
   manifest**. Do not perform the irreversible execution when the lock contains
   8B→1B until the evaluator receives a separately reviewed profile-aware fix
   and a new lock hashes that fixed source.
2. **The pinned latency CLI has no residual input.** It measures the locked
   profile mapper's `native_small/transfer/native_large` path, not incremental
   residual-checkpoint overhead. The lock records this scope explicitly. Quality
   evaluation and official scoring remain bound to both mapper and residual.
3. The 70B→8B evaluator deliberately forbids a promotion-record argument because
   it retains its direct-candidate contract. The control plane still creates and
   verifies an exact 70B→8B promotion record, but passes only its mapper/residual
   hashes to that evaluator. The 8B→1B record is passed to and checked by both
   evaluator and scorer.
4. This nightly 192-row MMSU/BBH/IFEval sample remains the preregistered nightly
   confirmation, not the full original protocol.
