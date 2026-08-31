# Development-only fallback wave

`run_development_fallback_wave.sh` is a separate, opt-in contingency driver. It
is not sourced or called by either live baseline script. Preparing and testing
this file does not start a remote process or a GPU job.

## Activation boundary

The driver waits indefinitely for the baseline's atomically published
`selection-summary.json` and required mapper/teacher inputs. The CPU-only
`fallback_wave_control.py` then fails closed unless all of the following hold:

- the summary is the selection-only v1 schema and reports no prospective access;
- its run root is the exact baseline run root;
- all four frozen baseline candidates are present and every candidate has its
  registered baseline name, remains below that run root, and matches the exact
  SHA-256 stored in the summary;
- each complete large-pair candidate binds the exact selected NF4 mapper and
  teacher-manifest hashes;
- each complete small-pair candidate binds the exact fixed-split ridge mapper;
- mapper split names and all recorded train/validation intervals remain 0-319
  and 320-383, the teacher manifest ends at row 383, and the exact OpenBookQA
  development Parquet hash is sealed.

The successful validation is atomically snapshotted to `baseline-seal.json` and
repeated after the leased 90-second acquisition, immediately before either model
process starts. Summary generation verifies the same seal again.
The two fallback lanes run only if **both** frozen baseline pair summaries have
no promotable winner. A winner for either pair makes the fallback a no-op. This
joint condition avoids spending a GPU on a pair whose frozen gate already
passed and preserves the requested simultaneous two-lane experiment.

Before activation, copy only `run_development_fallback_wave.sh` and
`fallback_wave_control.py` together into the separate fallback directory. The
lease helper is read-only from the baseline run's deployed, hash-captured
`gpu_dual_lease.py`; it is never taken from a mutable checkout. Then the explicit
operator gate is:

```bash
ENABLE_ULTRAVOX_DEVELOPMENT_FALLBACK=1 \
  setsid bash "$HOME/ultravox_campaign/development-fallback-wave-20260831/run_development_fallback_wave.sh"
```

This is deployment documentation only. No launch was performed while creating
or testing the fallback. The dedicated process-group requirement makes it safe
for the continuous contention guard to terminate only this fallback wave.

## GPU and durability contract

- Acquisition first observes zero compute owners and zero `bash -s` schedulers,
  then uses the campaign's shared, baseline-deployed `gpu_dual_lease.py` to
  atomically hold a
  one-byte CUDA allocation on both GPUs before the full quiet window. This
  closes the check-to-launch gap without materially consuming H100 memory.
- With that lease visible, acquisition requires four consecutive ownership
  checks separated by 30 seconds, giving the same 90-second sustained window
  as the baseline.
- The one-second lease witness and a separate three-second shell guard both
  fail closed on lost ownership, query failure, a foreign compute process, or
  a new `bash -s` scheduler. They terminate only the fallback process group.
- The fallback has its own `.fallback-wave.lock`, `.gpu-lease.ready`, logs,
  lane directories, outcomes, seal, and selection summary under
  `development-fallback-wave-20260831`. It never moves, deletes, quarantines, or
  overwrites baseline artifacts or unrelated jobs.
- Existing lane output without a classified outcome is preserved for inspection
  and blocks relaunch. Existing classified outcomes are revalidated and
  summarized without rerunning a lane.
- No prospective runner or scorer is called. The only dataset path is the pinned
  OpenBookQA Parquet, and the underlying opt-in trainers stop at development row
  383 by construction.

## Exact registered configurations

### GPU 0: 70B to 8B task-aligned fallback

- opt-in phase `train-task-aligned-eval`;
- selected NF4 mapper from the sealed baseline and the baseline's frozen
  four-step teacher trajectories;
- all OpenBookQA training labels 0-319, one deterministic cycle, for 320 effective
  steps;
- validation rows 320-383 at every 80 steps;
- first-token full-vocabulary correct-label CE, teacher KL weight `0.10`, native
  8B anchor weight `0.05`;
- rollout steps `4`, gated K/V residual scale `0.30`;
- AdamW LR `3e-4`, minimum LR `3e-5`, warmup `8`, weight decay `0.01`;
- seed `20260831`.

One full 320-row cycle gives every training label exactly one task-aligned update
while four 80-step gates bound wasted compute and stability risk. The auxiliary
weights retain the previously validated teacher/native constraints without
letting them replace the task-aligned label objective.

At each 80-step gate, the trainer stops if quality is at most 54/64, it adds any
invalid output relative to ridge, values become nonfinite, or it remains below
57/64 without at least 5% teacher-KL improvement. Such a stop intentionally
writes `early-stop.json` and exits nonzero. The control plane records that as a
hashed `bounded_early_stop`, not as successful candidate completion and not as a
corrupt wave.

### GPU 1: 8B to 1B greedy-aligned fallback

- opt-in objective `full_vocab_ce` and rank `8`;
- fixed K=4, ridge-lambda=10 mapper fit on 0-319 and evaluated on 320-383;
- epochs `5`, patience `2`, gradient accumulation `8`;
- AdamW LR `3e-4`, weight decay `1e-4`, max gradient norm `1.0`;
- ridge-cache stability anchor weight `0.01`;
- maximum invalid-output rate `0.0` on the 64 development-selection rows;
- minimum accuracy gain over the initial ridge `1/64 = 0.015625`;
- greedy generation bound `16` tokens and seed `20260831`.

Rank 8 is the lower-capacity registered fallback. Full-vocabulary CE directly
penalizes non-choice greedy winners. A nonzero stability anchor limits drift from
the selected ridge cache, while zero tolerated invalid outputs and a one-example
minimum gain prevent a lower-CE but behaviorally worse checkpoint from becoming
promotion eligible. Five epochs match the baseline compute envelope, and
patience two makes a stalled result bounded.

## Selection output

The original baseline summary is never rewritten. The fallback emits its own
`selection-summary.json`, verifies the baseline seal again, appends any complete
fallback candidate, and recomputes winners under the same frozen 56/64 and 22/64
thresholds. Unlike the original `expected_candidates == 2` completion check, the
fallback schema declares unbounded registered candidate capacity and therefore
supports three or more candidates per transfer pair. Bounded early stops remain
visible in per-lane outcome records but are not inserted as complete candidates.
