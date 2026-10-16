# 1015 why-long-output — resume state (pod 213.181.111.137:12261 stopped 2026-10-16 ~05:00 UTC, GPUs throttled)

Report: `reports/1015_why_long_output.md` (§7 = round 2). Code is all on `lily`:
- tools: `why_long_output.py`, `why_long_summary.py`, `why_long_p0.py`, `why_long_p1.py`, `why_long_tier0.py`,
  `why_long_round2.py`, `onpolicy_distill.py`;
- kvt changes:
  - `kvt/distill.py`: `pair_shuffle`; `continuation_source="student"`, `heldout_source`, `divergence`; `KVT_POLICY_COMPILE`;
  - `kvt/learn.py`, `kvt/runconfig.py`: `pair_shuffle`;
  - `kvt/taskdata.py`: `<eval>_evalctx` oracle data;
  - `kvt/reason.py`: `KVT_SAMPLING_TEMPERATURE`.

All throttled runs (04:00–05:00: temperature 0.3, the M1 rollouts) were affected in timing only, not in results.

## Where everything is (network volume, ONE copy, verified file counts / bytes)

`/workspace/lambda_OT/kvt/analysis/why_long_state/` holds:

| path | restore to | what |
|---|---|---|
| `why_long/` (7,016 files, 774 MB) | `/root/why_long/` | the working dir |
| `why_long_store/` | `/dev/shm/why_long_store/` | local diagnostic store, see below |
| `why_long_maps/` (18 files, 9.7 GB) | `/dev/shm/why_long_maps/` | staged maps, see below |

`why_long/` contents:
- `results/`: staged eval rows of every arm and native;
- `tf/`, `tf2/`, `tf_base/`, `onpolicy/`, `reanchor/`, `kvrecon/`, `readout/`: per-item npz;
- `maps.json`, `oracle/*.json`: run configs of the oracle / null control;
- `queue2.txt`: remaining jobs; `worker2.sh`, `run.sh`, `state.py`;
- `logs/`;
- summaries: `tables.md`, `p0.md`, `p1.md`, `tier0.md`, `round2_zebralogic.md`.

`why_long_store/` contents:
- `mappers/1.7B-to-8B`: the oracle map `rc-363f884710b4` with its base cache;
- `runconfigs/`: rc-363f884710b4, rc-a196c7ba002c, rc-a0df95f05330;
- `reason/`: round-2 eval rows — oracle ZebraLogic, M3(a) ZebraLogic, temperature-0.3 first pass.

`why_long_maps/`: staged copies of the 7 maps and their stage-1 bases (re-creatable with `stage`) + smoke maps.

Oracle task files are already on the volume: `$HF_HOME/kvt-raw/taskdata/{zebralogic,deveval}_evalctx-v1.json`.

## State of each round-2 job

| job | state | note |
|---|---|---|
| stage-1 decomposition (`tf --bases`) | **done** | ZebraLogic 50; DevEval 32 of 50 items. QMSum / QuALITY not run (dropped). |
| M3 (a) ZebraLogic (task base alone) | **done** | .605 (report §7.3) |
| temperature 0.3, ZebraLogic | **partial** | first pass (4096) done for 200 items: .13 vs .145 at t .6 (tie); the out-of-budget retry (166 items at 8192) has 1 row. Re-run the same command: it only adds the missing retry rows. |
| key_renorm, ZebraLogic | not started | (an earlier attempt ran a broken arm; its rows are archived in `why_long/broken/`, not used) |
| M3 (a) DevEval, QMSum | not started | DevEval needs scoring afterwards, QMSum the judge |
| M1 r1 (student rollouts) | not started | the first attempt was killed during rollouts; nothing was cached |
| C r1 (8B rollouts) | not started | |
| ZebraLogic 200 evals of M1 / C + `readout` | not started | |
| null-map fit, DevEval oracle, generation K/V swap, 1.7B on-policy scoring, P1 on DevEval/QMSum/QuALITY | dropped earlier | commands in `why_long/queue2.dropped.txt` / `queue2.other_session.txt` |

## Relaunch on a fresh pod

1. Set up the pod (CLAUDE.md §2):
   ```
   ssh-add ~/.ssh/id_ed25519_github; ssh -A -p <PORT> -i ~/.ssh/id_ed25519 root@<IP>
   bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B
   ```
   (or the script from `tools/setup_pod.sh`; it writes the env file and downloads the pinned weights to `/dev/shm`).
   Then `cd /opt/kv_cache && git pull ... lily`. The env file must export `HF_DATASETS_OFFLINE=1`.
2. Restore the state to local disk, ONE serial copy:
   ```
   D=/workspace/lambda_OT/kvt/analysis/why_long_state
   R="rsync -rl --no-perms --no-owner --no-group --omit-dir-times"
   $R $D/why_long/ /root/why_long/
   $R $D/why_long_store/ /dev/shm/why_long_store/
   $R $D/why_long_maps/ /dev/shm/why_long_maps/
   ```
3. If `/root/kvenv-gpu.sh` does not exist on the new pod, edit `worker2.sh` and `run.sh` to source the env file setup
   wrote (e.g. `/workspace/kvenv-gpu.sh`). Then put the remaining jobs in order in `/root/why_long/queue2.txt`:
   key_renorm → temperature 0.3 (retry completes) → m3a_deveval → m3a_qmsum → od_M1_r1 → od_C_r1 → eval_M1_zebra →
   eval_C_zebra → readout_zebra. The current file has all except temp03; append:
   ```
   temp03_zebra<TAB>KVT_REASON_MAPPER_ROOT=/dev/shm/why_long_maps KVT_SAMPLING_TEMPERATURE=0.3 /opt/kv-venv/bin/python -m kvt.reason --bench zebralogic --prefill 1.7B --decode 8B --examples 200 --batch auto --seed 0 --retry-oob-from 4096 --max-new 8192 --arms A-\>B@file:rc-3ba4e6d11ff0
   ```
   Note `A-\>B` with ONE backslash: two backslashes break the arm.
4. Start one worker per GPU you own. Remove any `STOP2` first:
   ```
   cd /root/why_long && rm -f STOP2 && setsid nohup ./worker2.sh <gpu> >/dev/null 2>&1 </dev/null &
   ```
   Several GPUs can drain the same queue (flock). M1 and C are independent and can run in parallel on two GPUs.
5. Scoring (CPU, after the evals):
   - DevEval:
     ```
     KVT_DEVEVAL_ROOT=/root/deveval_work/logs_local python -m kvt.gen_deveval score <result files>
     ```
     The harness must be installed on the new pod; see `tools/deveval_harness.sh`.
   - QMSum:
     ```
     python tools/qmsum_score.py judge --file <result>
     ```
     The key is `/root/.openrouter_key`; it must be copied to the new pod, and never printed.
6. Analyses:
   ```
   python tools/why_long_round2.py --bench zebralogic   # accuracy table, paired CIs
   python tools/why_long_output.py summarize --plots /root/why_long/plots
   python tools/why_long_p0.py
   python tools/why_long_p1.py
   python tools/why_long_tier0.py
   ```
   Then copy the summaries once to `/workspace/lambda_OT/kvt/analysis/why_long/`.

## Pre-registered decision rules (report §7.1)

- **M1 − C on ZebraLogic:** success = ≥ +.10 with the CI excluding 0, plus the late own/teacher-forced KL ratio → ~1.
- **Round 2 of M1:** only if M1 − C ≥ +.05.
- **M2 (reverse KL):** must beat the temperature check.
