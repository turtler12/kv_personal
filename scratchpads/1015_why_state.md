# 1015 why — live state (round 3 why + round 4 generic training)

Pod: `ssh -o ConnectTimeout=15 root@103.196.86.29 -p 10763 -i ~/.ssh/id_ed25519` (2×H200, both GPUs ours; never touch
`/root/ft1015`). Code `/opt/kv_cache` (lily), env `/root/kvenv-gpu.sh` + `/root/r3/env3.sh` (local-store roots).
Plan: `scratchpads/1015_why_refocus.md`; goal update (user, 10-16): ONE GENERIC map that beats 1.7B on long outputs
(ZebraLogic 200, DevEval ≥200, QMSum 274). Report: `reports/1015_why_long_output.md` §8 (round 3), §9 (round 4).

## Restored (2026-10-16 05:03–05:2x UTC)
`/root/why_long/` (working dir), `/dev/shm/why_long_store/`, `/dev/shm/why_long_maps/` from
`/workspace/lambda_OT/kvt/analysis/why_long_state/` (restore scripts `/root/restore2.sh`). GPU clocks under load:
~1,500 MHz at the 700 W cap (reason 0x4 SW power cap, normal), 670 TFLOPS bf16 — NOT throttled.

## Job runner
- `/root/r3/run3.sh <gpu> <log> "<cmd>"` (logs `/root/why_long/logs/<log>.log`, start/end in `/root/r3/run3.log`).
- `/root/r3/worker3.sh <gpu>` pops `/root/r3/queue3.txt` (`name<TAB>cmd`) only when the GPU has no compute process;
  `touch /root/r3/STOP3` stops after the current job.

## Running / done / next (2026-10-16 13:45 UTC)
- RESULTS (report §10): G4 (rc-5b5b6b1655f9; ν8 generic-mix base + logic-heavy generic self-study stage 2):
  DevEval .336 (+.062 [.020, .097] vs 1.7B; selection-free +.068 [.027, .108]); ZebraLogic 200 .580 (−.015 tie;
  EXPLORATORY: gate not met). G2n8: DevEval +.050, ZebraLogic .510. G1n8: DevEval +.052, ZebraLogic .425.
- running: fresh ZebraLogic confirmation (§10.2 pre-registered): conf_A (1.7B native, all 474 items, local store),
  conf_G4, conf_G2n8 (--examples 474; items 200–473 = 274 untouched puzzles). Table: `START=200 python /root/r3/pair2.py
  zebralogic 474 G2n8 G4` (needs 1.7B rows from the LOCAL store: edit pair2 to read A via arm_rows of
  /dev/shm/why_long_store/reason/zebralogic/native/1.7B/full-*.jsonl).
- queued: G4s1_fit (seed 1, proxies only). Building (subagent): G5 = 75% logic (/root/r4/G5.json) → fit → px → fresh set.
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
