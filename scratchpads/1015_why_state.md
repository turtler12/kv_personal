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

## Running / done / next (2026-10-16 10:25 UTC)
- DONE: G1n8 (rc-1a6a3cbe1089, generic-mix base ν8 + rc-3ba4 stage 2, converged) — TF F DevEval .163 (= task map),
  ZebraLogic .147; full ZebraLogic 200 = .425 (vs 1.7B −.17 [−.255, −.095]; drift 2.75). 65M scaling: data alone
  flat beyond 6.5M; ν28 only ≈ ν8 at 65M. Fused map apply (KVT_MAP_FUSED=1): k8 4.6 ms/1k (was 24.4).
- running: GPU1 full_dev_G1n8 (DevEval 500, retry pass); tmux `scoreG1n8` auto-scores it when done
  (log /root/r4/score_G1n8.log); GPU0 G3_M1 (on-policy from G1n8, ν8, 640 budget; smoke passed).
- queue: G3_C, solve_extra (sp/pca rungs, tag capfw2), G2n8_fit, G1b_fit, ctx0_zebralogic, R1b_fit.
- after G3_M1/G3_C: ZebraLogic 200 each (`bash /root/r3/qfull.sh <name>` queues zebra+dev; for zebra only edit) +
  readout drift (`python /root/r3/drift.py <sub>:<arm>`), M1 − C paired (why_long_round2.py --extra G3_M1 G3_C).
- DevEval table: `python tools/why_long_round2.py --bench deveval --n 500 --extra G1n8`.
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
