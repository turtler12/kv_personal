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

## Running / done / next (2026-10-16 11:45 UTC)
- HEADLINE: G1n8 beats 1.7B on DevEval 500 (+.052 [.018, .084]); loses ZebraLogic 200 (.425). Verdict draft = report §10.
- G2n8 (rc-55454b9da9ab): TF DevEval F .139, ZebraLogic-50 .48, drift 2.20. Running: GPU1 full_dev_G2n8 (auto-score
  tmux scoreG2n8 → /root/r4/score_G2n8.log), then full_zebra_G2n8.
- G4 (rc-5b5b6b1655f9, 50% logic self-study): fitting on GPU0 (rollouts), then px_G4 (tfx + ZebraLogic-50 + drift).
  Full ZebraLogic 200 for G4 only if drift ≤ 1.8 (`python3 /root/r3/qzebG2n8.py` pattern, name G4).
- killed/parked: G1b (preempted twice; at queue end), R1b, ctx0_zebralogic (fillers), full_zebra_G3_C (= G1n8).
- DevEval table for file arms: `python /root/r3/pair.py deveval 500 G1n8 G2n8`; ZebraLogic: `pair.py zebralogic 200 ...`.
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
