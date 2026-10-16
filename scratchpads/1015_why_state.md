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

## Running / done / next (2026-10-16 15:00 UTC)
- FINAL VERDICT (report §10): one generic map G4 (rc-5b5b6b1655f9, /root/r4/maps/G4.safetensors) beats 1.7B on
  DevEval (+.062; selection-free +.068), QuALITY-think (+.090 [.030, .150], pre-registered) and QuALITY letters
  (+.115); ties (leaning toward a loss) on ZebraLogic (fresh 274: −.058 [−.120, .011]). G2n8 ≈ G4.
- running: GPU1 G5_fit restarted 15:16 (first attempt died: /dev/shm full; cleared kvt-cap + old kvt-teacher memo);
  GPU0 G4s1_fit (rc-96f5253aed0c, seed 1). Watch /dev/shm (`df -h /dev/shm`): capture store + teacher memo grow per fit.
- queue: px_G5 (tfx + ZebraLogic-50 + drift), pxtfx_G4s1. G5 → fresh set only if its 50-item proxy clearly > G4 (.56).
- QA eval caches: /root/r4/cache (evaluate-benchmark), analysis /root/r3/qa_pair.py; QuALITY-think /root/r3/pair3.py.
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
