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

## Running / done / next (2026-10-16 19:05 UTC)
- Selection so far (stage-2 val, short generic val, LONG generic val): G2n8 ≈ G4 best; G4n16s65 not adopted (worse
  long-val .1023 vs .0970) though it cuts ZebraLogic drift (1.51 vs 2.24); G2n8text not adopted; G5 no gain.
- running: GPU0 G2n8long_fit (training at L 24576; ETA ~19:40) → px_G2n8long (tfx + ZebraLogic-50 8k drift + long-val
  score, auto-promoted by tmux promoteLong). GPU1: all-plot evaluation of G4 (subagent; G4 jobs inserted after
  longval; plot tools/plot_1013_p1.py → "generic v2 (G4)"; table for §10); as_* duplicate screen lines parked in
  /root/r3/parked_as.txt.
- next: if G2n8long wins long-val + proxies → canonical v2 = G2n8long; rerun the all-plot suite for it and swap the bar;
  fresh ZebraLogic 274 + DevEval 500 for it.
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
