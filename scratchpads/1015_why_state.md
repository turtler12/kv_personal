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

## Running / done / next (2026-10-16 ~05:30 UTC)
- DONE round 3: d1 (late ratio task base 3.40 ≥ 1.8; task map 1.07), a2 (matched-R² F .905: cliff domain-general),
  a0 (length not the confound), b0 (stage-2 delta ≈ V only in weight norm), b1 (K and V each ~¾ of stage-2 gain,
  layers 12–23 carry .80; attention-weighted R² < uniform, not raised by stage 2). Report §8.2.
- key_renorm arm BROKEN (rc-3ba4 emits "." -> 0/200); rows archived to /root/why_long/broken/keyrenorm_1016; not debugged.
- running: GPU0 DevEval oracle fit rc-a196c7ba002c (local store); GPU1 temp03_zebra filler (retry rows).
- queued: tfx_a1_deveval (waits for the oracle fit; `/root/r3/a1.sh`).
- in progress (subagent): G1 pool `domain:generic-mix` (kvt/domain.py "mix") + G2 self-study corpus; configs ->
  /root/r4/G1.json, G2.json; local store /root/r4/store. Then: GPU smoke, G1 fit + ZebraLogic 200, G2 fit + evals.
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
