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

## Running / done / next (2026-10-16 08:20 UTC)
- DONE round 3 (§8): d1, a2, a0, b0, b1, a1 (DevEval oracle). Round-4 done: R1 (MLP adapter; flat at 160 steps,
  unconverged, paused), G2' fit rc-93692fe95298 + tfx proxies (DevEval F .274 vs control .303), why_scale exactness
  (k2 == rc-3ba4 base, diff 0.0), in-sample DevEval R² ceilings (k28 .81/.72; F invalid: sink excluded -> ctx0 refits).
- running: GPU0 G1_fit rc-9e12ecbb2684 (generic-mix base + rc-3ba4 stage 2); GPU1 R2_steps640_fit rc-49ca5d588ea4.
- queue (/root/r3/queue3.txt): pxgen_G2p (ZebraLogic-50 gen + readout), ctx0_deveval, ctx0_zebralogic (capacity
  ceilings with sink + TF F), scale_dev_stream, scale_generic (65M-token generic stream ladder + R² on both benches),
  G2_fit rc-5751d1b2e50c. Then: px for G1 / R2 / G2 (`bash /root/r3/px_tfx.sh <name> <rc>` + `px_gen.sh <name>`).
- maps for evals: /root/r4/maps/<name>.safetensors (kvt.reason arm A->B@file:<name>, KVT_REASON_MAPPER_ROOT=/root/r4/maps).
- tools: why_round3.py (tfx, proxy, summ, resolve), why_scale.py (streamed moments + rungs), why_long_round2.py --extra.
- pre-registered: convergence rule (§9.4): if R2 beats rc-3ba4 on proxies, re-run R1 and best G2 at R2's budget.
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
