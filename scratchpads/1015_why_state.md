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

## Running / done / next (2026-10-16 21:45 UTC)
- CANONICAL = G2n8 (ν 8 kept by user decision). Not adopted: G4, G4n16s65, G2n8long, G2n8text, G5, G2n8-full (lr 3e-5
  .1287, 1e-5 .1096 vs .1004), ν12 cancelled by the user. Generic drift metric: mild, does not track ZebraLogic (§10.8).
- running: GPU0 G2n8s1 (seed-1 refit rc-c5c9ff6025f4 + chained proxies: px_tfx, px_long, longval, gendrift);
  GPU1 ap_G2n8_math500 then ap_G2n8_bcb (plot agent; results → /workspace/lambda_OT/kvt/v2_g2n8/reason/, 1016 §2 rows;
  NO plot re-render: the Finetuning session renders).
- API: G2n8-q38 corpus (qwen/qwen3.8-2.4t-a95b; /root/r4/data/q38_raw/; no hard stop, user decision; ETA ~22:25) →
  pin → /root/r4/G2n8q38.json → fit on first free GPU → long-val + gendrift + TF / 8k proxies (§10.9 rule).
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
