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

## Running / done / next (2026-10-16 19:55 UTC)
- CANONICAL generic v2 = G2n8 (rc-55454b9da9ab; /root/r4/maps/G2n8.safetensors), selected on LONG generic validation
  (§10.5). Not adopted: G4 (+.0025), G4n16s65 (+.0053; but lowest ZebraLogic drift), G2n8long (+.0012; truncation
  refuted), G2n8text, G5. G4 stays as a secondary row (it was chosen partly on eval-subset proxies).
- running: plot suite for G2n8 (subagent; ap_G2n8_* lines; plot tools/plot_1013_p1.py --v2-*; table for §10);
  then gendrift_g8k (G2n8 / G4 / G4n16s65 / G2n8long; summary `python tools/why_round3.py gendsum --tag g8k`);
  then G2n8full_lr3e5_fit (adapter=full, rc-0f740edd1574; 1e-4 config rc-3c8f33490a35 only if 3e-5 learns).
- after: update §10 headline/table to G2n8 (G4 secondary); selection by §10.6 rule (long-val within 2 SE, then
  lower generic drift).
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
