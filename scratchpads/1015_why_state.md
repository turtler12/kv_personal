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

## Running / done / next (2026-10-16 10:55 UTC)
- HEADLINE: G1n8 (rc-1a6a3cbe1089; map /root/r4/maps/G1n8.safetensors) BEATS 1.7B on DevEval 500: .326 vs .274,
  +.052 [.018, .084] (+.060 on items 100–499); contamination check clean (/root/dc/dc_report.json). Loses on
  ZebraLogic 200 (.425 vs .595; drift 2.75). Fused apply: KVT_MAP_FUSED=1 (k8 4.6 ms/1k).
- G3: G3_C == G1n8 bit-identical (off-policy control: best at step 0). G3_M1 best held-out .0213 @30 (vs .0226).
- running: GPU0 full_zebra_G3_M1 (+ readout); GPU1 G2n8_fit (rc-55454b9da9ab).
- queue: solve_extra, G1b_fit, ctx0_zebralogic, R1b_fit. Parked: full_zebra_G3_C (/root/r3/parked.txt; redundant).
- next: G3_M1 M1−G1n8 paired (why_long_round2.py --n 200 --extra G1n8 G3_M1); G2n8 proxies
  (`bash /root/r3/px_tfx.sh G2n8 rc-55454b9da9ab`), DevEval for G2n8/G3_M1 if proxies say so
  (`bash /root/r3/qfull.sh <name>` + `tmux new -d -s score<name> "bash /root/r3/scoredev.sh <name> > /root/r4/score_<name>.log"`).
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
