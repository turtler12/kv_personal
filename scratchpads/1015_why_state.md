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

## Running / done / next (2026-10-16 09:25 UTC)
- KEY FINDINGS so far (report §9.6–9.8): broad generic base (G1) is the best k2 arm (DevEval F .231, ZebraLogic .185);
  more SOURCE LAYERS (kv_nu) cut F sharply (generic base-only ν8: DevEval .50, ZebraLogic .55 vs ν2 .73/.95); ν28 is
  data-limited (65M run decides). Generic arms all still drift (late own/TF ≈ 2.7). ZebraLogic-50: G1 .46, G2' .44,
  R1 .42, R2 .32, rc-3ba4 .36, 1.7B .58.
- running: GPU0 G1n8_fit rc-1a6a3cbe1089 (G1 with kv_nu 8, 640 steps early-stop); GPU1 scale_generic (65M snapshot
  ~10:00, then R² + TF F per rung; tags scale_<tokens>).
- queue: maptime2 (packed-runtime timing), solve_extra (sp4/sp8/pca rungs on FineWeb 6.5M moments, tag capfw2),
  G1b_fit (rc-5978e4d587dc), G2n8_fit (rc-55454b9da9ab = G1n8 + self-study), ctx0_zebralogic, R1b_fit.
- after G1n8: `bash /root/r3/px_tfx.sh G1n8 rc-1a6a3cbe1089 && bash /root/r3/px_gen.sh G1n8`; if promising →
  full ZebraLogic 200 + DevEval (harness building in tmux `harness` → /root/deveval, /root/deveval-venv).
- summaries: `python /root/r3/capsum.py <tags>`, `python tools/why_round3.py proxy <names>`,
  `python tools/why_long_round2.py --bench zebralogic --n 50 --extra <names>`.
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
