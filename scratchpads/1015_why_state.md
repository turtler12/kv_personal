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

## Running / done / next (2026-10-17 01:30 UTC; builder resumed after a restart; user away until ~05:00)
- **DONE:**
  - §10.13 (critic plan, pre-registered) and §10.14 (round-5 diagnostics; H1 SKIPPED, job held in `/root/r4/H1_held.txt`).
  - §10.9 q38 verdict: long-val +.0042 ± .0009, i.e. 8B-authored supervision matters. Full evals not run, per the rule.
  - sup1k plot suite + QMSum judge + BCB (key env-31ee2bc7f098) + MATH-500 scoring.
  - Plot with two generic bars: plots/1013_p1_accuracy{,_2generic}.png on the pod and in /workspace/lambda_OT/kvt/plots/.
  - /workspace/lambda_OT/kvt/v2_sup1k/ (self-contained: sup1k + G2n8 outputs and store entries; a render from it
    reproduces the table 18/18).
  - 1016 §2: sup1k column, BCB footnote.
  - Flags sent to main (`/root/allplot/run_plot_ws.sh` = the /workspace version).
- **GPU0:** `H2_sup1kthink` = `/root/r4/h2_pipeline.sh` (log `/root/why_long/logs/H2_sup1kthink.log`): generate → compose
  → smoke → fit rc-a01eac11d7e6 → long-val → lhthink 200 / bamthink 84 / qthink 500 → px / gendrift. ETA ~03:00.
  - Analysis: `tools/pair_reason_arms.py <bench> <n> G2n8sup1kthink G2n8sup1k G2n8` (env3 + KVT_REASON_ROOT=
    /dev/shm/why_long_store/reason). Rule: §10.13 (4).
- **GPU1:** LOGO-KK (rc-b89bb9b43999; scripts `/root/r4/nokk/`). ref_parent done 01:17, then nokk_fit (running) →
  nokk_px (child trajectories, gdpair child − parent, long-val) → nokk_floor. Paired table at
  `/root/why_long/round3/gendrift/gdkk/gdpair.G2n8nokk-G2n8.md`. Rule: §10.13 (2). ETA ~02:45.
- Stale watcher `/root/r4/teacher_q38_nocap.sh` (PID 508511): leave it (main raised it with the user). API: q38 $36.73.
- At the end: short summary at the top of §10 (sup1k vs G2n8 on all evals, q38 verdict, LOGO-KK / H2, recommended map).
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
