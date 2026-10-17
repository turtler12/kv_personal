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

## Running / done / next (2026-10-17 03:10 UTC; builder resumed after a restart; user away until ~05:00)
- **DONE:**
  - §10.13 / §10.14 (diagnostics; H1 skipped).
  - §10.9 q38: 8B-authored supervision matters.
  - Plot with two generic bars + /workspace v2_sup1k; 1016 §2 sup1k column.
  - §10.15 LOGO-KK refuted (generator novelty on K&K only; the seed floor equals the child's absolute changes).
  - §10.17 H2: ties on all targets, not adopted. Token-class side check.
  - Interim bottom line at the top of §10 and in 1016 §4.
- **GPU0:** `ctab_sup1kctab` = `/root/r4/ctab_pipeline.sh` (rc-1420c04e3643; pre-registered §10.16): fit → long-val → TF F →
  ZebraLogic-50 8k → ZebraLogic 474 (fresh 274 = items 200–473 decides). ETA ~05:20.
  - Analysis: fresh 274 via `/root/r3/conf.py G2n8sup1k G2n8sup1kctab` (prints the first-200 / FRESH tables);
    mechanism via `tools/round5_diag.py --maps G2n8sup1k G2n8sup1ks1 G2n8sup1kctab --ref G2n8sup1k`.
  - No-harm: long-val ≤ +.004 vs sup1k; DevEval-100 TF F ≤ +.005.
- **GPU1:** sup1ks1 (rc-57434da8c427, `/root/r4/sup1ks1.sh`, fit + long-val + TF F + 8k drift; store_tag bug fixed by the
  ctab builder), then gd_sup1k (generic drift for sup1k s0 / s1).
- **Final recommendation rule (§10.6):** long-val-eligible = sup1k (best), H2 (+1.2 SE); G2n8 is +3.8 SE (not eligible).
  Secondary = generic drift. Settle with sup1k seed 1: if s1 also beats G2n8 on long-val beyond the seed gap →
  recommend sup1k.
- Stale watcher `/root/r4/teacher_q38_nocap.sh` (PID 508511): leave it (main raised it with the user). API: q38 $36.73.
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
