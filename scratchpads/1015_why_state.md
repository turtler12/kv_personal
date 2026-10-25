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

## Status (2026-10-17 04:45 UTC): ROUND 5 CLOSED; both GPUs idle (nothing queued)
- Final summary at the top of 1015 §10 (commit 18913d7b).
  - sup1k ≡ G2n8 on 17 / 18 evals.
  - q38: 8B-authored supervision matters.
  - Diagnostics §10.14.
  - LOGO-KK refuted (§10.15), H2 null (§10.17), sup1k+ctab REFUTED (§10.16: fresh 274 +.018 [−.033, +.066], drift
    unchanged), so the 18-eval suite was not run.
  - ZebraLogic grid reasoning needs a task-specific map.
- Recommended canonical: G2n8-sup1k (rc-8660e1807241; §10.6 rule at two seeds, §10.18). G2n8 is the reference. The 1016
  re-title is the user's call (note at the top of 1016).
- Plot with both generic bars: plots/1013_p1_accuracy{,_2generic}.png on the pod and in /workspace/lambda_OT/kvt/plots/.
  Outputs: /workspace/lambda_OT/kvt/v2_sup1k/ (self-contained). Render script with /workspace roots:
  /root/allplot/run_plot_ws.sh.
- Maps in /root/r4/maps: G2n8sup1ks1, G2n8sup1kthink, G2n8nokk, G2n8sup1kctab, G2n8q38. Readouts: longval g16k,
  gendrift g8k, gdkk, readout/zebralogic/*_8k.
- Not done:
  - ctab outputs are not copied to /workspace (refuted arm; local only);
  - stale watcher /root/r4/teacher_q38_nocap.sh (PID 508511) still sleeping; the user was told; kill was denied to the
    builder.
- API: q38 $36.73 total.
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
