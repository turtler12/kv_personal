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

## Running / done / next (2026-10-17 00:30 UTC; builder resumed after a restart; user away until ~05:00)
- CANONICAL = G2n8 (ν 8). G2n8-sup1k (rc-8660e1807241, §10.11) ties it on DevEval / ZebraLogic; long-val is better.
- **Plan after the critic** (`scratchpads/1017_critic_round.md`, adopted by main 00:30; pre-registered in §10.13):
  - diagnostics done (§10.14);
  - H1 SKIPPED (precondition (a) failed; job line kept in `/root/r4/H1_held.txt`);
  - LOGO-KK on GPU1 after the q38 readouts (a builder fork makes the corpus, store, fresh K&K / FLD readout set and
    queue lines);
  - H2 retargeted to LongHealth / BAMBOO / QuALITY-think on GPU0 after the plot suite.
- **GPU0:** queueA `/root/allplot/queueA.txt` (worker `/root/allplot/worker_ap.sh 0`, STOP `/root/allplot/STOPA`).
  - sup1k plot items ap_sup1k_* run first, then `H2_sup1kthink` = `/root/r4/h2_pipeline.sh` (generate 828 flipped rows →
    compose → smoke → fit rc-a01eac11d7e6 → long-val → lhthink 200 / bamthink 84 / qthink 500 → px / gendrift).
  - `/root/allplot/post_sup1k.sh` (PID 591200, log post_sup1k.log) waits for ap_sup1k_qmsum → QMSum judge, then for
    ap_sup1k_bcb → BCB score (key bcb-score-v1+env-31ee2bc7f098) → touches POST_SUP1K_DONE.
  - Then, BY HAND: pull lily on the pod (needs ssh -A), `bash /root/allplot/run_plot2.sh plots/1013_p1_accuracy.png
    <table> <json>` (+ a copy as _2generic), copy to /workspace v2_sup1k + plots.
- **GPU1:** queue3 (worker3 1). G2n8-q38 fit done 00:23 (early stop 115, best .1009 @95 on its own Qwen3.8 targets);
  px_G2n8q38 (TF, long-val, 8k drift, gendrift) started 00:24. Full ZebraLogic 474 + DevEval 500 if long-val is
  within 2 SE of G2n8. Verdict → §10.9.
- G2n8 BCB re-scored under bcb-score-v1+env-31ee2bc7f098: 229 / 500 = .458 (unchanged). sup1k DevEval v2-clean 168 / 500.
- Stale watcher `/root/r4/teacher_q38_nocap.sh` (PID 508511): leave it (main raised it with the user).
- API: q38 total $36.73.
- At the end: short summary at the top of §10 (sup1k vs G2n8 on all evals, q38 verdict, LOGO-KK / H2, recommended map).
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
