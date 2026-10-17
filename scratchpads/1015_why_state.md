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

## Running / done / next (2026-10-17 00:25 UTC; user away 5+ h, coordinator plan 23:58)
- CANONICAL = G2n8 (ν 8). G2n8-sup1k (rc-8660e1807241, §10.11) ties it on DevEval / ZebraLogic, long-val better.
- **GPU split:** GPU0 = plot-suite queue `/root/allplot/queueA.txt` (worker `/root/r3/worker_ap.sh 0`, STOP
  `/root/allplot/STOPA`; worker3 0 stopped) -> plot agent aeb7ef07: sup1k on all 18 plot evals + QMSum judge, BCB
  re-score (new key bcb-score-v1+env-31ee2bc7f098) of sup1k + G2n8, /workspace/lambda_OT/kvt/v2_sup1k/, second green
  bar in tools/plot_1013_p1.py, 1016 §2 sup1k column. GPU1 = queue3 (worker3 1).
- GPU1 running: G2n8-q38 refit (manual `/root/r4/q38_refit.sh`, log `/root/r4/logs/G2n8q38_fit.log.tmp`; corpus
  re-pinned 35f6e8a2; superseded 12k fit archived in store `_archive/superseded-q38-maxtok12k/`). Watcher
  `/root/r4/q38_watch2.sh` prepends px_G2n8q38 (TF, long-val, 8k drift, gendrift) on END rc=0. If q38 within 2 SE of
  G2n8 on long-val: ZebraLogic 474 + DevEval 500 for it (conf.py / qsup1k pattern). Verdict -> §10.9.
- queue3 next: H1_sup1kn16s65 (stage2_on_base on base_65000000_k16 + readouts). H2 sup1k-think: agent a481d56 builds
  corpus/config/smoke, returns the fit command. H3 (ν28) only if time. Pre-registration §10.12.
- API: q38 total $36.73 (22.05 + 9.61 + redo 5.07); R1 + v4-pro ~$0.94 unused.
- At the end: short summary at the top of §10 (sup1k vs G2n8 all evals, q38 verdict, H1/H2, recommended map).
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
