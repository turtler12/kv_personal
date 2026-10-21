# Night STATE: read this after any session restart, then continue

The goal (user, asleep): keep refactoring/cleaning all night, then do ≥10 measured speedup rounds documented in docs/SPEEDUPS.md, with a clean round every 3 speedup rounds. In the morning, have the pipelines READY but NOT started (see NIGHT_PLAN.md). Never ask the user anything; keep working.

## How to resume after a restart
1. Look at the workflow journal of the current step (path below). If an agent has no result, relaunch:
   `Workflow({scriptPath: <script>, resumeFromRunId: <run>})`. Finished agents replay from cache.
2. Check background agents (the baseline perf agent writes `docs/perf_baseline_old.md`; if it is missing, relaunch the baseline task).
3. Commit finished work often: `git add -A kvt configs tests scripts scratchpads docs; git commit` on lily, local only. Push only cleanup-wip, never main.

## Machine (2026-10-21): everything runs from this GCP VM `onetriangle` (home /home/xiaoqingsun004, 4 CPUs, 15 GB RAM, 197 GB disk)
- Every `/home/xqsun` path in the repo and in ~/.claude was rewritten to `/home/xiaoqingsun004` (Claude-side backup:
  claude_files_backup.tgz in the 0b24e5e9 session scratchpad). Lead VM: 4 CPUs, 15 GB RAM, so no heavy python here (tests go to the pod).
- Round 2 run `wf_f7be6002-d58` died in a machine outage: its journal has only scout starts, no results. Restart round 2 from scratch.
- Pod restarted: new port 13947. Rebuild after any restart: sync code to /root/kvc, then
  `setsid nohup bash /root/kvc/scratchpads/cleanup/pod_bootstrap.sh > /root/bootstrap.log 2>&1 &` (venv from the
  /workspace env artifact in ~30 s, then weights).
- ~/kvt_ref, ~/kvt_data_ref, ~/kvt_scratch, ~/kvt_untracked_20261019 are on this VM. ~/kvt_ref_venv was NOT
  (rebuild it from ~/kvt_ref_venv_manifest.txt only if a task needs old-code golden values).

## Current step
- Done: refactor-to-SPEC (CORE + 10 modules), migrate, phase-3 integration (commit 8fc26e77), round-0 perf table in docs/SPEEDUPS.md.
- Round 1 DONE (commit ed01c278; table in docs/SPEEDUPS.md).
- Step 4 (since 17:10): SPEEDUP ROUND 2
  - script: `/home/xiaoqingsun004/kv_cache/scratchpads/cleanup/speedup_round.js`
  - args: `{"round": 2}`
  - run: `wf_f7be6002-d58` (DEAD, machine outage; produced nothing; restart with a fresh run)
- User (16:15 / 16:50): 3 HIGH-QUALITY speedup rounds minimum (round 1 running, then 2 and 3, each with 4 profiling scouts incl. the end-to-end ITERATION loop); keep adding rounds while scouts still find >=1.3x wins on any stage; the user must be able to iterate train-map + eval FAST. Then ONE final clean round, docs, push lily.
- Next steps:
  - phase 3: `/home/xiaoqingsun004/kv_cache/scratchpads/cleanup/phase3.js` (args: {c4: <critic4 text>})
  - speedup rounds: `/home/xiaoqingsun004/kv_cache/scratchpads/cleanup/speedup_round.js` (args: {round: N, timings: <latest kvt perf json>})
- Baseline: docs/perf_baseline_old.md (old code on H200; done 02:35)
- Pods:
  - H200 dev pod: `ssh -p 13947 -i ~/.ssh/id_ed25519 root@213.181.111.152` (code `/root/kvc`, agent test helper `scratchpads/cleanup/podtest.sh`)
  - the 4090 pod: stopped

## Update 14:10
- Refactor workflow wf_d401e75c-e68 was stopped on purpose; it is superseded.
- `kvt-finish-and-integrate` (run wf_8ee29da3-d67, script `.../workflows/scripts/kvt-finish-and-integrate-wf_8ee29da3-d67.js`) is running:
  - MIGRATE-2: done.
  - INTEGRATE: running.
  - GUARDS and C4 come after.
- Speedup round 1: run wf_21d47b1a-09d, script `scratchpads/cleanup/speedup_round.js`, started 14:10 alongside INTEGRATE. Its files are disjoint (stats/methods/train/maps/engine/gen/evals).
- Round log: docs/SPEEDUPS.md. Round 2 starts when round 1 is done and kvt perf exists; measure with `kvt perf` on the H200.

## Reporting (user)
After EACH speedup round, report to the user: per change BEFORE (what the code did) / AFTER (what it does now) / measured speedup, plus the round's results table from docs/SPEEDUPS.md.
