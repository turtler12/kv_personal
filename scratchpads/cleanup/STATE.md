# Night STATE: read this after any session restart, then continue

The goal (user, asleep): keep refactoring/cleaning all night, then do ≥10 measured speedup rounds documented in docs/SPEEDUPS.md, with a clean round every 3 speedup rounds. In the morning, have the pipelines READY but NOT started (see NIGHT_PLAN.md). Never ask the user anything; keep working.

## How to resume after a restart
1. Look at the workflow journal of the current step (path below). If an agent has no result, relaunch:
   `Workflow({scriptPath: <script>, resumeFromRunId: <run>})`. Finished agents replay from cache.
2. Check background agents (the baseline perf agent writes `docs/perf_baseline_old.md`; if it is missing, relaunch the baseline task).
3. Commit finished work often: `git add -A kvt configs tests scripts scratchpads docs; git commit` on lily, local only. Push only cleanup-wip, never main.

## Current step
- Step 1: refactor-to-SPEC
  - script: `/home/xqsun/.claude/projects/-home-xqsun/0b24e5e9-a55a-42ef-928b-16707113b208/workflows/scripts/kvt-refactor-to-spec-wf_d401e75c-e68.js`
  - run: `wf_d401e75c-e68` (orcd died ~03:07; resumed 13:30 as task w7zs1kkhz; H200 pod was down at 13:26)
  - journal: `/home/xqsun/.claude/projects/-home-xqsun/0b24e5e9-a55a-42ef-928b-16707113b208/subagents/workflows/wf_d401e75c-e68/journal.jsonl`
- Next steps:
  - phase 3: `/home/xqsun/kv_cache/scratchpads/cleanup/phase3.js` (args: {c4: <critic4 text>})
  - speedup rounds: `/home/xqsun/kv_cache/scratchpads/cleanup/speedup_round.js` (args: {round: N, timings: <latest kvt perf json>})
- Baseline: docs/perf_baseline_old.md (old code on H200; done 02:35)
- Pods:
  - H200 dev pod: `ssh -p 47790 -i ~/.ssh/id_ed25519 root@103.196.86.60` (code `/root/kvc`, agent test helper `scratchpads/cleanup/podtest.sh`)
  - the 4090 pod: stopped
