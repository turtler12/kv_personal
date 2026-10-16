# Resume the "why" work (1015) on a fresh pod

Saved 2026-10-16 ~04:55 UTC when the throttled 4×H200 pod (213.181.111.137:12261) was stopped. Report:
`reports/1015_why_long_output.md` (round-1 verdicts final; round-2 section in progress). Plan / ranking:
`scratchpads/1015_long_output_robustness_plan.md`; round-2 design review: `scratchpads/1015_why_round2_review.md`.

## Where the state is (network volume)
`/workspace/lambda_OT/kvt/analysis/why_long_state/` (copied with one writer; `SAVED_AT` marks completion):
- `why_long/` = the pod's `/root/why_long` (results, tf/, tf_base/, tf2/, onpolicy/, reanchor/, kvrecon/, oracle/
  configs, readout/, queue2.txt, worker2.sh, logs, tier0.md, round2_zebralogic.md, p0/p1, summary.json, plots)
- `why_long_store/` = `/dev/shm/why_long_store` (local store: mappers, runconfigs, reason results of the local maps,
  policy_cont_smoke)
- `why_long_maps/` = `/dev/shm/why_long_maps` (flat copies of every map + base used by the why evals, incl. the in-sample
  oracle rc-363f884710b4 and the stage-1-only bases `base-rc-*`)
All code is on `lily` (tools/why_long_{output,summary,p0,p1}.py, tools/onpolicy_distill.py, kvt changes).

## Restore on the new pod
1. Standard setup (CLAUDE.md §2): clone `lily` → `/opt/kv_cache`, venv, weights 1.7B + 8B into `/dev/shm/hf-hub`
   (`KVT_ENV=/root/kvenv-gpu.sh bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B`; a local copy of
   `/workspace/kvenv-gpu.sh` at `/root/kvenv-gpu.sh` avoids a slow /workspace read).
2. Copy the state back to the SAME local paths (the queued commands use them), one copy at a time:
   ```
   S=/workspace/lambda_OT/kvt/analysis/why_long_state
   rsync -rl $S/why_long/ /root/why_long/
   rsync -rl $S/why_long_store/ /dev/shm/why_long_store/
   rsync -rl $S/why_long_maps/ /dev/shm/why_long_maps/
   rm -f /root/why_long/STOP2
   ```
3. Relaunch one worker per GPU you get for "why" (the fine-tune session uses its own queue /root/ft1015):
   `cd /root/why_long && setsid nohup ./worker2.sh <gpu> > /dev/null 2>&1 < /dev/null &` (it drains `queue2.txt`;
   jobs only start on a GPU with no compute process). Check the H200 clocks first:
   `nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,clocks_throttle_reasons.active --format=csv`.

## Round-2 job state at the stop
| job | state |
|---|---|
| M3(a) ZebraLogic (task stage-1 base alone) | **done**: .605 [.535, .670], n=200 (+.210 vs generic rc-3ba4; ties 1.7B; −.185 vs task map) |
| temp03_zebra (generic rc-3ba4 at temperature 0.3) | **partial** (killed at the stop; NOT in queue2.txt any more — re-add it; kvt.reason resumes the rows already written) |
| keyrenorm_zebra (generic rc-3ba4 + key_renorm at eval) | not run (an earlier attempt hit a quoting bug, archived in why_long/broken/) — in queue2.txt |
| m3a_deveval, m3a_qmsum | not run — in queue2.txt |
| od_M1_r1 (on-policy rollouts from rc-3ba4 + fit), od_C_r1 (matched 8B-sampled control) | not run (smokes passed; M1 rollouts were NOT cached) — in queue2.txt |
| eval_M1_zebra, eval_C_zebra, readout_zebra | not run — in queue2.txt |

Order (decided): temperature 0.3 → key_renorm → M3(a) DevEval / QMSum → M1 r1 → C r1 (full scale: 1,280 + 100 AM
prompts, cap 2,048, same init and fixed held-out rollouts) → their ZebraLogic 200 evals + the 200-trajectory
mechanism readout. Pre-registered gate: M1 − C ≥ +.10 on ZebraLogic (CI excluding 0) and the late (1–2k)
on-policy/TF error ratio → ~1. Round 2 of M1 only if M1 r1 − C ≥ +.05.
