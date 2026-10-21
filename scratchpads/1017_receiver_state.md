# 1017 receiver size — live state (1.7B → 4B / 14B / 32B, G2n8-sup1k recipe)

Plan: `/home/xiaoqingsun004/.claude/plans/snug-imagining-nautilus.md`. Report: `reports/1017_receiver_size.md`.
Pod: `ssh -o ConnectTimeout=15 root@213.181.111.129 -p 19659 -i ~/.ssh/id_ed25519` (4×H200, 2 TB RAM, /dev/shm 469 GB,
local disk 300 GB). Code `/opt/kv_cache` (lily). Env `source /root/rs_env.sh` (= /workspace/kvenv-gpu.sh + local roots).

## Local roots (/root/rs; synced to /workspace by ONE serialized writer)
| what | local | env |
|---|---|---|
| reason results (natives + map arms) | /root/rs/reason | KVT_REASON_ROOT |
| evaluate-benchmark caches | /root/rs/cache | KVT_CACHE_ROOT |
| mappers / run configs | /root/rs/mappers, /root/rs/runconfigs | KVT_MAPPER_ROOT, KVT_RUNCONFIG_ROOT |
| policy store (receiver answers) | /root/rs/policy_cont | KVT_POLICY_STORE |
| generic-mix pool / selfstudy corpus | /root/rs/domain, /root/rs/selfstudy | KVT_DOMAIN_DIR, KVT_SELFSTUDY_DIR |
| DevEval harness / logs | /root/deveval (+ /root/deveval-venv), /root/rs/deveval_logs | KVT_DEVEVAL_*; scorer key deveval-score-v2-clean |
| queue | /root/rs/q/gpu<G>.txt (`name<TAB>cmd`), workers `/root/rs/worker.sh <G>`, logs /root/rs/logs | |

Inputs copied once (Phase 0): generic-mix-v1.jsonl (+ .json), generic-selfstudy-v1.jsonl (sha 41ee9cde…), rc-8660e1807241,
QMSum key facts, existing natives (zebralogic / deveval / qmsum native/{1.7B,4B,8B,32B}; cache/native/*/{quality_d50q10,
longbench2_28k}_abcd.json).

## Goal (user, via main, 2026-10-17 ~20:50 UTC; user away 5-6 h)
"How usable is 1.7B as a source cache, even up to 32B; how does source / receiver scale". Deliverables in order:
(1) plots/1013_p1_accuracy_{4B,14B,32B}.png (18 evals; 1.7B native / 1.7B->xB generic sup1k map / xB native), mirrored
to /workspace/lambda_OT/kvt/plots/ + local plots/; (2) scaling summary in the report (gap recovered per eval x receiver
+ measured fused prefill speedup); (3) if 1.7B->32B recovers badly: one-knob arms selected on held-out val KL with a
critic each round (nu 12/16, longer stage 2, more stage-1 data); (4) if time: 4B-source maps (4B->14B / 4B->32B).

## Status
- 19:50 UTC Phase 0 (venv: PyPI fastly stalls -> 7 nvidia wheels from pypi.nvidia.com, sha-checked, /root/finish_venv.sh).
- 20:45 Phase 1 natives done (5 core benches x 5 sizes; report §1). Answers 4B / 14B published (policy_answers/<M>/cap1024).
- 20:47 32B stage-2 smoke OK (peak 75.4 GiB alloc, 20 s/step).
- 20:51 queues: GPU0 remaining natives (14B all rest evals, 32B think extensions with explicit --batch 17/18/11 = the
  existing result keys, 32B math500 / bcb); GPU1 fit_4B; GPU2 fit_14B; GPU3 gen_32B -> fit_32B.
- Builders: MATH-500 / BCB scorer envs (keys must match the plot's); plot_1013_p1 --receiver option.
- 21:04 fit_4B done (stop 80, best .1396 @ 60); 21:54 fit_14B done (stop 195, best .0998 @ 175; 1st attempt crashed
  on a mid-run pull -> NEVER pull on the pod while fits run; .rs1017/push.sh pulls only with PULL=1);
  22:51 fit_32B done (stop 165, best .1122 @ 145). Maps in /root/rs/mappers/1.7B-to-<M>/.
- 22:53 plots/1013_p1_accuracy_4B.png final (local + /workspace/lambda_OT/kvt/plots/). 14B / 32B evals running.
- Scorers: MATH-500 /root/b2/mvenv, BCB /root/bcb (keys identical to the plot's; /root/rs/score_gen.sh; BCB scoring
  creates /nonexistent_path = the old pods' state, item 536). /root/rs/autoscore.sh loop (CPU) scores / judges every
  quiet generation file every 5 min (touch /root/rs/q/STOPSCORE to stop).
- Queued after the 32B map evals: fit_4Bsrc_14B (GPU0), fit_4Bsrc_32B (GPU1) = `kvt learn --prefill 4B --decode M`.
- Tables: `tools/receiver_sweep_table.py --models 1.7B 4B 8B 14B 32B --map 4B=rc-8660e1807241 --map
  "8B=rc-8660e1807241|file:G2n8sup1k" --map 14B=rc-8660e1807241 --map 32B=rc-8660e1807241 [--rest]`.
  Plots: `tools/plot_1013_p1.py --receiver <M> --out /root/rs/plots/1013_p1_accuracy_<M>.png`.
- 00:10 (10-18) all 18 evals x {4B, 14B, 32B} maps done; plots 1013_p1_accuracy_{4B,14B,32B}.png published (local +
  /workspace/lambda_OT/kvt/plots/); report §3 scaling summary (3bfd482). Deliverable 3 not triggered.
- Deliverable 4 running: fit_4Bsrc_14B (GPU2), fit_4Bsrc_32B (GPU0), fit_4Bsrc_8B (GPU1; 8B cap1024 answers from
  policy_answers/8B, generated at cap 1024 by the big->small session); /root/rs/after_fit.sh watchers queue smoke + core
  (`bash /root/rs/map_eval_jobs.sh <M> <gpu> <smoke|core|rest> 4B`, job names s4B_<M>_*). Table:
  `--map "4B>32B=rc-8660e1807241"` (gap vs the 4B native; map vs the 1.7B-source map).
- GPU3: ZebraLogic fresh 274 (items 200-473): fresh_n17 (1.7B native), fresh_m32 (1.7B->32B map), fresh_n32 (32B native).
- 02:30 source-axis core 5 done (report §4). 02:45 ZebraLogic task maps (1013 recipe rc-d20f4e599ee7, decode M):
  `bash /root/rs/jobs_task.sh <M> <gpu>` = traces (zebralogic_task_{train,val}, --max-new 1088 --alloc-new 4096 --batch 32)
  -> fit -> ZebraLogic 474; traces cached by /root/rs/task_traces_manifest.py <M> -> policy_answers/<M>/task-zebralogic/.
  32B task fit: val trace KL .137 -> .0605 (@70, stop 90). 14B: traces done, fit running (GPU0).
- 03:05 ladder plot plots/1017_receiver_ladder.png (tools/plot_receiver_ladder.py; numbers /root/rs/plots/
  1017_receiver_ladder.json). Fresh-274 for 14B (generic map + native) queued on GPU1 for the 14B task comparison.
- 04:30 §5 ZebraLogic task maps done (14B: ties native; 32B: .785 / .825, gap rec. .70 / .86); 14B / 32B plots
  re-rendered with `--receiver-task zebralogic=rc-d20f4e599ee7`. Analysis: `python /root/rs/task_zebra.py 14B 32B`.
- 03:40- reasoning-on code (deveval_think / bcb_think, 41095c7): `bash /root/rs/jobs_think.sh <gpu> n1.7B n<M> m<M>`
  (m8B = file:G2n8sup1k with KVT_REASON_MAPPER_ROOT=/root/rs/maps8B); autoscorer /root/rs/autoscore4.sh (stop:
  touch /root/rs/q/STOPSCORE4) scores think files too. §6 readout pre-registered (61d5b51).
- After each fit: KL curve + map shape, `bash /root/rs/map_eval_jobs.sh <M> <gpu> smoke`, check, then `core`, then `rest`.

## Resume
1. weights: `bash /root/dl_weights.sh` (after a pod restart /dev/shm is empty); venv: `bash /root/rebuild_venv.sh`.
2. workers: `for g in 0 1 2 3; do setsid nohup bash /root/rs/worker.sh $g >/dev/null 2>&1 </dev/null & done`;
   re-enqueue unfinished jobs (every kvt.reason / native_eval / gen job skips finished items or store files).

## Compat preflight (agent, 2026-10-17 ~20:00 UTC): no blockers
- Configs / RoPE / tokenizer identical across 1.7B/4B/14B/32B (tools/receiver_compat_check.py: "OK"); bands nu 8 valid
  for T = 36 / 40 / 64; map 72 / 80 / 128 matrices (0.60B / 0.67B / 1.07B params).
- Do NOT set HF_HUB_OFFLINE=1 (transformers 4.57.3 tokenizer load calls model_info()). Cgroup RAM = 1,006 GB.
- 4B stage-2 smoke (tools/stage2_smoke_receiver.py, longest prompts): peak 18.7 GiB alloc, 15.5 s / step.
  32B estimate 83–92 GiB alloc; smoke: `nohup setsid bash /root/rs/smoke_32B.sh <GPU> > /root/rs/smoke_32B.log 2>&1 &`.
- /dev/shm: 3 fits concurrently with the shared capture store fit (100 + 47 + 60 + 67 + 107 = 381 of 469 GB). Fits:
  KVT_TEACHER_STORE=off (or local disk), keep KVT_CAPTURE_STORE default.

- 06:40 (10-18) Qwen work stopped for the night (user: GPUs to the non-Qwen study). Workers 0-3 + cpu worker +
  autoscore stopped (/root/rs/stop_workers.sh). Parked jobs (resume by appending to /root/rs/q/gpu<G>.txt and starting
  `setsid nohup bash /root/rs/worker.sh <G>` after `rm /root/rs/q/STOP<G>`): /root/rs/q/PARKED_think_4B_14B.txt =
  n14B / m4B / n4B think (both benches) + m32B / n32B think (32B native DevEval 196/500, BCB 223/500 rows; 32B map
  DevEval first pass 500/500, retry pending; BCB not started). §6.1 written from the complete arms. Ladder plot NOT
  yet extended with the think columns (`tools/plot_receiver_ladder.py --with-think-code` once the arms are complete).

## Resume the Qwen receiver study later (everything needed)
- Results (self-contained copy, ONE writer: `bash /root/rs/sync_ws.sh`): `/workspace/lambda_OT/kvt/receiver1017/{reason,
  cache,mappers,runconfigs,q_logs}` (local roots /root/rs/* minus the reused 1.7B / 8B natives, which stay in the main
  /workspace stores). Receiver answers: `/workspace/lambda_OT/kvt/policy_answers/<M>/cap1024/` (+ task-zebralogic/).
  Plots: `/workspace/lambda_OT/kvt/plots/1013_p1_accuracy_{4B,14B,32B}.png`, `1017_receiver_ladder.png`.
- Restore on a new pod: setup (PyPI fastly may stall -> /root/fetch_wheels.sh + /root/finish_venv.sh pattern), weights
  (/root/dl_weights.sh), `rsync` receiver1017/{reason,cache,mappers,runconfigs} -> /root/rs/ (serially), copy the 8B
  map file `v2_sup1k/mappers/G2n8sup1k.safetensors` -> /root/rs/maps8B/, the 1.7B / 8B natives (`.rs1017/copy_inputs.sh`,
  `copy_rest.sh`, `copy_8bmap.sh`), scorer envs (`/root/rs/build_scorers.sh`; recipe /workspace/lambda_OT/kvt/bcb_env),
  DevEval harness (`tools/deveval_harness.sh`), env `/root/rs_env.sh` (+ /root/rs/rs_env_extra.sh). All helper scripts
  are mirrored in the local checkout under `.rs1017/` (untracked; copy to the pod).
- Tables / plots: `tools/receiver_sweep_table.py` (maps `M=rc-8660e1807241`, `8B=rc-8660e1807241|file:G2n8sup1k`,
  `4B>M=...`), `tools/plot_1013_p1.py --receiver M [--receiver-task zebralogic=rc-d20f4e599ee7]`,
  `tools/plot_receiver_ladder.py [--with-think-code]`, `.rs1017/{task_zebra,think_code,fresh274}.py`.
- Open items: §6 readout (reasoning-on code) if not finished; maps for 4B-source plots (not requested); task maps for
  other benches (user: NOT wanted); a second fit seed per receiver (never run).
