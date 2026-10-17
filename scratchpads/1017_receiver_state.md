# 1017 receiver size — live state (1.7B → 4B / 14B / 32B, G2n8-sup1k recipe)

Plan: `/home/xqsun/.claude/plans/snug-imagining-nautilus.md`. Report: `reports/1017_receiver_size.md`.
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

## Status
- 2026-10-17 ~19:50 UTC: Phase 0. venv rebuild (first uv sync stalled on 7 nvidia wheels; killed + re-run, log
  /root/rebuild_venv.log); weights → /dev/shm/hf-hub via /root/dl_weights.sh (pinned revs); DevEval harness building.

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
