# deepseek_host — 209.20.157.40 — 8×H100 80GB

Read-only observation October 14, 2026, 19:21–19:25 UTC. No remote modifications.

## GPU allocation and live models

- GPU **0**: **17,183 MiB**, Qwen3-8B prefill model for OneTriangle chat/API on **8780**, PID **3391547**.
- GPUs **1–2**: **38,409 / 33,321 MiB**, sharded Qwen3-32B decode model for the same **8780** service. Live `/api/models` confirms actual model IDs `Qwen/Qwen3-8B` and `Qwen/Qwen3-32B`. The run folder misleadingly contains `server-llama70-restore-v2`; that is not the current model identity. Health ready, Qwen8B→32B mapper loaded, **20 cached sessions**, **1,452,130,304 cache bytes**. 0% utilization during snapshots means waiting for requests, not free GPUs.
- GPU **3**: **42,063 MiB**, **71–73% utilization**, PID **3797915**. Dense-latent replication **Qwen3-4B→Qwen3-14B**, currently **evaluating ARC-Challenge**, last progress **311 / 1,172 rows (~26.5%)** at 19:22:36 UTC; evaluation output modified 19:24:00 UTC. Phase 1 reached **30,000 steps**, phase 2 **2,000 steps**; latest training checkpoint written 17:40 UTC. This is active evaluation under the train process, not ongoing optimizer training.
- GPU **4**: **17,965 MiB**, Qwen3-8B prefill model for old/generalization demo **8776**, PID **2509666**.
- GPUs **5–6**: **33,545 / 33,563 MiB**, Qwen3-32B sharded target for **8776**. Health ready, **0 sessions / 0 cache bytes**, mapper configured but **not loaded**. All three GPUs sampled at 0% utilization.
- GPU **7**: **64,149 MiB**, Qwen3-32B no-context target for demo **8777**, PID **2518292**. Qwen3-8B source also loaded **on CPU**. Health ready, **0 sessions / 0 cache bytes**, no mapper. GPU at 0% utilization.

## Campaign continuation and service caveats

Dense-latent campaign controller PID **3208322** has run since Oct 10 with `--resume`, GPU3 and a 72-hour per-pair cap. Six-direction sequence: **8→4 complete**, **4→8 complete**, **4→14 active**, then planned **8→14, 14→4, 14→8**. Parent orchestration remains active; deciding to stop only a child would not constitute cleanup of this campaign.

The host also runs OneTriangle backend port8001, frontend4173, Cloudflare, private tunnel to the GH200 video worker, and the **deepseek-gateway** Docker container (up five weeks). No DeepSeek model process occupies these GPUs in this snapshot; the host name and gateway do not establish that a DeepSeek model is loaded.

Enabled system services have restart rules: `deepseek-gateway`, `video-worker-tunnel`, `cloudflared-deepseek-api` **Restart=always**; OneTriangle backend/frontend **Restart=on-failure**. Stopping individual process IDs may trigger restarts of those managed services. Demo GPU servers are under `gpu_job.py` parents (not listed as dedicated system services); no restart guarantee was inferred for them. Legacy DeepSeek SSM v4/v5 service entries are failed.

## Stored work

Root disk: **26T total, 3.0T used, 23T free (12%)**. Home directory totals **2.7T**; shared memory `/dev/shm` uses **77G**. Mounted provider filesystem `/lambda/nfs/host-deepseek-flash` was not deeply inventoried.

- `/home/ubuntu/cross-family-scale72-20261003`: **1.8T**. Contains historical Llama8B→Qwen2.5-72B campaigns, trained mapper checkpoints and paired KV captures. Models **151G** (Llama8B **15G**, Qwen2.5-72B **136G**). Campaign v5/v6/v7/v9/v10 each ~**225G**, v11 **235G**, v4 **119G**, v2 **66G**; the large campaign sizes are mostly their `train` directories with `captures` and `checkpoints`. Further adaptation/ablation runs roughly **14G each**. This is substantial experimental artifact storage, not merely model cache.
- `/home/ubuntu/qwen-ministral-long-context-20261007`: **299G** = **246G runs/artifacts**, **52G model blobs**, runtime/data. Ministral-3-14B snapshot present. Historical remote run data/checkpoints remain despite latest work moving to lily.
- `/home/ubuntu/dense-ladder-20261008`: **298G** = **129G model cache**, **136G pilot-v004**, **33G pilot-v003**, source/leases.
- `/home/ubuntu/onetriangle-model-images-20261010`: **151G** = **132G public-model cache**, **20G handoff**, sparse/mapped build metadata.
- `/home/ubuntu/dense-latent-replication-20261008`: **121G** = **39G cache**, **16G pinned Qwen3-8B**, **36G six-direction engineering campaign**, **19G active full campaign**, **5.7G engineering-v002**, **7.1G runtime**, prepared data. Active 4→14 includes ~4.04GB resumable checkpoint plus ~1.35GB phase-final checkpoints.
- `/home/ubuntu/onetriangle-qwen-generalization-20261004`: **18G**, server/runtime work, trained weights and results.
- `/home/ubuntu/onetriangle-inference-endpoint-20261007`: **8.7G**, live endpoint project and run artifacts.
- `.cache`: **5.7G**, plus small historical DeepSeek campaign/source folders.

Storage ownership and backup completeness were not proven. Preserve active campaign checkpoints, mapper weights and unique experiment results pending a backup manifest. Seven GPUs hold ready serving instances; one is actively evaluating a research campaign. Nothing was stopped or deleted.

Evidence files: `deepseek_host.json`, `deepseek-details.json`, `deepseek-models-restart.json`, `deepseek-endpoint-routing.json`.
