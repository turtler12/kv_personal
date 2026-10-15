# GPU inventory — October 14, 2026

Observed 19:21–19:25 UTC / 12:21–12:25 PDT. Read-only audit; no remote processes, services, files, automation settings, or GPU configuration changed.

## Current allocation

31 physical GPUs across eight hosts: **1 running an experiment (evaluation phase), 9 holding serving models, 21 with no compute process**. This is a snapshot, not a capacity allocation test or a promise that future jobs will not start.

- **deepseek_host (8 H100):** GPU3 active Qwen3-4B→14B evaluation; GPUs0–2/4–6 Qwen8B/32B serving; GPU7 Qwen32B baseline serving.
- **experiments (2 H100):** empty; full-sized MIG instances enabled.
- **general_instinct_wan_ltx_lingbot (1 GH200):** no compute process; reported memory consumption is OS file cache. CPU video API remains.
- **audio_qwen (2 H100):** live Ultravox audio serving models resident, idle at sampling.
- **lily (2 H100):** empty; latest Qwen–Ministral diagnostic finished today.
- **scaling up (8 A100):** empty; past Llama8B→Qwen72B long-context training stored.
- **exp_2 (4 H100):** empty; completed Llama8B→Qwen72B benchmark stored.
- **Unnamed (4 H100):** empty; no project/model files found in checked standard locations; restricted inspection.

## Items that can launch or relaunch work

The dense-latent campaign on deepseek_host is active and plans more model pairs after the current evaluation. The audio demo is enabled with restart-on-failure. GH200 video services and deepseek gateway/frontend/tunnel services also have restart policies.

Local automation **Iterate Qwen to Ministral long-context KV transfer** is ACTIVE every 15 minutes. Its saved prompt refers to historical deepseek-host resources, while recent experiment work is on lily; it may launch more work. **Finish Llama-to-Qwen 72B GPU scaling**, **Continue four-model cache communication**, and **Deliver OneTriangle morning result** are PAUSED. These settings were inspected only; nothing was changed. External schedulers were not exhaustively inventoried.

## Storage interpretation

Disk storage is host-level; models consume GPU memory only while a process holds them. Clearing old disk artifacts does not release memory held by a live service. No host is close to full. Sizes below are rounded binary du/df output; nested directory figures and shared mounts must not be added as independent unique storage. Most large research directories contain captures and trained checkpoints, not just re-downloadable base weights.

Report and prediction hashes on exp_2 match local copies. This is not a full backup: uniqueness and backup completeness of heavy checkpoints/captures on these hosts remain unverified.

## Inspection limit

Automatic approval review rejected the unnamed host's initial broad metadata audit because the SSH identity was first-use and the collection scope was broad. Approved narrower GPU and standard-storage checks succeeded. Its CPU jobs, containers, launch queues and nonstandard storage remain unverified. Docker inventory on experiments and exp_2 was permission-denied; no access-changing operation was attempted.

## Evidence

The following host reports are assembled below. Raw JSON and bounded directory-size inventories are saved alongside this file. No cleanup is proposed as already approved; this report is for the user's next decision.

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


---

# experiments — 68.209.74.213

Read-only snapshot October 14, 2026, 19:21–19:27 UTC. No remote changes.

## GPU and processes

Both H100 80GB GPUs have no compute process, approximately 1 MiB memory use. MIG is enabled with one full-sized `7g.80gb` instance per physical GPU; physical utilization reports N/A. No running GPU training or evaluation found.

A stale CPU-only shell watcher, PID 291809, has been waiting since August 31 for a speculative-benchmark process pattern. Its own command contains that pattern, so self-matching is a possible explanation; this was not modified or tested. Its later commands only print benchmark summaries. Standard Jupyter, monitoring and cloudflared remain. No tmux or ubuntu cron. Docker inspection was permission-denied, so containers were not exhaustively inventoried.

## Disk

Root: 5.4T total, 1.2T used, 4.2T free. Human-readable `du` sizes below use binary units and are rounded. Hard-linked files may be attributed differently between separate invocations; do not sum all listings as exact unique bytes.

- `/home/ubuntu/.cache`: 515G, including 424G Hugging Face hub models/datasets.
- `/home/ubuntu/models`: 74G — Llama-3.3-70B-Instruct-FP8-dynamic 68G; Meta-Llama-3.1-8B-Instruct-AWQ-INT4 5.4G.
- `/home/ubuntu/kv-domain-ablation-20261006`: 176G — 102G captures, 68G trained runs/checkpoints, 6.9G environment.
- `/home/ubuntu/ultravox_campaign`: 147G — audio teacher captures, trained mappers, residual sweeps, evaluation output, patched model components and runtime. Includes 34G overnight-audio experiments, 25G 70B OpenBookQA capture, 9.3G freeform experiments and 7.4G ridge arms.
- `/home/ubuntu/kv_cache`: ~108–116G depending on hard-link attribution across the larger scan. 86G results (85G speculative-transfer experiments), 21G artifacts/mappers, plus environments. Qwen8B↔32B, target-KV proposers, FP8 transfer and historical benchmark code/results retained.
- `/home/ubuntu/kv-paper-replication-20261008`: 13G — 5.3G KVLingo runs/checkpoints, 7.1G runtime, data and scripts.
- Separate shared `/lambda/nfs/experiments`: filesystem reports 92G used. Not inventoried recursively; not included in root totals.

## Model cache inventory

Largest hub directories: Llama-3.3-70B BF16 132G; Qwen3-32B 62G; Gemma3-27B BF16 52G; Meta-Llama3.1-8B 30G; Qwen3-14B 28G; Qwen3-32B AWQ 19G; Qwen3-14B FP8 16G; Qwen3-8B 16G; Qwen3-8B FP8 8.9G; Qwen3-4B 7.6G; Qwen3-1.7B 3.8G; Llama3.2-1B 2.4G; Qwen3-8B DFlash 2.0G; Qwen3-0.6B 1.5G. Ultravox 0.5 Llama1B/8B/70B and 0.6 Qwen32B/Gemma27B components are roughly 1.3–1.4G each; base weights are separate. FineWeb-Edu 27G and Nemotron instruction data 15G also cached.

Backups of heavy captures and trained checkpoints were not verified. Evidence: experiments.json and experiments-storage.txt.


---

# general_instinct_wan_ltx_lingbot — 192.222.58.253

Read-only live audit: 2026-10-14 19:21–19:22 UTC (12:21–12:22 PDT). No remote changes.

## GPU / active work

- GPU 0: GH200, 97,871 MiB total, 36,205 MiB reported used, 0% utilization at both samples. No compute PID.
- NUMA node 1 accounts for 37,072,960 kB used, 37,072,640 kB file pages, 0 anonymous pages. The apparent GPU memory use is effectively OS file cache, not a resident inference model. Reclaimability is inferred, not allocation-tested.
- No active training/evaluation experiment or tmux session; no Docker containers; no ubuntu crontab. System timers are ordinary maintenance.
- CPU API still active: PID 26538, `/usr/bin/python3 -m video_worker.server`, cwd `/home/ubuntu/inference`, started Aug 28. `video-worker.service` enabled, Restart=on-failure (5s). Latest bounded logs: model-list GET on Oct 13 22:49:44 UTC; prior successful LingBot prediction Sep 28.
- `lingbot-libero.service` failed since Oct 3 06:09:41 UTC (torch elastic received SIGTERM); no live PID. Unit remains enabled and declares Restart=on-failure. Reboot/service restart may try to launch it.

## Stored on disk

Root disk: 3.9T total, 1.8T used, 2.2T available (46%). Sizes below use `du -h` binary units.

- `/home/ubuntu/model-mesh-20260926` — 1.6T: four-model communication experiment captures, trained adapters, evaluations, code snapshots, logs and retries. Largest subtrees: `natural-pure-kl-coverage-v1-publication-retry-v2` 699G; `natural-scale-pilot-v1` 239G; `qwen-granite-matched-fresh-coverage-v1` 118G; `qwen-granite-coverage-960-v1` 116G; objective-ablation pilot 67G; Qwen–Granite coverage extension 66G; natural coverage pilot 63G.
- Its `models` directory — 56G: OLMo-2-1124-7B-Instruct 14G, Phi-3.5-mini-instruct 7.2G, Granite-3.3-8B-Instruct 16G, StableLM-2-Zephyr-1.6B 12G, Qwen3-4B-Instruct-2507 7.6G.
- `/home/ubuntu/inference` — 67G, including 65G models: Wan2.2-TI2V-5B 32G, robbyant-lingbot-va-base 23G, lingbot_va_base 9.5G. Also Wan/LTX/LingBot source, environments, and 22M outputs. These support the remaining API services.
- `/home/ubuntu/cross-family-speed-20261002` — 43G, mostly Llama-3.1-8B-Instruct 15G + Qwen3-14B 28G; small receiver compile/eager results.
- `/home/ubuntu/cross-family-kv-20260925` — 30G, Qwen3-14B 28G + TinyLlama-1.1B-Chat 2.1G.
- `/home/ubuntu/subprompt-routing` — 16G, Qwen3-4B Thinking/Instruct-2507 (7.6G each).
- Shared `/lambda/nfs/general-instinct` mount is present; filesystem reports 0 used. No full content inventory was performed there.

## Cleanup decision context

GPU has no experiment to stop. Disk storage is dominated by historical research artifacts. Backup/local-copy completeness was not checked; do not assume large captures or checkpoints are disposable. Service units remain enabled. Evidence: `gh200.json`, `gh200-details.json`.


---

# audio_qwen — 192.222.52.111

Read-only live audit: 2026-10-14 19:21–19:23 UTC (12:21–12:23 PDT). No remote changes.

## GPU / active work

- GPU 0 H100: 40,645 / 81,559 MiB used (39.7 GiB), 0% utilization at both samples. Ultravox 70B NF4 source resident.
- GPU 1 H100: 18,481 / 81,559 MiB used (18.0 GiB), 0% utilization at both samples. Ultravox 8B BF16 target, transfer mapper and residual resident.
- One PID spans both: 68068, `/home/ubuntu/ultravox-live-venv/bin/python /home/ubuntu/ultravox_campaign/serve_live_comparison.py --port 8000 --local-files-only`, started Sep 8 18:24 UTC.
- This is the persistent OneTriangle live audio demo (native 8B / 70B→8B transfer / native 70B NF4), not a running training/evaluation experiment. Loopback API port 8000; cloudflared also running. Last 20 visible journal entries are health requests, ending Oct 12 00:43:07 UTC; this limited sample does not prove no historical user traffic.
- `onetriangle-live-audio.service` enabled, Restart=on-failure (10s), zero restarts recorded. Killing just the Python process can cause it to come back; reboot launches the enabled service. Existing host preservation notes identify this demo as protected unless explicitly retired.
- No other compute PID, active experiment, tmux session, Docker container (verified with read-only sudo), or ubuntu crontab. No experiment ETA: service waits for requests.

## Stored on disk

Root: 5.4T total, 3.1T used, 2.4T available (57%). Sizes below use `du -h` binary units.

- `/home/ubuntu/model-mesh-20260926` — 2.7T: OLMo/Phi→Granite capture/training/evaluation artifacts. Largest: `olmo-granite-coverage-extension-v1` 813G (812G capture); `olmo-granite-route-v1` 807G (804G capture); `phi-granite-pure-kl-coverage-v1-preflight-retry-v2` 653G; `phi-granite-natural-pilot-v1` 159G. Additional 13–28G trained/evaluated run directories.
- Model-mesh model cache — 36G: Phi-3.5-mini-instruct 7.2G, OLMo-2-1124-7B-Instruct 14G, Granite-3.3-8B-Instruct 16G.
- `/home/ubuntu/cross-family-scale-20261001` — 203G: Qwen3-14B/32B cache 89G, 32B recovery runs 60G, campaign-v2 44G, 14B pilots ~5.3G each.
- `/home/ubuntu/.cache/huggingface/hub` — 166G: Llama-3.3-70B-Instruct BF16 132G, Meta-Llama-3.1-8B-Instruct 30G, Ultravox 8B/70B components 1.3G/1.4G, Whisper-large-v3-turbo 1.6G, LongBench-v2 444M. These include model assets required by the live demo.
- `/home/ubuntu/kv-runs/llama-8b-to-70b` — 12G, including LongBench, RULER, HELMET long-QA outputs/artifacts.
- `/home/ubuntu/ultravox_campaign` — 645M: selected NF4 mapper, 70B→8B residual checkpoint (`overnight-audio-20260831/70b-8b-kl-anchor020-scale015/checkpoint.pt`), patched model configs and service script; live environment 686M.
- Other sparse/speed campaign outputs are tens of MB each.
- Shared `/lambda/nfs/kv-transfer` (symlinked from home `kv-transfer`) — 95G: 47G Hugging Face datasets, 42G hub cache, 7.1G Qwen3-0.6B→1.7B Aug 9 artifacts. Shared storage is separate from the 3.1T root usage.

## Cleanup decision context

GPUs are idle but occupied by the audio demo; stopping it later would interrupt the demo and release ~57.7 GiB total device allocation across both GPUs. Historical artifacts dominate storage, not the resident service. Backup/local-copy completeness was not checked; preserve checkpoints/results until deciding what to archive. Evidence: `audio_qwen.json`, `audio_qwen-details.json`, `audio_qwen-extra.txt`.


---

# Read-only audit: lily and scaling up

Observed 2026-10-14 19:21–19:24 UTC (12:21–12:24 PDT). No remote files, processes, services or containers were changed.

## lily — 68.209.73.165 — 2×H100 80GB

- GPU 0 and GPU 1 each: 0% utilization, 0 MiB / 81,559 MiB, no GPU compute process. Confirmed twice.
- No active experiment Python process or supervisor in process listing. No tmux server, ubuntu crontab, user timers, or Docker containers. Standard Jupyter/monitoring/cloudflared services remain. Podman API service exists; no experiment process observed.
- Most recent GPU run: Qwen→Ministral alignment-collision diagnostic, completed 2026-10-14 18:46:35 UTC, return code 0. Independent CPU audit completed 18:51:54 UTC. Both status files say `scientific_success: false`; completed execution does not mean research success. Neither PID is active.
- Disk: 5.4T root total, 1.4T used, 4.0T available (26%). Home ~1.4T.
- `/home/ubuntu/kv-paper-replication-20261008`: **980G**, including **967G** in `runs/heterofold-paper-v001/captures` (saved activation/KV captures), ~5G later HeteroFold experiment outputs/checkpoints, ~7.3G main Python runtime, data/other runtimes. Old `heterofold-fa2-latency-v001` queue status is **failed, exit 1**, not waiting or active.
- `/home/ubuntu/kv-domain-ablation-20261006`: **176G** = **102G captures**, **68G runs/checkpoints**, **6.9G environment**. Pilot screen reports complete, four commands finished Oct 6. Individual checkpoints ~6.75GB.
- `/home/ubuntu/qwen-ministral-long-context-20261007`: **51G**, with **47G runs** (trained mapper checkpoints, diagnostic results), natural-question eligibility/input exports, and source/deployment versions. Latest modified records are today's completed alignment-collision run/audit. Joint256 mapper checkpoints are ~1.09GB each.
- `/home/ubuntu/kv-transfer-iteration-20261011`: 6.7M logs/reports/source/data, last logged Oct 11.
- `/home/ubuntu/.cache`: **143G**, Hugging Face hub ~142G. Qwen3-32B 62G, Qwen3-8B 16G, Qwen3-1.7B 3.8G, Qwen3-0.6B 1.5G, shared `hub/blobs` 60G. Qwen3-4B and Ministral-3-14B snapshot directories also present; their tiny own-directory sizes are not model-size estimates (shared blob layout).
- Mounted `/lambda/nfs/lily`: top-level inventory contains only `.vast`; no experiment directories observed. The provider's 4.8P capacity line is not a useful measurement of allocated user storage.

## scaling up — 82.70.210.241 — 8×A100 40GB

- GPUs **0,1,2,3,4,5,6,7** each: **0% utilization, 0 MiB / 40,960 MiB**, no GPU process. Confirmed twice.
- No active experiment/supervisor, tmux, ubuntu cron, user timer, or Docker container. Standard Jupyter and monitoring services remain. Stored folders with `supervisor` or `pending-training-controller` names are historical files, not proof of running work.
- Last experiment: Llama-3.1-8B-Instruct → Qwen2.5-72B-Instruct long-context mapper training. Latest 65,536-token run log says **status complete, 8 updates**; finished Oct 12 09:43:51 UTC. Stored train runs cover 8,192, 16,384, 32,768, 49,152 and 65,536-token budgets. No current progress because no worker is active.
- Disk: **5.7T total, 188G used, 5.5T available (4%)**.
- `/home/ubuntu/cross-family-long-context-training-20261009`: **163G** total. Models **151G**: NousResearch Meta-Llama-3.1-8B-Instruct **15G**, Qwen2.5-72B-Instruct **136G**.
- Remaining main contents: `mapper-training-v5` **5.3G** (smoke and full training checkpoints; update files ~126MB), `selected-parent-v1` **2.7G** (step-00512.pt), `preparation-v3` and `preparation-v4` **1.8G each**, three runtimes ~1.1G combined, qualification/capacity diagnostics, source and supervisor logs.

## Preservation / scope limits

Local repository has reports, launch/status records and source for these campaigns. A filename search of repository-visible result files did not find the heavy `step-00512.pt`, `update-00008.pt`, `heterofold-folded.pt` or domain-ablation checkpoints. This is **not a full backup verification**, and ignored files/other machines/cloud backups were not checked. Treat trained checkpoints and captured data as potentially remote-only until a manifest/hash backup check proves otherwise. Re-downloadable base-model caches are separate from trained experiment artifacts.

This is a current-process/storage snapshot, not a guarantee that another thread or external automation will not start a future job. No cleanup was performed.

Evidence: `lily.json`, `lily-details.json`, `lily-statuses.json`, `scaling-up.json`, `scaling-up-details.json`, `scaling-up-statuses.json` in this directory.


---

# exp_2 — 192.222.53.65

Observed live 2026-10-14 19:21:43–19:22:25 UTC. Read-only audit; no cleanup or experiment changes.

- GPUs 0, 1, 2, 3: H100 80GB, each 0 MiB/81559 MiB and 0% utilization; no GPU compute process. MIG disabled.
- No active experiment Python worker, tmux session or ubuntu crontab found. Running Jupyter Lab, monitoring and normal provider/system services remain. No experiment timer identified among listed system timers. Docker container inspection permission denied; external schedulers/user-systemd timers were not exhaustively inspected.
- Root filesystem: 11T, 179G used, approximately 11T available. Home approximately 155G.
- `/home/ubuntu/kv-public-benchmarks-20261012`: 154G total. Model cache: Qwen2.5-72B-Instruct 136G, NousResearch Meta-Llama-3.1-8B-Instruct 15G. `mapper.pt`: 2,814,780,726 bytes. Datasets: 553M (LongBench 109M, LongBench-v2 444M). Runtime 240M. Prepared cases, predictions, reports, source packages and logs retained.
- Last experiment: frozen Llama3.1-8B → Qwen2.5-72B public-QA pilot. Live exit record is success, completed 2026-10-12 01:03:45 UTC. Prior recorded summary reports 270/270 arms over 90 cases, plus later CPU preparation timing. GPU benchmark is finished, not paused.
- `/home/ubuntu/kv-transfer` is a symlink to shared `/lambda/nfs/kv-transfer`; reported filesystem usage 95G. Shared storage must not be treated as instance-private scratch.
- Live SHA256 hashes of `evaluation-v2/report.json` and `predictions.jsonl` match local `results/public-benchmarks-20261012/evidence/evaluation-v2/` exactly. This proves local copies of these two important results, not a complete backup. Mapper backup location/uniqueness has not been established by this audit.
- SSH key matched existing prior-audit trusted key: ED25519 SHA256:qAoJbTfhF3vj1AL+zV7jIv6vyrZFy0WZyHT4pnbGTC0.

Evidence: exp_2.json, exp_2-storage.txt, exp_2-artifacts.txt; historical results/gpu-audit-20261013/extra-hosts-summary.json.


---

# Unnamed “Enter name” — 192.222.53.87

Observed live 2026-10-14 approximately 19:22 UTC; disk/host observation at 19:22:28 UTC. Read-only, restricted audit; no cleanup or experiment changes.

- GPUs 0, 1, 2, 3: H100 80GB, each 0 MiB/81559 MiB and 0% utilization. No GPU compute process.
- Hostname: `192-222-53-87`.
- Root filesystem: 11T, 25G used, approximately 11T available (1% used).
- No nonhidden directory directly under `/home/ubuntu`; standard model paths `/home/ubuntu/.cache/huggingface/hub`, `/home/ubuntu/models`, `/models`, `/data` returned no data. `/mnt` is 4K. No experiment/model storage found in these bounded locations. This is not an exhaustive whole-filesystem inventory.
- No past experiment for this IP located in the repository. Appears unused for experiments from the checked evidence, but CPU processes, containers, cron and other restart/queue mechanisms were not audited.
- Initial strict-key connection blocked because no known host key existed. Broad first-use collector was rejected by automatic approval review (unverified identity + broad metadata collection). A safer GPU-only command and bounded model-directory/disk checks were subsequently approved, using the exact screenshot IP. The broad rejected collector was not re-run.
- ED25519 key observed on first use: SHA256:fSNoDQI3OIgjnUlxSjQbTkxU8YwGM3nTe/t7/zZrKIQ. Key saved only in task temporary file `/private/tmp/gpu-audit-20261014-known-hosts`; identity has not been independently verified through the provider.

Evidence: unnamed-gpu.txt, unnamed-storage.txt. The empty unnamed.json is from the failed initial strict-host attempt and contains no inventory.
