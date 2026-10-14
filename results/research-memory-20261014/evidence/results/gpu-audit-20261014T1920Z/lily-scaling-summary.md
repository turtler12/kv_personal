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
