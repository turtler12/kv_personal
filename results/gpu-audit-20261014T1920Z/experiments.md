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
