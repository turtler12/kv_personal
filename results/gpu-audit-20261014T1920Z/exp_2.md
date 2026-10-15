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
