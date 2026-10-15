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
