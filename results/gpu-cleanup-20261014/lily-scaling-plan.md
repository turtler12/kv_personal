# Authorized cleanup: lily and scaling up only

Scope received from leader: user explicitly authorized full cleanup of these two machines, retaining OS, GPU drivers/CUDA, SSH, provider network/monitoring/Jupyter and essential shell configuration. No access or change to deepseek_host is part of this task. Local prior results remain untouched. No backup requested.

1. Recheck hostname, GPU/process state, mounts and narrowly scoped storage locations.
2. Delete explicit allowlisted local experiment directories and model/build caches with one-filesystem protection. Never traverse links or external/shared filesystems.
3. Stop/remove any identified experiment-specific workers/services/timers before deletion. Preserve provider infrastructure.
4. Detach lily shared experiment NFS safely and remove only the home symlink; do not modify data on external storage.
5. Inspect tmp/opt/root caches and Docker metadata; remove only identified experiment artifacts. Retain provider pipx Jupyter runtime.
6. Verify GPU process state twice, disappearance of allowlisted paths, reclaimed disk, and remaining home dirs. Save remote stdout locally as receipts.

Initial explicit candidates (to verify before execution):
- lily: /home/ubuntu/kv-transfer-iteration-20261011, /home/ubuntu/qwen-ministral-long-context-20261007, /home/ubuntu/kv-domain-ablation-20261006, /home/ubuntu/kv-paper-replication-20261008, /home/ubuntu/.cache, /home/ubuntu/.pytest_cache; /home/ubuntu/lily symlink only.
- scaling up: /home/ubuntu/cross-family-long-context-training-20261009, /home/ubuntu/.cache.
