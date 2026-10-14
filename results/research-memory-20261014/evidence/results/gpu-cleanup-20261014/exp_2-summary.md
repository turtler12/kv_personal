# exp_2: cleanup verified

Completed 2026-10-14T19:53:12.461258+00:00; fresh inventory ended 2026-10-14T19:53:40.324129+00:00.

All four H100 80GB GPUs at 0 MiB and 0% utilization in two cleanup samples and subsequent inventory. No GPU compute process. No experiment workers found; no tmux or ubuntu cron. Root cron and Docker containers/images were empty in precheck. No experiment systemd units found. SSH, NVIDIA persistence, Jupyter, cloudflared and monitoring services remain active.

Removed the 154G public benchmark project including 151G model weights, mapper, results, data and project runtime; removed identified Hugging Face/pip/plot/font/compile caches and exact stale experiment locks/temp module directory. Every explicit removal path verified absent. Root usage decreased from 179G to 25G; home decreased from 155G to 257M provider Jupyter/runtime and configuration.

Shared `/lambda/nfs/kv-transfer` unmounted, home symlink unlinked, and only the matching shared virtiofs fstab line commented to prevent reboot remount. External volume contents were preserved, not deleted. Original entry recorded in JSON receipt. OS, drivers, CUDA, shell configuration, SSH keys and provider services retained. No cleanup action rejected and no blocker remains for these two scoped hosts.

Evidence: exp_2-plan.json, exp_2-receipt.json, exp_2-before.json, exp_2-extra-before.json, exp_2-after.json.
