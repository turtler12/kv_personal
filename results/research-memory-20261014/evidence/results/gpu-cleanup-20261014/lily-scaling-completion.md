# Cleanup verification: lily and scaling up

Completed authorized cleanup of both assigned hosts. Deepseek_host was not accessed or modified during this cleanup task. All previous local experiment/audit results retained.

## lily
- Completed 2026-10-14T19:53:23.224012+00:00.
- Reclaimed 1349.86 GiB (1,449,406,464,000 bytes); disk used 24.72 GiB, available 5.306 TiB.
- All 55 explicit allowlisted paths absent. No deletion errors.
- Two GPU samples separated by 10 seconds: all GPUs 0 MiB and 0% utilization, no compute processes.
- SSH, provider Jupyter, Cloudflare and NVIDIA persistence services active. No experiment process, user cron or user timer remains. No Docker containers/images existed before cleanup.
- Remaining home entries: .config, .ipython, .profile, .bashrc, .jupyter, .ssh, .bash_logout, .sudo_as_admin_successful, .local. `.local` retains provider pipx Jupyter; user site-packages was empty. `/opt` contains provider/NVIDIA/networking components; root cache absent.
- Preserved baseline system tmp/socket/log directories. Scaling-up also retains root-owned `/tmp/data.mdb` and `/tmp/lock.mdb` (8 KiB each; unproven experiment ownership).

## scaling-up
- Completed 2026-10-14T19:53:33.417833+00:00.
- Reclaimed 163.03 GiB (175,049,486,336 bytes); disk used 24.68 GiB, available 5.654 TiB.
- All 13 explicit allowlisted paths absent. No deletion errors.
- Two GPU samples separated by 10 seconds: all GPUs 0 MiB and 0% utilization, no compute processes.
- SSH, provider Jupyter, Cloudflare and NVIDIA persistence services active. No experiment process, user cron or user timer remains. No Docker containers/images existed before cleanup.
- Remaining home entries: .config, .ipython, .profile, .bashrc, .jupyter, .ssh, .bash_logout, .sudo_as_admin_successful, .local. `.local` retains provider pipx Jupyter; user site-packages was empty. `/opt` contains provider/NVIDIA/networking components; root cache absent.
- Preserved baseline system tmp/socket/log directories. Scaling-up also retains root-owned `/tmp/data.mdb` and `/tmp/lock.mdb` (8 KiB each; unproven experiment ownership).

## Shared data
- Lily NFS safely unmounted and home symlink removed. Only its exact `/etc/fstab` entry was commented out; original line stored locally in `lily-fstab-before.json`. `systemctl daemon-reload` succeeded.
- External NFS data was not deleted. Last read-only top-level inventory showed `.vast` only. Provider infrastructure retained.
- No reboot and no approval-review rejection occurred.
- Evidence: per-host before/allowlist/execution/receipt files and lily fstab receipt in this directory.
