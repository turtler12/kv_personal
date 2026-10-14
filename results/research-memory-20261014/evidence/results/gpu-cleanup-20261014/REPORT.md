# Seven-host cleanup completed — October 14, 2026

The user's seven selected hosts have been cleared of identified local experiment projects, model weights, captures, checkpoints, datasets, results, caches, custom serving processes and launchers. All23 GPUs have no compute process in repeated post-cleanup checks. No access or changes were made to deepseek_host209.20.157.40 during this cleanup.

- experiments68.209.74.213: 2H100 idle;0MiB,0%; MIGdisabled. Root27G used /5.4T free.
- general_instinct_wan_ltx_lingbot192.222.58.253: GH200 idle; no compute,~20MiB systemmemory. Root26G used /3.9T free.
- audio_qwen192.222.52.111: 2H100 idle;0MiB,0%; audio demo removed. Root26G used /5.4T free.
- lily68.209.73.165: 2H100 idle;0MiB,0%. Root24.72GiB used /5.306TiB free.
- scaling up82.70.210.241: 8A100 idle;0MiB,0%. Root24.68GiB used /5.654TiB free.
- exp_2192.222.53.65: 4H100 idle;0MiB,0%. Root25G used /~11T free.
- unnamed192.222.53.87: 4H100 idle;0MiB,0%. Root25G used /~11T free. No local experiment data existed beforecleanup.

Sizes are rounded binary df/du units. Machines were cleaned in place, not OS-reimaged. OS, CUDA/NVIDIA drivers, SSHaccess, providerJupyter/networking/monitoring, baseline tooling/config and ordinary OS logs remain. These are ready for new experiment environments; the instances remain running.

## Shared storage and automatic launches

External shared storage data was preserved and detached from the cleaned hosts: /lambda/nfs/experiments, /lambda/nfs/general-instinct, /lambda/nfs/kv-transfer (audio,exp_2,unnamed), and /lambda/nfs/lily. Home symlinks removed; exactfstabentries commented to prevent rebootremount. Scalinghadno attachedexperimentmount. The shared provider volumes were not deleted and may still incur separate storagecharges.

The Qwen→Ministral recurring automation is PAUSED and the active task acknowledged no further remote launches. Other known research automations were already paused and remained so. The existing deepseek research campaign/serving workloads were left alone.

## Verification and receipts

Each host has before/after evidence, explicit deletion allowlists and execution receipts in this directory. Two spaced GPU checks confirmed no compute processes. Custom experiment services removed/inactive; providerSSH/Jupyter/NVIDIA services active. Rootexperiment JupyterHTTP200 verified. No cleanup approval rejections or unresolved cleanup blockers. Generic small OS/runtime artifacts may remain; no whole-disk secure erase was requested/performed.

# experiments cleanup completed

Host: 68.209.74.213, 2 H100. Verified 2026-10-14T19:54:48Z.

Removed 255 explicitly allowlisted paths: all local research projects, model weights, captures, trained checkpoints, evaluation results, experiment environments, user research Python packages, compiler/model caches, old Ultravox temporary wrappers, and custom model-serving configuration. Removed unused vLLM Docker image. Stopped the verified stale benchmark watcher and removed six model/audio gateway/service units. No listed deletion paths remain.

Restored provider cloudflared routing directly to Jupyter7000 before removing custom model gateway7001. SSH, Jupyter, Cloudflare and NVIDIA services are active; Jupyter HTTP returned200. Both GPU samples10seconds apart show0MiB,0%utilization,no compute processes. Empty MIG instances removed and MIG disabled on both GPUs.

Root disk used: 1,251,268,243,456 → 28,261,154,816 bytes. Reclaimed 1.112TiB. Root free5.304TiB, usageapproximately26.3GiB (dfrounded27G). Home426MiB of provider/tooling/config remains; /tmp2MiB of generic OS/runtime scraps.

Shared /lambda/nfs/experiments was unmounted, its home symlink removed, and exact fstab entry commented. Original external92G volume data was NOT erased. No experiment shared mount remains or will automatically remount fromfstab. Local audit records retained. deepseek_host was not contacted/changed duringcleanup.

Evidence: experiments-cleanup-manifest.json, experiments-before.json, experiments-cleanup-execution.jsonl, experiments-after.json.


---

# GH200 cleanup completed

Executed 2026-10-14 19:52 UTC; verified 19:53:22–19:53:27 UTC.

- Removed all 29 reviewed local experiment/model/cache/runtime/temp/service paths from `gh200-cleanup-plan.json`, including 1.6T model-mesh history, cross-family runs/models, Wan/LingBot inference stack and Qwen routing models.
- Video-worker and LingBot services stopped, disabled, removed; verification shows both not-found/inactive.
- GPU has no compute processes in two samples 5 seconds apart, 0% utilization, 22 then 20 MiB used. No driver reset or cache-dropping performed.
- Root filesystem now 26G used, 3.9T available (1%); previously 1.8T used.
- SSH, NVIDIA persistence, Jupyter and baseline provider cloudflared all active. Jupyter tunnel still routes localhost:7000.
- External `/lambda/nfs/general-instinct` volume unmounted; exact fstab entry commented; home symlink removed. External source `10.12.69.42:b4ee6ccc-ce5e-490c-b283-2c8a214cbd71` preserved untouched.
- Retained OS/driver/CUDA/provider tooling, SSH authorized keys, shell config, Jupyter installation/config, generic user Python packages, font cache and base Ubuntu Docker image; no Docker container.
- No unremoved allowlisted path. No experiment artifact identified in final bounded home/tmp inspection. `/opt` only baseline infrastructure; `/root/.cache` absent.

Evidence: `gh200-before.json`, `gh200-paths.json`, `gh200-cleanup-plan.json`, `gh200-cleanup-receipt.jsonl`, `gh200-after.json`. Reset-failed reported a missing already-removed video unit; final verified inactive/not-found confirms successful removal.


---

# audio_qwen cleanup completed

Executed 2026-10-14 19:52–19:53 UTC; verified 19:53:59–19:54:04 UTC.

- Removed all 45 reviewed experiment/model/cache/runtime/temp/service paths in `audio-cleanup-plan.json`: 2.7T model-mesh history, cross-family Qwen14B/32B campaigns, Llama8B/70B and Ultravox weights/cache, Ultravox mapper/residual checkpoints, live environment, benchmark dependencies/results and temporary model wrappers.
- Ultravox live audio service stopped, disabled and removed; final state not-found/inactive. No active experiment/serving process or Docker container remains.
- Both H100s show 0 MiB used and 0% utilization; no compute PID in two samples 5 seconds apart.
- Root filesystem now 26G used, 5.4T available (1%); previously 3.1T used.
- SSH, NVIDIA persistence, Jupyter and provider cloudflared active. Removed only localhost:8000 demo ingress and its backup config; localhost:7000 provider Jupyter route remains.
- External `/lambda/nfs/kv-transfer` volume unmounted; exact fstab entry commented; home symlink removed. External source `3311c0db-b932-4711-8877-19b45df72576` and its ~95G data preserved untouched (datasets/model hub and Qwen0.6B→1.7B artifacts).
- Retained OS/driver/CUDA/provider tooling, SSH authorized keys, shell config, Jupyter installation/config, generic user Python packages/CLIs, provider setup log and font cache. No custom unit or local model/experiment directory remains in bounded inspections. `/opt` only baseline infrastructure; `/root/.cache` absent.

Evidence: `audio-before.json`, `audio-paths.json`, `audio-cleanup-plan.json`, `audio-cleanup-receipt.jsonl`, `audio-after.json`. Reset-failed reported an already-removed unit; final verified inactive/not-found confirms successful removal.


---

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


---

# exp_2: cleanup verified

Completed 2026-10-14T19:53:12.461258+00:00; fresh inventory ended 2026-10-14T19:53:40.324129+00:00.

All four H100 80GB GPUs at 0 MiB and 0% utilization in two cleanup samples and subsequent inventory. No GPU compute process. No experiment workers found; no tmux or ubuntu cron. Root cron and Docker containers/images were empty in precheck. No experiment systemd units found. SSH, NVIDIA persistence, Jupyter, cloudflared and monitoring services remain active.

Removed the 154G public benchmark project including 151G model weights, mapper, results, data and project runtime; removed identified Hugging Face/pip/plot/font/compile caches and exact stale experiment locks/temp module directory. Every explicit removal path verified absent. Root usage decreased from 179G to 25G; home decreased from 155G to 257M provider Jupyter/runtime and configuration.

Shared `/lambda/nfs/kv-transfer` unmounted, home symlink unlinked, and only the matching shared virtiofs fstab line commented to prevent reboot remount. External volume contents were preserved, not deleted. Original entry recorded in JSON receipt. OS, drivers, CUDA, shell configuration, SSH keys and provider services retained. No cleanup action rejected and no blocker remains for these two scoped hosts.

Evidence: exp_2-plan.json, exp_2-receipt.json, exp_2-before.json, exp_2-extra-before.json, exp_2-after.json.


---

# unnamed: cleanup verified

Completed 2026-10-14T19:52:59.123524+00:00; fresh inventory ended 2026-10-14T19:53:29.128853+00:00.

All four H100 80GB GPUs at 0 MiB and 0% utilization in two cleanup samples and subsequent inventory. No GPU compute process. No experiment workers found; no tmux or ubuntu cron. Root cron and Docker containers/images were empty in precheck. No experiment systemd units found. SSH, NVIDIA persistence, Jupyter, cloudflared and monitoring services remain active.

No local experiment project/model/runtime was present. Home remains 257M provider Jupyter/runtime and configuration; root remains 25G.

Shared `/lambda/nfs/kv-transfer` unmounted, home symlink unlinked, and only the matching shared virtiofs fstab line commented to prevent reboot remount. External volume contents were preserved, not deleted. Original entry recorded in JSON receipt. OS, drivers, CUDA, shell configuration, SSH keys and provider services retained. No cleanup action rejected and no blocker remains for these two scoped hosts.

Evidence: unnamed-plan.json, unnamed-receipt.json, unnamed-before.json, unnamed-extra-before.json, unnamed-after.json.
