# experiments cleanup completed

Host: 68.209.74.213, 2 H100. Verified 2026-10-14T19:54:48Z.

Removed 255 explicitly allowlisted paths: all local research projects, model weights, captures, trained checkpoints, evaluation results, experiment environments, user research Python packages, compiler/model caches, old Ultravox temporary wrappers, and custom model-serving configuration. Removed unused vLLM Docker image. Stopped the verified stale benchmark watcher and removed six model/audio gateway/service units. No listed deletion paths remain.

Restored provider cloudflared routing directly to Jupyter7000 before removing custom model gateway7001. SSH, Jupyter, Cloudflare and NVIDIA services are active; Jupyter HTTP returned200. Both GPU samples10seconds apart show0MiB,0%utilization,no compute processes. Empty MIG instances removed and MIG disabled on both GPUs.

Root disk used: 1,251,268,243,456 → 28,261,154,816 bytes. Reclaimed 1.112TiB. Root free5.304TiB, usageapproximately26.3GiB (dfrounded27G). Home426MiB of provider/tooling/config remains; /tmp2MiB of generic OS/runtime scraps.

Shared /lambda/nfs/experiments was unmounted, its home symlink removed, and exact fstab entry commented. Original external92G volume data was NOT erased. No experiment shared mount remains or will automatically remount fromfstab. Local audit records retained. deepseek_host was not contacted/changed duringcleanup.

Evidence: experiments-cleanup-manifest.json, experiments-before.json, experiments-cleanup-execution.jsonl, experiments-after.json.
