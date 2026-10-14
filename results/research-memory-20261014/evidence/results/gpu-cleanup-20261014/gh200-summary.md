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
