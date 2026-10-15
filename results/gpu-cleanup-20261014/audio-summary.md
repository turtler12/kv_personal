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
