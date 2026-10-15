# audio_qwen — 192.222.52.111

Read-only live audit: 2026-10-14 19:21–19:23 UTC (12:21–12:23 PDT). No remote changes.

## GPU / active work

- GPU 0 H100: 40,645 / 81,559 MiB used (39.7 GiB), 0% utilization at both samples. Ultravox 70B NF4 source resident.
- GPU 1 H100: 18,481 / 81,559 MiB used (18.0 GiB), 0% utilization at both samples. Ultravox 8B BF16 target, transfer mapper and residual resident.
- One PID spans both: 68068, `/home/ubuntu/ultravox-live-venv/bin/python /home/ubuntu/ultravox_campaign/serve_live_comparison.py --port 8000 --local-files-only`, started Sep 8 18:24 UTC.
- This is the persistent OneTriangle live audio demo (native 8B / 70B→8B transfer / native 70B NF4), not a running training/evaluation experiment. Loopback API port 8000; cloudflared also running. Last 20 visible journal entries are health requests, ending Oct 12 00:43:07 UTC; this limited sample does not prove no historical user traffic.
- `onetriangle-live-audio.service` enabled, Restart=on-failure (10s), zero restarts recorded. Killing just the Python process can cause it to come back; reboot launches the enabled service. Existing host preservation notes identify this demo as protected unless explicitly retired.
- No other compute PID, active experiment, tmux session, Docker container (verified with read-only sudo), or ubuntu crontab. No experiment ETA: service waits for requests.

## Stored on disk

Root: 5.4T total, 3.1T used, 2.4T available (57%). Sizes below use `du -h` binary units.

- `/home/ubuntu/model-mesh-20260926` — 2.7T: OLMo/Phi→Granite capture/training/evaluation artifacts. Largest: `olmo-granite-coverage-extension-v1` 813G (812G capture); `olmo-granite-route-v1` 807G (804G capture); `phi-granite-pure-kl-coverage-v1-preflight-retry-v2` 653G; `phi-granite-natural-pilot-v1` 159G. Additional 13–28G trained/evaluated run directories.
- Model-mesh model cache — 36G: Phi-3.5-mini-instruct 7.2G, OLMo-2-1124-7B-Instruct 14G, Granite-3.3-8B-Instruct 16G.
- `/home/ubuntu/cross-family-scale-20261001` — 203G: Qwen3-14B/32B cache 89G, 32B recovery runs 60G, campaign-v2 44G, 14B pilots ~5.3G each.
- `/home/ubuntu/.cache/huggingface/hub` — 166G: Llama-3.3-70B-Instruct BF16 132G, Meta-Llama-3.1-8B-Instruct 30G, Ultravox 8B/70B components 1.3G/1.4G, Whisper-large-v3-turbo 1.6G, LongBench-v2 444M. These include model assets required by the live demo.
- `/home/ubuntu/kv-runs/llama-8b-to-70b` — 12G, including LongBench, RULER, HELMET long-QA outputs/artifacts.
- `/home/ubuntu/ultravox_campaign` — 645M: selected NF4 mapper, 70B→8B residual checkpoint (`overnight-audio-20260831/70b-8b-kl-anchor020-scale015/checkpoint.pt`), patched model configs and service script; live environment 686M.
- Other sparse/speed campaign outputs are tens of MB each.
- Shared `/lambda/nfs/kv-transfer` (symlinked from home `kv-transfer`) — 95G: 47G Hugging Face datasets, 42G hub cache, 7.1G Qwen3-0.6B→1.7B Aug 9 artifacts. Shared storage is separate from the 3.1T root usage.

## Cleanup decision context

GPUs are idle but occupied by the audio demo; stopping it later would interrupt the demo and release ~57.7 GiB total device allocation across both GPUs. Historical artifacts dominate storage, not the resident service. Backup/local-copy completeness was not checked; preserve checkpoints/results until deciding what to archive. Evidence: `audio_qwen.json`, `audio_qwen-details.json`, `audio_qwen-extra.txt`.
