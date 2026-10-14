# GH200 and audio_qwen live audit

Read-only observations on 2026-10-13, approximately 21:43–21:45 UTC.
No remote processes, services, files, or configurations changed.

## audio_qwen — 192.222.52.111

- GPU 0 H100: 40,645 MiB used, 40,435 MiB free, 0% utilization.
- GPU 1 H100: 18,481 MiB used, 62,599 MiB free, 0% utilization.
- Sole compute PID 68068 spans both devices. Started September 8 at 18:24:18 UTC; elapsed approximately 35 days, 3 hours.
- Command: `/home/ubuntu/ultravox-live-venv/bin/python /home/ubuntu/ultravox_campaign/serve_live_comparison.py --port 8000 --local-files-only`.
- Working directory `/home/ubuntu/ultravox_campaign`; systemd unit `onetriangle-live-audio.service`; logs in journal. Loopback listener port 8000.
- Purpose: persistent OneTriangle live audio demo comparing native Ultravox 8B, 70B-to-8B cache transfer, and native Ultravox 70B. Source 70B is NF4 on GPU 0; target 8B BF16 on GPU 1. Selected NF4 mapper and learned residual checkpoint are loaded.
- No training or evaluation job currently present. No completion ETA: this is a long-lived service waiting for requests.
- Latest 25 journal entries are health requests only, from September 26 through October 12 at 00:43:07 UTC. This bounded sample is evidence of inactivity in recent logs, not proof of no historical user traffic.
- Protection: established host/service preservation instructions. Do not stop it as routine cleanup. If later explicitly retiring the demo, stopping its systemd service could release roughly 59,108 MiB held by this process across both GPUs; doing so interrupts the demo.

## general_instinct_wan_ltx_lingbot — 192.222.58.253

- GPU 0 GH200: 97,871 MiB total, 36,205 MiB reported used, 60,564 MiB free, 0% utilization.
- No compute processes. `fuser`/`lsof` on NVIDIA devices shows only `nvidia-persistenced`.
- NUMA node 1 exposes 99,090,432 kB memory; 37,072,960 kB used, of which 37,072,640 kB is file pages; zero anonymous pages. The reported GPU memory usage is effectively OS file cache, not a loaded GPU model. Reclaimability is inferred from file-cache accounting; no allocation stress test performed.
- Historical LingBot PID 25085 is absent. `lingbot-libero.service` is failed, exit status 1 since October 3 at 06:09:41 UTC; journal ends with torch elastic receiving signal 15.
- PID 26538 remains running: `/usr/bin/python3 -m video_worker.server`, working directory `/home/ubuntu/inference`, systemd `video-worker.service`, loopback port 29443. Started August 28; approximately 46 days elapsed. It holds no GPU device according to the audit.
- Video worker is a standalone Wan/LingBot API service; last 15 logs include a successful LingBot prediction September 28 and later model-list GETs, latest October 6 at 22:57:27 UTC.
- No active experiment and no completion ETA. GH200 is the clearest immediate experiment-capacity candidate, subject to preserving the existing CPU API service and rechecking memory before launch. No need to kill a training process or reset the GPU.

## Evidence

- `audio_qwen-evidence.txt`: fresh GPU/process inventory, live service source header/configuration, bounded journal.
- `gh200-evidence.txt`: fresh GPU/process inventory, NUMA accounting, failed-service status, bounded journals, device holders.

Both hosts were inspected directly over SSH. Sandbox networking first denied access; approved read-only escalations succeeded. No approval rejection remains.
