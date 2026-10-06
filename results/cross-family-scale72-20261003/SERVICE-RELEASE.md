# Completed GPU service release

The user approved the disclosed inference downtime with “start it bro”. The
approved systemd stops completed, their evidence is in `downtime-approval.json`
and `service-release-completed.json`, and no approval remains pending. No files,
weights, service definitions, caches, logs, or experiment outputs were deleted.

The capacity figures below describe the original release, not current availability.
The current campaign uses GPUs0–3 on209.20.157.40; unrelated workloads now occupy
GPUs4–7 and must be preserved. Recheck live processes before any resource action.

## Released services and restoration names

- `209.20.157.40`: `deepseek-v4.service` is stopped. It owned Docker container
  `deepseek-v4` (`b94f18c42ec52f6373f9e5a3ccacfa91d0a2e9f7fd67829bd787a680ec4f9f55`),
  image `vllm/vllm-openai:v0.25.0`, serving
  `deepseek-ai/DeepSeek-V4-Flash-0731` on eight H100s. Restore only with the
  same unit when requested.
- `68.209.74.213`: `llama-70b-speculative.service`,
  `qwen-safety-8b.service`, `qwen-safety-32b.service`, and
  `kv-audio-bridge.service` are stopped. Restore only with those same units.
- `192.222.58.253`: `lingbot-libero.service` is stopped. It has `MainPID=0`, no
  CUDA processes, and a recorded failed unit state caused by exit code 1; this
  is not active work. Restore only with `lingbot-libero.service` when requested.

At the original release, DeepSeek freed all eight H100s (81,080 MiB each).
The four serving units freed both H100s on `68.209.74.213` (81,079 MiB each),
and Lingbot had no active CUDA work and 77,598 MiB free. These are historical
measurements, not a current inventory. GPUs 4–7 on `209.20.157.40` now have
unrelated workloads and must be preserved; this campaign admits only GPUs 0–3.
Recheck other hosts before any future use.

## Hard boundary

`192.222.52.111` was not touched and must remain untouched. Its OLMo–Granite
coverage capture PID `460736` (supervisor `460735`) occupies GPU1, and Ultravox
PID `68068` spans both GPUs. Do not stop, reset, move, or disturb its workloads
or prior private checkpoints.

The exact pre-release PID inventory, automatic-review history, pending-language
that was superseded by approval, and other historical detail are preserved
verbatim in
[`history/SERVICE-RELEASE-20261003T063239Z.md`](history/SERVICE-RELEASE-20261003T063239Z.md).
