# Service release completed after user approval

All named stop actions executed successfully through systemd. No files deleted.
See service-release-completed.json for verification. DeepSeek and four units
on68.209.74.213 are inactive; Lingbot hasMainPID0/noCUDAprocesses, with failed
exitstate being checked read-only.192.222.52.111 was untouched. Four reclaimed
H100s now run the72Bcampaign; sixH100s and oneGH200 remain available.
Earlier pending entries below are historical. No downtime approval is pending.

# Approval update

User replied "start it bro" immediately after the service-downtime blocker was
explained. This approves the disclosed downtime and launch; see
downtime-approval.json. Live rechecks are in progress. Preserve disk data and
all of the active experiment host. Earlier pending status below is historical.

# Proposed GPU service release and restoration

Status: **not executed; explicit downtime approval pending**. Automatic approval
review rejected the first stop before execution. No service has been stopped.
Never bypass that decision using worker signals, a container stop, a model
unload endpoint, or another transport.

The requested reclaim would release 10 H100s and one GH200:

- `209.20.157.40`: stop `deepseek-v4.service` through systemd. This owns Docker
  container `deepseek-v4` (b94f18c42ec52f6373f9e5a3ccacfa91d0a2e9f7fd67829bd787a680ec4f9f55)
  running `vllm/vllm-openai:v0.25.0`. All eight H100 workers serve
  `deepseek-ai/DeepSeek-V4-Flash-0731`. Restart with the same systemd unit.
- `68.209.74.213`: stop `llama-70b-speculative.service`,
  `qwen-safety-8b.service`, `qwen-safety-32b.service`, and
  `kv-audio-bridge.service`. Restart those same units when wanted.
- `192.222.58.253`: stop `lingbot-libero.service`; restart the same unit.

Stopping these services causes inference API downtime. Preserve service
definitions, container/image, downloaded weights, caches on disk, logs, and
experiment outputs. Keep gateways, networking and unrelated non-GPU services.
Only unload resident models by gracefully stopping their identified owner.
Recheck the exact live GPU PID set and absence of experiment clients first;
abort rather than stop an unknown process. Verify free memory and zero compute
processes after stopping. Do not reset GPUs or reboot hosts.

Leave **all of `192.222.52.111` untouched**. Its OLMo–Granite coverage capture
PID460736 (supervisor460735 at inspection) runs on GPU1. Ultravox PID68068 spans
both GPUs, so releasing GPU0 alone would also affect the shared host.

If a user approves the pending downtime question, save the exact approval in
the continuation record before retrying the service-manager action. Record
per-host stop results and verification. First GPU experiment: four H100s0–3 on
the eight-H100 host; keep the remainder free for later authorized experiments.
