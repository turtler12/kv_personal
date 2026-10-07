# Running OneTriangle endpoint

The GPU server binds to `127.0.0.1:8780` on `ubuntu@209.20.157.40`.
A local SSH tunnel exposes `http://127.0.0.1:8780/v1` on this Mac.
Model: `qwen3-32b`. No API key is required for this loopback-only prototype.

## Call it from the repository root

```bash
curl -sS http://127.0.0.1:8780/health
curl -sS http://127.0.0.1:8780/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary @results/onetriangle-inference-endpoint-20261007/example-request.json
```

The checked example should answer `rev-7197.744`. Replace `context` with the
operational document and the single user message with its question. Use
`mode=onetriangle` for the trained 8B-to-32B context transfer, or `mode=normal`
for the native comparison. Omitted mode means normal. Native requests can also
omit context and use ordinary text chat messages.

Responses use the chat-completion schema plus an `onetriangle` diagnostics object.
`mapped_prefix_tokens` is the long context skipped by the target;
`target_prompt_tokens` is the question/assistant suffix it still processes.
The prefix and suffix use the exact original V4 serialization. This is a
synthetic-operational-QA mapper; it has no established general-chat guarantee.

## Reconnect the tunnel

```bash
ssh -N -L 127.0.0.1:8780:127.0.0.1:8780 ubuntu@209.20.157.40
```

The current managed tunnel uses control socket
`/tmp/onetriangle-endpoint-20261007.ssh`. To stop just that tunnel:

```bash
ssh -S /tmp/onetriangle-endpoint-20261007.ssh -O exit ubuntu@209.20.157.40
```

## GPU server lifecycle

Workspace: `/home/ubuntu/onetriangle-inference-endpoint-20261007`.
Launch receipt: `runs/server-v3/launched.json` (server PID 2909341).
Server log: `runs/server-v3/job.log`. GPUs 0–2 remain leased while it runs.
Existing jobs on GPUs 4–7 were not changed.

To stop the server, first check the recorded PID still has the expected command,
then send SIGTERM to that PID. Its supervisor releases GPU/campaign locks and
writes `runs/server-v3/exit.json`. Do not kill other GPU processes.
To restart after stopping, use a fresh run name (receipts are never overwritten):

```bash
cd /home/ubuntu/onetriangle-inference-endpoint-20261007
nohup bash results/onetriangle-inference-endpoint-20261007/run_gpu.sh \
  serve NEW_RUN_NAME > runs/server-NEW_RUN_NAME-supervisor.log 2>&1 < /dev/null &
```

This uses existing pinned model snapshots and the hash-verified V4 checkpoint.
The tested runtime is Python 3.10.12, Torch 2.7.0, Transformers 4.57.3,
Accelerate 1.14.0 on three H100 80GB GPUs. It differs from the original demo's
requirements file; use the validated existing runtime path in `run_gpu.sh`.

One request runs at a time; overlap returns 429 and may be retried. Prompt plus
output is capped at 16,384 tokens. The endpoint is non-streaming; reported
first-token time is internal, whereas callers receive the complete response.
Public hosting, authentication/billing, batching, and vLLM/SGLang are follow-up
production work, outside this prototype's plan phases A–D.
