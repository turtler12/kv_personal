# Qwen3.8 Prefill Server, optimized package

Tracked deployment package dated **2026-11-12**. `server.py` is derived from the exact customer baseline at `/Users/medha/Desktop/yc/qwen38_customer_api/server.py`. `server.baseline.py` is a byte-for-byte rollback copy with SHA-256:

`4eb6f509638e83a9acc9c91fb7256efaa745d94d053faa2978ba3aa71e5f9631`

## What changed

The HTTP API, bearer authentication, model ID, request validation, and blocking OpenAI-compatible response shape are preserved. A single generation worker now drains a thread-safe queue and passes up to `max_batch` requests together to one `LocalGenerator.run` call. Results are routed to the correct blocked HTTP request by `row_id` even if callbacks arrive out of order.

Streaming remains explicitly rejected. `LocalGenerator` returns completed rows, so this package does not pretend to provide SSE token streaming.

## Configuration

CLI flags override environment-backed defaults:

| CLI | Environment | Safe default |
|---|---|---:|
| `--batch-wait-ms` | `QWEN38_BATCH_WAIT_MS` | `2` |
| `--max-batch` | `QWEN38_MAX_BATCH` | `8` |
| `--ring-slots` | `QWEN38_RING_SLOTS` | `1` |
| `--prefill-chunk` | `QWEN38_PREFILL_CHUNK` | `2048` |
| `--cuda-graphs` / `--no-cuda-graphs` | `QWEN38_CUDA_GRAPHS` | disabled; live Qwen3.8-27B decode state is not graph-capturable |
| `--host` | `QWEN38_HOST` | `0.0.0.0` |
| `--port` | `QWEN38_PORT` | `8000` |
| `--max-context` | `QWEN38_MAX_CONTEXT` | `32768` |
| `--tail-tokens` | `QWEN38_TAIL_TOKENS` | `256` |

Boolean environment values accept `1/0`, `true/false`, `yes/no`, and `on/off`.

## Deploy

This repository package does not deploy or alter a host. On the intended host, after verifying the KVT environment and artifacts:

```bash
python server.py \
  --map /path/to/task-quality-map \
  --api-key-file /secure/path/api-keys.txt \
  --host 0.0.0.0 \
  --port 8000
```

Start with defaults. Tune `QWEN38_BATCH_WAIT_MS` and `QWEN38_MAX_BATCH` only under representative concurrent load. Larger waits may improve batch formation but increase latency. Keep `ring_slots=1` unless the installed runtime and GPU memory profile have been validated with a larger value.

## Health

`GET /health` remains unauthenticated as in the baseline and adds:

- `runtime_config`: prefill chunk, ring slots, and CUDA graph setting
- `batching.worker_alive`
- `batching.queue_depth` and `batching.active_requests`
- batch limits and cumulative batch/request/failure counters
- `status=degraded` if the generation worker is not alive

`GET /v1/models` and `POST /v1/chat/completions` still require `Authorization: Bearer <key>`.

## Test

The tests need only Python and fake generators, not CUDA, model weights, or KVT:

```bash
python -m unittest discover -s tests -v
```

They cover concurrent batching, maximum batch splitting, out-of-order result routing, generator and per-row failures, missing results, input validation, streaming rejection, CLI/environment configuration, and health metadata.

## Rollback

1. Stop accepting new traffic and allow in-flight requests to finish.
2. Stop the optimized server process.
3. Verify the rollback file:

   ```bash
   shasum -a 256 server.baseline.py
   ```

   Expected: `4eb6f509638e83a9acc9c91fb7256efaa745d94d053faa2978ba3aa71e5f9631`.
4. Start `server.baseline.py` with the original baseline arguments. It does not recognize the new batching/runtime tuning flags:

   ```bash
   python server.baseline.py \
     --map /path/to/task-quality-map \
     --api-key-file /secure/path/api-keys.txt \
     --host 0.0.0.0 \
     --port 8000
   ```
5. Confirm `/health`, authenticated `/v1/models`, and one blocking chat completion before restoring traffic.

Rollback restores the original global-lock behavior and original fixed speed configuration.
