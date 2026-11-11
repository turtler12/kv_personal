# Quickstart

## Requirements

- Linux x86_64
- NVIDIA GPU with at least 40 GB VRAM
- Current NVIDIA driver and NVIDIA Container Toolkit
- Docker Engine with Docker Compose v2
- Roughly 35 GB free disk space for the image, mapper, and pinned model cache

## Start

```bash
sh start.sh
```

That command:

1. Checks Docker and Compose.
2. Generates a random API key in `.env`.
3. Builds and starts the containers.
4. Downloads the verified public mapper and pinned Qwen model snapshots.
5. Waits for readiness and runs health, authentication, completion, and streaming checks.
6. Prints a working `curl` command.

First launch commonly takes 10-30 minutes. Subsequent launches reuse the mapper and model caches.

To select another host GPU or port:

```bash
sh start.sh --gpu 1 --port 9000
```

## Use the API

```bash
API_KEY=$(awk -F= '$1 == "API_KEY" {print substr($0, index($0, "=") + 1)}' .env)

curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"kvt-qwen3-1.7b-to-8b","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32}'
```

## Logs and shutdown

```bash
docker compose logs -f runtime api
sh stop.sh
```

`sh stop.sh` keeps downloaded caches. `docker compose down -v` also deletes the named Hugging Face cache volume.

## Optional overrides

Copy and edit `.env.example` only if you need custom model access, offline caches, maximum output length, or a different mapper URL. The normal public launch requires no manual configuration.
