# Quickstart

## Prerequisites

- Linux x86_64 host with an NVIDIA GPU, current NVIDIA driver, Docker Engine, Docker Compose v2, and NVIDIA Container Toolkit.
- At least 40 GB of GPU memory is recommended. The package was acceptance-tested on an NVIDIA H100 80 GB.
- Access to the pinned Hugging Face model revisions.
- The separately delivered `G2n8sup1k.safetensors` mapper.

## Start

```sh
cp .env.example .env
mkdir -p models
cp /secure/path/G2n8sup1k.safetensors models/
# Edit .env: replace API_KEY and set GPU_DEVICE_ID if GPU 0 is not desired.
docker compose up --build -d
```

Alternatively, leave the mapper absent and set an HTTPS `MAPPER_URL` in `.env`. The runtime downloads it and rejects it unless its file SHA-256 is exactly `9cb42f6e83a5804c8e33966d579ffcd41b9ad4ab82df7f1d8efc5a5179e4fab6`.

First startup downloads pinned model snapshots and can take substantial time. Watch logs:

```sh
docker compose logs -f runtime api
```

## Verify

```sh
curl --fail http://localhost:8000/health
API_KEY="$(awk -F= '$1 == "API_KEY" {print substr($0, index($0, "=") + 1)}' .env)" \
  ./scripts/smoke_test.sh
```

`/health` is public. Every `/v1/` request requires `Authorization: Bearer $API_KEY`.

The Python example uses the OpenAI client:

```sh
python3 -m pip install openai
API_KEY="$(awk -F= '$1 == "API_KEY" {print substr($0, index($0, "=") + 1)}' .env)" \
  python3 examples/python_openai.py
```

## Stop

```sh
docker compose down
```

The Hugging Face cache remains in the named volume. Use `docker compose down -v` only if you intentionally want to delete it.
