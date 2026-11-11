# Customer Quick Start: Qwen3.5-4B to Qwen3.8-27B Prefill Mapping

This package runs the KVT workflow that prefills a prompt with **Qwen3.5-4B**, maps the resulting KV state, and continues generation with **Qwen3.8-27B**.

## Requirements

- Linux x86_64 server
- NVIDIA GPUs, recommended 2 x H200 141 GB or equivalent planner-approved capacity
- Docker Engine, Docker Compose v2, and NVIDIA Container Toolkit
- Access to the project Cloudflare R2 bucket for datasets and the trained mapper
- Optional Hugging Face token and OpenRouter key

This full CUDA workload does not run on macOS or CPU-only machines.

## Four-command start

```bash
cp .env.qwen38-prefill.example .env.qwen38-prefill
# Edit .env.qwen38-prefill with R2 credentials and optional HF/OpenRouter keys.
docker compose -f docker-compose.qwen38-prefill.yml build
docker compose -f docker-compose.qwen38-prefill.yml up -d
docker compose -f docker-compose.qwen38-prefill.yml exec kvt kvt-r2 pull maps/qwen3.5-4b__qwen3.8-27b/bde6c40991a72115
```

Verify the pair and plan the workflow before launching GPU work:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec kvt \
  python -m kvt show pairs qwen3.5-4b__qwen3.8-27b

docker compose -f docker-compose.qwen38-prefill.yml exec kvt \
  python -m kvt run configs/pipelines/reason4-qwen3.5-4b-q38.toml --plan
```

Launch only after the plan succeeds:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec -d kvt \
  python -m kvt up configs/pipelines/reason4-qwen3.5-4b-q38.toml

docker compose -f docker-compose.qwen38-prefill.yml exec kvt \
  python -m kvt status configs/pipelines/reason4-qwen3.5-4b-q38.toml
```

## Inputs

The runtime inputs are:

1. A text or chat prompt, tokenized with the pinned Qwen tokenizer.
2. The Qwen3.5-4B source weights.
3. The Qwen3.8-27B receiver weights.
4. The trained mapper:
   `maps/qwen3.5-4b__qwen3.8-27b/bde6c40991a72115/map.safetensors`
5. For benchmark or retraining workflows, the pinned datasets under `data/` and token cache under `tokcache/`.

## Outputs

At inference time, the source model produces KV-cache slots for the prompt. The mapper converts those slots into the receiver's cache layout. Qwen3.8-27B then produces normal generated tokens without running all receiver layers over the full context.

The included pipeline also writes map records, benchmark JSONL results, scores, plots, status files, and logs beneath the durable and hot storage roots.

## Storage locations

| Asset | Container location | Host location with Compose |
|---|---|---|
| Hugging Face model weights | `/dev/shm/hf-hub` | Host shared memory because `ipc: host` is enabled |
| Trained mapper and durable records | `/workspace/kvt/maps/...` | `.docker-data/qwen38/durable/maps/...` |
| Working files and restored hot copy | `/root/kvt` | `.docker-data/qwen38/hot` |
| Remote durable copy | Cloudflare R2 under `$R2_PREFIX/maps/...` | Not included in the source ZIP |

The source ZIP intentionally excludes credentials, model weights, datasets, and the 41.58 GB mapper. These are restored at the customer site.

## Artifact sizes

- Qwen3.5-4B weight files: 9,319,828,096 bytes, about 9.32 GB on disk. Configured loaded residency is about 8.41 GB.
- Qwen3.8-27B weight files: 55,563,006,776 bytes, about 55.56 GB on disk. Configured loaded residency is about 53.79 GB.
- Canonical mapper: 41,582,417,640 bytes, about 41.58 GB.
- Model weight files plus mapper: about 106.47 GB on disk before caches, datasets, image layers, and temporary working space.

For full operating details and troubleshooting, read `docs/QWEN38_DOCKER_CUSTOMER_GUIDE.md`.
