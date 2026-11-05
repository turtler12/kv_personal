# Customer Guide: Qwen3.8-27B Prefill Optimization with Docker

## Overview

This Docker environment runs the KV Cache Transfer (`kvt`) workflow for **Qwen3.5-4B → Qwen3.8-27B**.

Instead of making Qwen3.8-27B process an entire long prompt from the beginning, the smaller Qwen3.5-4B model prefills the context first. A learned mapping converts the smaller model's state into a cache that Qwen3.8-27B can continue from.

The goal is to reduce expensive large-model prefill work while retaining the stronger model for response generation.

> **Important:** This is a research and benchmarking environment. It does not expose a ready-made chat API or production inference endpoint by itself.

## What it can do

The container can:

- load the pinned Qwen3.5-4B and Qwen3.8-27B model configurations
- train or restore a cross-model KV-cache mapping
- prefill long context with Qwen3.5-4B
- map that state into Qwen3.8-27B's cache format
- evaluate mapped inference against source-native and receiver-native baselines
- run the included reasoning benchmark pipeline
- generate benchmark scores and comparison plots
- restore and publish durable datasets, maps, and results through Cloudflare R2
- retain hot working data on local storage for better performance

The supplied configuration uses:

- source model: `Qwen/Qwen3.5-4B`
- receiver model: `Qwen/Qwen3.8-27B`
- pair: `qwen3.5-4b__qwen3.8-27b`
- pipeline: `reason4-qwen3.5-4b-q38`
- source prefill chunk size: 8,192 tokens
- fast DeltaNet kernels for the Qwen3.5/Qwen3.8 hybrid architecture

## What it does not do

This package does not automatically provide:

- an OpenAI-compatible API server
- a customer-facing web application
- autoscaling or multi-tenant request routing
- guaranteed native-equivalent output quality for every prompt
- automatic synchronization of every result to R2
- a CPU or Apple Silicon execution path for the full models

## Hardware requirements

Run the workload on a **Linux x86_64 host with NVIDIA GPUs**.

Recommended target:

- 2 × NVIDIA H200 141 GB GPUs, or a comparable configuration accepted by the kvt planner
- NVIDIA driver compatible with CUDA 12.8 containers
- Docker Engine
- Docker Compose v2
- NVIDIA Container Toolkit
- sufficient local SSD capacity for working files
- large host shared memory because model weights and mapped prefixes use `/dev/shm`

The real project planner has been validated for `2x141 GB`. It resolved the included pipeline into 36 executable steps.

macOS can be used to inspect or edit the repository, but it cannot run this CUDA workload.

## Files included

| File | Purpose |
|---|---|
| `Dockerfile.qwen38-prefill` | Builds the CUDA, Python, kvt, and DeltaNet environment |
| `docker-compose.qwen38-prefill.yml` | Starts the GPU-enabled container and mounts persistent storage |
| `.env.qwen38-prefill.example` | Safe configuration template without credentials |
| `docker/qwen38-prefill/entrypoint.sh` | Initializes cache and storage paths inside the container |
| `docker/qwen38-prefill/r2.sh` | Lists, downloads, and uploads Cloudflare R2 objects |
| `docs/QWEN38_DOCKER.md` | Engineering-focused implementation notes |

## Quick start

### 1. Open the repository

```bash
cd kv_cache_qwen38_prefill
```

### 2. Create the local configuration

```bash
cp .env.qwen38-prefill.example .env.qwen38-prefill
chmod 600 .env.qwen38-prefill
```

Edit `.env.qwen38-prefill` and provide the appropriate values:

```dotenv
R2_ACCESS_KEY_ID=your_access_key
R2_SECRET_ACCESS_KEY=your_secret_key
R2_ENDPOINT=https://your-account-id.r2.cloudflarestorage.com
R2_BUCKET=your_bucket
R2_PREFIX=your_kvt_prefix
R2_AUTO_PULL=0

HF_TOKEN=your_hugging_face_token
OPENROUTER_API_KEY=your_openrouter_key
```

Never commit this file. It is excluded by `.gitignore` and `.dockerignore`.

### 3. Build the image

```bash
docker compose -f docker-compose.qwen38-prefill.yml build
```

The first build downloads the CUDA-compatible Python dependencies and installs the optimized DeltaNet kernels. It can take several minutes and uses substantial disk space.

### 4. Start the container

```bash
docker compose -f docker-compose.qwen38-prefill.yml up -d
```

Check its status:

```bash
docker compose -f docker-compose.qwen38-prefill.yml ps
```

Check GPU visibility:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec kvt \
  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The first value should be `True`.

## Verify the model configuration

Show the resolved source and receiver pair:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec kvt \
  python -m kvt show pairs qwen3.5-4b__qwen3.8-27b
```

This should report Qwen3.5-4B as the source and Qwen3.8-27B as the receiver.

## Cloudflare R2 storage

R2 holds durable assets such as datasets, trained maps, policy records, token caches, and results. High-frequency working data remains on local disk.

The R2 helper uses non-deleting copy operations. It does not remove extra local or remote files.

### List available data

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec kvt kvt-r2 list
```

List one subtree:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec kvt kvt-r2 list data
```

### Restore required inputs

Avoid pulling the entire durable store unless it is necessary. The complete map store can occupy hundreds of gigabytes.

For a fresh reason4 fit, restore the pair's training inputs, the required evaluation pins, and the token cache:

```bash
for path in \
  data/generic-mix-v4-qwen3.8 \
  data/generic-selfstudy-v4-qwen3.8 \
  data/eval-gsminf-v1 \
  data/eval-longreason-v1 \
  data/eval-docmath-v1 \
  data/eval-raw/reason \
  tokcache; do
  docker compose -f docker-compose.qwen38-prefill.yml exec kvt \
    kvt-r2 pull "$path"
done
```

Pull `maps` only when reusing an existing trained map. A new fit writes its own map.

If the planner reports another missing durable subtree, restore that subtree separately.

### Upload results

Upload only the result subtree:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec kvt \
  kvt-r2 push results
```

Uploads are explicit. Stopping the container does not automatically upload results.

## Plan before running

Always ask kvt to resolve the workflow before launching GPU work:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec kvt \
  python -m kvt run configs/pipelines/reason4-qwen3.5-4b-q38.toml --plan
```

A successful plan shows:

- available GPU layout
- model placement and estimated memory use
- required model weights
- fit and evaluation dependencies
- paid OpenRouter steps
- missing data, credentials, or capacity errors

Do not launch the workflow until the plan completes without errors.

## Run the workflow

The included pipeline evaluates four reasoning workloads:

- GSM-Infinite
- LongReason
- DocMath
- ZebraLogic

Start the resumable runner:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec -d kvt \
  python -m kvt up configs/pipelines/reason4-qwen3.5-4b-q38.toml
```

Check progress:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec kvt \
  python -m kvt status configs/pipelines/reason4-qwen3.5-4b-q38.toml
```

The pipeline can include:

1. model weight preparation
2. source/receiver statistics capture
3. target-answer generation
4. mapping fit
5. mapped evaluations
6. source-native evaluations
7. Qwen3.8-27B native reference evaluations
8. scoring and plot generation

## Paid API warning

The included reason4 pipeline sets `allow_paid = true` and uses an OpenRouter Qwen3.8-27B endpoint for receiver-native reference runs.

Before starting it, either:

- provide a funded `OPENROUTER_API_KEY`, or
- edit `configs/pipelines/reason4-qwen3.5-4b-q38.toml` to disable or remove paid native-reference work

Planning is safe and does not make paid inference calls. Launching the pipeline can.

## Local storage layout

The Compose service creates two host directories:

| Host path | Container path | Purpose |
|---|---|---|
| `.docker-data/qwen38/hot` | `/root/kvt` | working files, caches, logs, temporary step output |
| `.docker-data/qwen38/durable` | `/workspace/kvt` | datasets, maps, records, and results intended for persistence |

Container removal does not delete these bind-mounted directories.

## View logs

View the container log:

```bash
docker compose -f docker-compose.qwen38-prefill.yml logs -f kvt
```

Open a shell inside the container:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec kvt bash
```

Inside the container, kvt is available as:

```bash
python -m kvt --help
```

## Stop or restart

Stop the service while retaining data:

```bash
docker compose -f docker-compose.qwen38-prefill.yml down
```

Start it again:

```bash
docker compose -f docker-compose.qwen38-prefill.yml up -d
```

## Troubleshooting

### Docker cannot find the GPU

Symptoms include:

- `torch.cuda.is_available()` returns `False`
- Compose reports that no compatible GPU driver is available
- the kvt planner reports no CUDA devices

Check:

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```

Install or repair NVIDIA Container Toolkit if the second command fails.

### Out-of-memory errors

- confirm the host provides the planned GPU capacity
- stop unrelated GPU processes
- keep model and temporary caches off R2-backed FUSE mounts
- use the repository planner to inspect placement before running
- reduce concurrent work instead of silently falling back to slower kernels

### R2 authentication fails

Verify these values in `.env.qwen38-prefill`:

- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`
- `R2_ENDPOINT`
- `R2_BUCKET`
- `R2_PREFIX`

Then retry:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec kvt kvt-r2 list
```

The Cloudflare account API token is not required for S3-compatible object access.

### Required dataset is missing

Use the path named in the error:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec kvt \
  kvt-r2 pull data/<required-pin>
```

Run the planner again after the copy finishes.

### Hugging Face download is rejected or rate-limited

Set `HF_TOKEN` in `.env.qwen38-prefill`, recreate the service, and retry:

```bash
docker compose -f docker-compose.qwen38-prefill.yml up -d --force-recreate
```

## Security guidance

- never put credentials in the Dockerfile
- never commit `.env.qwen38-prefill`
- use separate credentials for development and production
- restrict R2 credentials to the required bucket and operations
- rotate any credential that has been pasted into chat, logs, tickets, or command history
- review paid API settings before launching a pipeline

## Expected customer outcome

After completing this guide, a customer should be able to:

1. build and start the GPU container
2. confirm that Qwen3.5-4B and Qwen3.8-27B are configured correctly
3. connect the container to an R2 durable store
4. restore only the necessary experiment inputs
5. validate GPU and memory placement with the kvt planner
6. launch and monitor the prefill-optimization workflow
7. persist generated results back to R2

For lower-level implementation details, see `docs/QWEN38_DOCKER.md`.
