# Qwen3.8-27B prefill container

This setup packages Lily's `lily` branch for the canonical Qwen3.5-4B to Qwen3.8-27B KV-transfer path. The original request did not name a source model, benchmark pipeline, or deployment GPU, so this setup explicitly assumes Lily's `qwen3.5-4b__qwen3.8-27b` pair, the `reason4-qwen3.5-4b-q38` pipeline, and an H200-class Linux host. Change the pair or pipeline config if a different meaning of “Qwen3.8-27B prefill optimization” was intended.

It keeps the production choices already present in that branch:

- pinned `Qwen/Qwen3.8-27B` revision and the `qwen3_5` hybrid adapter
- 8,192-token source prefill chunks from the pair config
- fast DeltaNet kernels from `scripts/venv/install_deltanet.sh`
- CUDA expandable segments, local hot/compiler caches, and model weights in `/dev/shm`
- durable artifacts copied to and from Cloudflare R2 without putting R2 credentials in the image

The separate `vq35` vLLM receiver branch was reviewed but is intentionally not imported here. Lily's final branch kept Qwen3.8 mapped decode on the kvt HF/CUDA-graph engine, and its overnight report records that path as approximately matching the experimental vLLM decode path.

## Hardware

Run this image on a Linux x86_64 NVIDIA host. A practical pair run needs the Qwen3.8-27B receiver, the Qwen3.5-4B source, mapped state, and long-context headroom. Use at least two H200-class GPUs or an equivalent planner-approved layout. macOS can edit the configuration but cannot run the CUDA workload.

The host needs Docker Engine, Docker Compose v2, NVIDIA Container Toolkit, and enough `/dev/shm` capacity for model weights and mapped prefixes. The compose file uses host IPC so `/dev/shm` comes from the host.

The real project planner was exercised with the R2-restored reason4 inputs and `--gpus 2x141`. It resolved successfully to 36 steps on two 141 GB GPUs, including one fit, four mapped evaluations, four source-native evaluations, seven OpenRouter receiver-native evaluations, and the dependent scoring and plotting steps. The same plan with automatic GPUs correctly refused to proceed on macOS because no CUDA devices are present. A full image build and GPU execution still require the target Linux NVIDIA host.

## Configure

```bash
cp .env.qwen38-prefill.example .env.qwen38-prefill
chmod 600 .env.qwen38-prefill
```

Fill in:

- `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, and `R2_ENDPOINT`
- `R2_BUCKET`, which is not derivable from the endpoint or access key
- optional `R2_PREFIX`, default `kvt`
- optional `HF_TOKEN` and `OPENROUTER_API_KEY`

The Cloudflare API token is not required for S3-compatible object operations. Keep `R2_AUTO_PULL=0` until the bucket and prefix have been verified with `kvt-r2 list`.

## Build and start

```bash
docker compose -f docker-compose.qwen38-prefill.yml build
docker compose -f docker-compose.qwen38-prefill.yml up -d
```

Confirm the model and pair configuration:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec kvt \
  python -m kvt show pairs qwen3.5-4b__qwen3.8-27b
```

Plan the canonical reason4 run without launching GPU work. The required dataset pins must already exist under `KVT_DURABLE`; use the selective R2 pulls below before planning on a fresh host.

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec kvt \
  python -m kvt run configs/pipelines/reason4-qwen3.5-4b-q38.toml --plan
```

Launch and inspect it only after the plan is clean and required data is present:

```bash
docker compose -f docker-compose.qwen38-prefill.yml exec -d kvt \
  python -m kvt up configs/pipelines/reason4-qwen3.5-4b-q38.toml

docker compose -f docker-compose.qwen38-prefill.yml exec kvt \
  python -m kvt status configs/pipelines/reason4-qwen3.5-4b-q38.toml
```

That pipeline permits paid OpenRouter native arms. Remove `allow_paid = true` or provide `OPENROUTER_API_KEY` before launching if paid evaluation is not intended.

## R2 data flow

The helper uses non-deleting `rclone copy` operations. Neither direction removes extra files. An optional subpath limits transfers so a fresh host does not have to copy the entire durable store.

```bash
# Inspect top-level durable objects and one subtree.
docker compose -f docker-compose.qwen38-prefill.yml exec kvt kvt-r2 list
docker compose -f docker-compose.qwen38-prefill.yml exec kvt kvt-r2 list data

# Pull only the subtrees needed by the planned run. Add policy or results when required.
for path in data maps tokcache; do
  docker compose -f docker-compose.qwen38-prefill.yml exec kvt kvt-r2 pull "$path"
done

# Push one changed subtree, or omit the subpath to copy the whole durable root.
docker compose -f docker-compose.qwen38-prefill.yml exec kvt kvt-r2 push results
```

Hot step output remains in `.docker-data/qwen38/hot`. Durable output remains in `.docker-data/qwen38/durable` and is uploaded only when `kvt-r2 push` is run. This follows Lily's rule that hot caches and high-concurrency I/O stay off S3-backed storage.

## Stop

```bash
docker compose -f docker-compose.qwen38-prefill.yml down
```

The bind-mounted data under `.docker-data/qwen38` is retained.
