# RunPod env for the 1006 campaign (artifacts copied from Lambda to /workspace/lambda_OT). Source me.
export LOT=/workspace/lambda_OT
export HF_HOME=$LOT/hf                         # datasets + kvt-raw corpora (needle, evalmatched, fineweb-long)
export HF_HUB_CACHE=/root/hf-hub               # model weights on LOCAL disk (fast; re-downloadable, pinned revisions)
export UV_PROJECT_ENVIRONMENT=/opt/kv-venv     # venv on local disk (geesefs can't link)
export UV_CACHE_DIR=/root/uv-cache
export UV_LINK_MODE=copy
export KVT_MAPPER_ROOT=$LOT/kvt/mappers
export KVT_CACHE_ROOT=$LOT/kvt/cache
export KVT_RUN_ROOT=$LOT/kvt/runs
export KVT_PLOT_ROOT=$LOT/kvt/plots
export KVT_QUEUE_DIR=/root/q1006               # queue state on LOCAL disk (atomic appends/claims); mirrored to $LOT/kvt/q1006_runpod
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_OFFLINE=1                # evals read benchmarks from the local cache (Hub rate-limits pods); unset to stream FineWeb on a fresh pod
export KVT_ROOT=$LOT/kvt
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/opt/kv_cache/research
