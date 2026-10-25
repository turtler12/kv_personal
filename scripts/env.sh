# kvt pod environment. Source it (`source scripts/env.sh`) in every shell and job on the pod; scripts/pod_setup.sh
# sources it too. It sets the ONLY two roots kvt reads (kvt/paths.py derives every other path from them) plus the
# process-level knobs that are not run settings (caches, offline datasets, thread caps, the CUDA allocator mode).
#
#   KVT_DURABLE  the shared geesefs volume tree (/workspace/kvt); written only by the push writer + the WRITERS/ claims
#   KVT_HOT      local disk (/root/kvt); every step writes here; <hot>/_hot is never pushed
#
# Both may be set before sourcing (e.g. the phase-4 side-by-side roots /root/kvt-new); otherwise the defaults below.
# Model weights: each ModelSpec names its own HF hub cache (hf_cache = "shm" -> /dev/shm/hf-hub, "disk" ->
# $KVT_HOT/_hot/weights) and kvt passes it explicitly; HF_HUB_CACHE below is only the fallback for anything else.
# The OpenRouter key is read by kvt from ~/.openrouter_key (or $OPENROUTER_API_KEY) and is never printed here.

export KVT_DURABLE="${KVT_DURABLE:-/workspace/kvt}"
export KVT_HOT="${KVT_HOT:-/root/kvt}"
if [ "${KVT_DURABLE#/}" = "$KVT_DURABLE" ] || [ "${KVT_HOT#/}" = "$KVT_HOT" ]; then
  echo "env.sh: KVT_DURABLE and KVT_HOT must be absolute paths" >&2
  return 1 2>/dev/null || exit 1
fi
# kvt is imported from THIS checkout (a pod worktree never picks up another checkout's kvt); logs stream unbuffered.
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONUNBUFFERED=1
KVT_HOT_ONLY="$KVT_HOT/_hot"
mkdir -p "$KVT_HOT_ONLY"

# venv of the uv project at the repo root: local disk, never geesefs.
export UV_PROJECT_ENVIRONMENT="$KVT_HOT_ONLY/venv"
export UV_LINK_MODE=copy
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"

# Hugging Face: everything local; datasets only from the restored local cache (the Hub rate-limits pods).
export HF_HOME="$KVT_HOT_ONLY/hf"
export HF_HUB_CACHE="$KVT_HOT_ONLY/weights"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"     # the token file stays where `hf auth login` put it
mkdir -p "$HF_HOME" "$HF_HUB_CACHE"

# Compiler / kernel caches on local disk (never /workspace, never the default ~/.cache on a small container disk).
export TRITON_CACHE_DIR="$KVT_HOT_ONLY/triton"
export TORCHINDUCTOR_CACHE_DIR="$KVT_HOT_ONLY/inductor"
export CUDA_CACHE_PATH="$KVT_HOT_ONLY/nv"
export XDG_CACHE_HOME="$KVT_HOT_ONLY/cache"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"

# CUDA allocator: pinned to expandable segments (what every old pod ran; kvt.models.placement.sync_all guards the
# cross-device copies that empty_cache could otherwise unmap). Both spellings (torch >= 2.9 reads PYTORCH_ALLOC_CONF).
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false

# Thread caps for interactive shells; the runner sets OMP / MKL threads per step from the step's resources.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"

# Secrets stay in their files (kvt reads them); only their permissions are fixed here, nothing is echoed.
[ -s "$HOME/.openrouter_key" ] && chmod 600 "$HOME/.openrouter_key" 2>/dev/null
[ -s "$HOME/.cache/huggingface/token" ] && chmod 600 "$HOME/.cache/huggingface/token" 2>/dev/null
unset KVT_HOT_ONLY
true
