#!/usr/bin/env bash
set -euo pipefail

export KVT_DURABLE="${KVT_DURABLE:-/workspace/kvt}"
export KVT_HOT="${KVT_HOT:-/root/kvt}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-/opt/kvt-venv}"
export PATH="${UV_PROJECT_ENVIRONMENT}/bin:${PATH}"

mkdir -p "${KVT_DURABLE}" "${KVT_HOT}" /dev/shm/hf-hub

# Keep the repository's cache, allocator, and offline-dataset conventions.
# Preserve explicitly supplied Docker environment values after sourcing it.
_saved_hf_hub_cache="${HF_HUB_CACHE:-}"
_saved_hf_datasets_offline="${HF_DATASETS_OFFLINE:-}"
# shellcheck disable=SC1091
source /opt/kvt/scripts/env.sh
[ -z "${_saved_hf_hub_cache}" ] || export HF_HUB_CACHE="${_saved_hf_hub_cache}"
[ -z "${_saved_hf_datasets_offline}" ] || export HF_DATASETS_OFFLINE="${_saved_hf_datasets_offline}"
unset _saved_hf_hub_cache _saved_hf_datasets_offline
mkdir -p "${HF_HUB_CACHE}"

if [ "${R2_AUTO_PULL:-0}" = "1" ]; then
  kvt-r2 pull
fi

exec "$@"
