#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="${KV_TRANSFER_ENV_FILE:-$ROOT/research/kv-transfer/.env}"
ALLOW_UNDERSIZED="${ALLOW_UNDERSIZED:-0}"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

failures=0
warn() { printf 'WARN: %s\n' "$*" >&2; }
fail() { printf 'ERROR: %s\n' "$*" >&2; failures=$((failures + 1)); }
require_command() { command -v "$1" >/dev/null 2>&1 || fail "missing command: $1"; }

require_command nvidia-smi
require_command python3
require_command git
require_command uname
require_command curl

host_arch="$(uname -m)"
[[ "$host_arch" == "x86_64" ]] || fail "x86-64 architecture is required; found $host_arch"
if [[ -r /etc/os-release ]]; then
  # The provider image controls this root-owned file.
  # shellcheck disable=SC1091
  source /etc/os-release
  if [[ "${ID:-}" != "ubuntu" || ( "${VERSION_ID:-}" != "22.04" && "${VERSION_ID:-}" != "24.04" ) ]]; then
    fail "Ubuntu 22.04 or 24.04 is required; found ${ID:-unknown} ${VERSION_ID:-unknown}"
  fi
else
  fail "Ubuntu release metadata is missing at /etc/os-release"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_line="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits | head -n 1)"
  IFS=',' read -r gpu_name gpu_memory_mib driver_version <<<"$gpu_line"
  gpu_name="${gpu_name# }"
  gpu_memory_mib="${gpu_memory_mib// /}"
  driver_version="${driver_version# }"
  printf 'GPU: %s, %s MiB, driver %s\n' "$gpu_name" "$gpu_memory_mib" "$driver_version"
  if (( gpu_memory_mib < 45000 )); then
    if [[ "$ALLOW_UNDERSIZED" == "1" ]] && (( gpu_memory_mib >= 23000 )); then
      warn "using the cost-constrained 24 GB path; allow more time and expect tighter memory margins"
    else
      fail "at least 45,000 MiB VRAM is required for the acceptance run (set ALLOW_UNDERSIZED=1 only for a 24 GB smoke/pilot)"
    fi
  fi
fi

cpu_count="$(getconf _NPROCESSORS_ONLN)"
ram_kib="$(awk '/MemTotal/ {print $2}' /proc/meminfo)"
ram_gib=$((ram_kib / 1024 / 1024))
work_root="${KV_TRANSFER_ROOT:-/mnt/kv-transfer}"
mkdir -p "$work_root"
disk_kib="$(df -Pk "$work_root" | awk 'NR==2 {print $4}')"
disk_gib=$((disk_kib / 1024 / 1024))
printf 'Host: %s vCPU, %s GiB RAM, %s GiB free at %s\n' "$cpu_count" "$ram_gib" "$disk_gib" "$work_root"
if [[ "$ALLOW_UNDERSIZED" == "1" ]]; then
  min_cpu=8
  min_ram_gib=60
  min_disk_gib=95
else
  min_cpu=16
  min_ram_gib=120
  min_disk_gib=190
fi
(( cpu_count >= min_cpu )) || fail "$min_cpu vCPU are required"
(( ram_gib >= min_ram_gib )) || fail "at least $min_ram_gib GiB RAM is required"
(( disk_gib >= min_disk_gib )) || fail "at least $min_disk_gib GiB free local disk is required"

if ! command -v uv >/dev/null 2>&1; then
  printf 'Installing uv...\n'
  uv_installer="${TMPDIR:-/tmp}/install-uv.sh"
  curl --proto '=https' --tlsv1.2 -LsSf \
    https://astral.sh/uv/install.sh \
    -o "$uv_installer"
  sh "$uv_installer"
  export PATH="$HOME/.local/bin:$PATH"
fi

if (( failures > 0 )); then
  printf '\nProvisioning checks failed: %s\n' "$failures" >&2
  exit 1
fi

mkdir -p \
  "${HF_HOME:-$work_root/huggingface}" \
  "${HF_HUB_CACHE:-$work_root/huggingface/hub}" \
  "${HF_DATASETS_CACHE:-$work_root/huggingface/datasets}" \
  "${TRUSTROUTER_KV_RUN_ROOT:-$work_root/artifacts}"

printf 'Installing the locked CUDA research environment...\n'
uv sync --project "$ROOT/research/kv-transfer" --locked

printf 'Validating CUDA from PyTorch...\n'
uv run --project "$ROOT/research/kv-transfer" python - <<'PY'
import json
import torch

report = {
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "cuda_runtime": torch.version.cuda,
    "device_count": torch.cuda.device_count(),
    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "bf16_supported": torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
}
print(json.dumps(report, indent=2))
if not report["cuda_available"]:
    raise SystemExit("CUDA is not available to PyTorch")
if not report["bf16_supported"]:
    raise SystemExit("The selected GPU must support bfloat16")
PY

printf '\nGPU host is ready for the TrustRouter KV-transfer doctor and Stage 0 controls.\n'
