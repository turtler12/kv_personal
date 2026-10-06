#!/usr/bin/env bash
# Download NVIDIA Nemotron SFT Chat v2 exactly as published at the pinned revision.
# This script is intentionally data-only: it uses no CUDA/runtime/model tooling.
set -euo pipefail

destination="${1:-/home/ubuntu/onetriangle-qwen-generalization-20261004/data/nemotron}"
revision="df5d0311e86d1471d413f3aec4fdee338e6de51c"
repository="https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v2"
mkdir -p "$destination"

download_data_file() {
  local filename="$1"
  local expected_sha256="$2"
  local expected_bytes="$3"
  local final_path="$destination/$filename"
  local partial_path="$final_path.part"
  local url="$repository/resolve/$revision/data/$filename?download=true"
  local actual_sha256 actual_bytes

  if [[ -f "$final_path" ]]; then
    actual_sha256="$(sha256sum "$final_path" | awk '{print $1}')"
    actual_bytes="$(stat --printf='%s' "$final_path")"
    if [[ "$actual_sha256" == "$expected_sha256" && "$actual_bytes" == "$expected_bytes" ]]; then
      printf 'verified-existing\t%s\t%s\t%s\n' "$filename" "$actual_bytes" "$actual_sha256"
      return
    fi
    printf 'Existing %s failed its pinned checksum or byte count; refusing overwrite.\n' "$final_path" >&2
    exit 1
  fi

  if [[ -f "$partial_path" ]]; then
    curl --fail --location --retry 12 --retry-all-errors --continue-at - --output "$partial_path" "$url"
  else
    curl --fail --location --retry 12 --retry-all-errors --output "$partial_path" "$url"
  fi

  actual_sha256="$(sha256sum "$partial_path" | awk '{print $1}')"
  actual_bytes="$(stat --printf='%s' "$partial_path")"
  if [[ "$actual_sha256" != "$expected_sha256" || "$actual_bytes" != "$expected_bytes" ]]; then
    printf 'Verification failed for %s: got bytes=%s sha256=%s\n' "$filename" "$actual_bytes" "$actual_sha256" >&2
    exit 1
  fi
  mv "$partial_path" "$final_path"
  printf 'verified-downloaded\t%s\t%s\t%s\n' "$filename" "$actual_bytes" "$actual_sha256"
}

# Official LFS pointer values at the pinned revision, recorded by its immediate child
# commit: https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v2/commit/1a9454ed054b8544503ab8d8c0a519d141a44c5b
download_data_file reasoning_off.jsonl 1be27a012f6064bbefc47fc111e33ad87d8f98f0f5a055f496b81dd15dba1e81 5950367329
download_data_file reasoning_on.jsonl b0c09df222dafe1fdcec988e374993d03034e6ef0bcc9b08f44f153951f3943c 10059294013

readme_final="$destination/README.$revision.md"
readme_partial="$readme_final.part"
if [[ ! -f "$readme_final" ]]; then
  curl --fail --location --retry 12 --retry-all-errors --output "$readme_partial" "$repository/raw/$revision/README.md"
  mv "$readme_partial" "$readme_final"
fi

{
  printf 'retrieved_at_utc\t%s\n' "$(date --utc +%Y-%m-%dT%H:%M:%SZ)"
  printf 'repository\t%s\n' "$repository"
  printf 'revision\t%s\n' "$revision"
  sha256sum "$readme_final"
  sha256sum "$destination/reasoning_off.jsonl" "$destination/reasoning_on.jsonl"
} > "$destination/receipt.$revision.tsv"
