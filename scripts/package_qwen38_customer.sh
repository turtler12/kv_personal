#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out_dir="${1:-$HOME/Downloads}"
commit="$(git -C "$repo_root" rev-parse --short=12 HEAD)"
name="kv-cache-qwen38-prefill-${commit}"
out="$out_dir/${name}.zip"

mkdir -p "$out_dir"

# Archive only committed source. This excludes local credentials, model weights,
# datasets, caches, benchmark outputs, and the large mapper artifact.
git -C "$repo_root" archive \
  --format=zip \
  --prefix="${name}/" \
  --output="$out" \
  HEAD

printf 'Created %s\n' "$out"
shasum -a 256 "$out"
