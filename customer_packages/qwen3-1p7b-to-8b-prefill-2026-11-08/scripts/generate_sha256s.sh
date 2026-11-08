#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
output="${root}/SHA256SUMS"
tmp="${output}.tmp.$$"
trap 'rm -f "$tmp"' EXIT HUP INT TERM

(
  cd "$root"
  find . -type f \
    ! -path './SHA256SUMS' \
    ! -path './SHA256SUMS.tmp.*' \
    ! -path './.env' \
    ! -path './models/*' \
    ! -name '*.safetensors' \
    -print | LC_ALL=C sort | while IFS= read -r file; do
      shasum -a 256 "$file"
    done
) >"$tmp"
mv "$tmp" "$output"
trap - EXIT HUP INT TERM
printf 'Wrote %s\n' "$output"
