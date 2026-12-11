#!/bin/sh
set -eu

MOUNTED_MAPPER_PATH=/models/G2n8sup1k.safetensors
RUNTIME_MAPPER_PATH=/cache/mapper/G2n8sup1k.safetensors
EXPECTED_FILE_SHA=9cb42f6e83a5804c8e33966d579ffcd41b9ad4ab82df7f1d8efc5a5179e4fab6
SEMANTIC_DIGEST=b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a
DEFAULT_MAPPER_URL=https://huggingface.co/turtler12/onetriangle-qwen3-1.7b-to-8b-prefill-mapper/resolve/main/G2n8sup1k.safetensors
MAPPER_URL=${MAPPER_URL:-$DEFAULT_MAPPER_URL}

sha256_file() {
  sha256sum "$1" | awk '{print $1}'
}

mkdir -p /cache/huggingface /cache/mapper
chown -R kvt:kvt /cache/mapper
if [ "${LOCAL_FILES_ONLY:-0}" != "1" ]; then
  chown kvt:kvt /cache/huggingface
fi

source_path=""
downloaded=0
if [ -f "$MOUNTED_MAPPER_PATH" ]; then
  source_path=$MOUNTED_MAPPER_PATH
elif [ -f "$RUNTIME_MAPPER_PATH" ] && [ "$(sha256_file "$RUNTIME_MAPPER_PATH")" = "$EXPECTED_FILE_SHA" ]; then
  source_path=$RUNTIME_MAPPER_PATH
elif [ -n "${MAPPER_URL:-}" ]; then
  case "$MAPPER_URL" in
    https://*) ;;
    *) echo "MAPPER_URL must use https://" >&2; exit 1 ;;
  esac
  source_path="${RUNTIME_MAPPER_PATH}.download.$$"
  downloaded=1
  trap 'rm -f "$source_path"' EXIT HUP INT TERM
  echo "Downloading mapper from MAPPER_URL..." >&2
  curl --fail --location --proto '=https' --tlsv1.2 --retry 3 --retry-all-errors \
    --output "$source_path" "$MAPPER_URL"
else
  echo "Mapper missing at $MOUNTED_MAPPER_PATH, no verified cached mapper exists, and no mapper URL is available." >&2
  exit 1
fi

actual_sha=$(sha256_file "$source_path")
if [ "$actual_sha" != "$EXPECTED_FILE_SHA" ]; then
  echo "Mapper SHA-256 mismatch: expected $EXPECTED_FILE_SHA, got $actual_sha" >&2
  exit 1
fi

if [ "$source_path" != "$RUNTIME_MAPPER_PATH" ]; then
  install -o kvt -g kvt -m 0440 "$source_path" "${RUNTIME_MAPPER_PATH}.verified.$$"
  mv "${RUNTIME_MAPPER_PATH}.verified.$$" "$RUNTIME_MAPPER_PATH"
fi
if [ "$downloaded" = "1" ]; then
  rm -f "$source_path"
fi
chown kvt:kvt "$RUNTIME_MAPPER_PATH"
chmod 0440 "$RUNTIME_MAPPER_PATH"
trap - EXIT HUP INT TERM

set -- python3 -m kvt \
  --device cuda:0 \
  --dtype bfloat16 \
  serve \
  --mapper "$RUNTIME_MAPPER_PATH" \
  --mapper-digest "$SEMANTIC_DIGEST" \
  --bind 0.0.0.0 \
  --port 8000 \
  --model-id kvt-qwen3-1.7b-to-8b \
  --max-context-tokens 32768 \
  --max-new-tokens "${MAX_NEW_TOKENS:-1024}"

if [ "${LOCAL_FILES_ONLY:-0}" = "1" ]; then
  set -- "$@" --local-files-only
fi

exec gosu kvt "$@"
