#!/bin/sh
set -eu

cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"

sh -n start.sh stop.sh scripts/runtime-entrypoint.sh scripts/smoke_test.sh
python3 -m json.tool MANIFEST.json >/dev/null
python3 -m json.tool ACCEPTANCE_RESULTS.json >/dev/null

grep -F '9cb42f6e83a5804c8e33966d579ffcd41b9ad4ab82df7f1d8efc5a5179e4fab6' scripts/runtime-entrypoint.sh >/dev/null
grep -F 'https://huggingface.co/turtler12/onetriangle-qwen3-1.7b-to-8b-prefill-mapper/resolve/main/G2n8sup1k.safetensors' .env.example >/dev/null
grep -F 'mapper-cache:/cache/mapper' docker-compose.yml >/dev/null
grep -F 'sh start.sh' README.md >/dev/null

if grep -R -nE '(API_KEY|HF_TOKEN)=[A-Za-z0-9_-]{20,}' . --exclude='.env.example' --exclude='check_public_release.sh' --exclude-dir=dist --exclude-dir=.git; then
  echo 'Possible committed credential found.' >&2
  exit 1
fi

echo 'Static public release checks passed.'
