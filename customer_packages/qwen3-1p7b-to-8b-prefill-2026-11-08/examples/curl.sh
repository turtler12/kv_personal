#!/bin/sh
set -eu

: "${API_KEY:?Set API_KEY}"
API_BASE_URL=${API_BASE_URL:-http://localhost:8000/v1}

curl --fail-with-body --silent --show-error \
  --request POST \
  --url "${API_BASE_URL}/chat/completions" \
  --header "Authorization: Bearer ${API_KEY}" \
  --header 'Content-Type: application/json' \
  --data '{
    "model": "kvt-qwen3-1.7b-to-8b",
    "messages": [{"role": "user", "content": "Explain mapped KV prefill in one sentence."}],
    "max_tokens": 64,
    "temperature": 0
  }'
printf '\n'
