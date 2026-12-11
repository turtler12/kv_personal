#!/bin/sh
set -eu

: "${API_KEY:?Set API_KEY}"
API_ORIGIN=${API_ORIGIN:-http://localhost:8000}

tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT HUP INT TERM

curl --fail --silent --show-error "${API_ORIGIN}/health" >"${tmp_dir}/health.json"
python3 -m json.tool "${tmp_dir}/health.json" >/dev/null

unauth_status=$(curl --silent --output "${tmp_dir}/unauth.txt" --write-out '%{http_code}' \
  --header 'Content-Type: application/json' \
  --data '{"model":"kvt-qwen3-1.7b-to-8b","messages":[{"role":"user","content":"ping"}]}' \
  "${API_ORIGIN}/v1/chat/completions")
if [ "$unauth_status" != "401" ]; then
  echo "Expected unauthenticated /v1 request to return 401, got $unauth_status" >&2
  exit 1
fi

curl --fail-with-body --silent --show-error \
  --header "Authorization: Bearer ${API_KEY}" \
  "${API_ORIGIN}/v1/models" >"${tmp_dir}/models.json"
python3 - "${tmp_dir}/models.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
assert any(item.get("id") == "kvt-qwen3-1.7b-to-8b" for item in payload["data"])
PY

curl --fail-with-body --silent --show-error \
  --header "Authorization: Bearer ${API_KEY}" \
  --header 'Content-Type: application/json' \
  --data '{"model":"kvt-qwen3-1.7b-to-8b","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":8,"temperature":0}' \
  "${API_ORIGIN}/v1/chat/completions" >"${tmp_dir}/completion.json"
python3 -m json.tool "${tmp_dir}/completion.json" >/dev/null

curl --fail-with-body --silent --show-error --no-buffer \
  --header "Authorization: Bearer ${API_KEY}" \
  --header 'Content-Type: application/json' \
  --data '{"model":"kvt-qwen3-1.7b-to-8b","messages":[{"role":"user","content":"Reply with STREAM."}],"max_tokens":8,"temperature":0,"stream":true}' \
  "${API_ORIGIN}/v1/chat/completions" >"${tmp_dir}/stream.txt"
grep -F 'data: [DONE]' "${tmp_dir}/stream.txt" >/dev/null

echo "Smoke test passed: health, auth rejection, model listing, completion, and SSE stream."
