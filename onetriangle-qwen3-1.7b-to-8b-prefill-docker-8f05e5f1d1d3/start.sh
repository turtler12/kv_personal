#!/bin/sh
set -eu

cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
umask 077

existing_gpu=""
existing_port=""
if [ -f .env ]; then
  existing_gpu=$(awk -F= '$1 == "GPU_DEVICE_ID" { print substr($0, index($0, "=") + 1); exit }' .env)
  existing_port=$(awk -F= '$1 == "API_PORT" { print substr($0, index($0, "=") + 1); exit }' .env)
fi
GPU_DEVICE_ID=${GPU_DEVICE_ID:-${existing_gpu:-0}}
API_PORT=${API_PORT:-${existing_port:-8000}}
WAIT_SECONDS=${WAIT_SECONDS:-3600}

usage() {
  cat <<'EOF'
Usage: sh start.sh [--gpu INDEX] [--port PORT] [--no-wait]

Starts the Qwen3 1.7B -> 8B mapped-prefill API. On first launch it builds the
container and downloads the pinned Qwen models plus the verified mapper.
EOF
}

wait_for_ready=1
while [ "$#" -gt 0 ]; do
  case "$1" in
    --gpu) GPU_DEVICE_ID=${2:?Missing GPU index}; shift 2 ;;
    --port) API_PORT=${2:?Missing port}; shift 2 ;;
    --no-wait) wait_for_ready=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$GPU_DEVICE_ID" in *[!0-9]*|'') echo "GPU index must be a non-negative integer." >&2; exit 2;; esac
case "$API_PORT" in *[!0-9]*|'') echo "Port must be an integer." >&2; exit 2;; esac

for command_name in docker curl awk; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "Missing required command: $command_name" >&2
    exit 1
  fi
done
if ! docker compose version >/dev/null 2>&1; then
  echo "Docker Compose v2 is required. Install the Docker Compose plugin." >&2
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  echo "Docker is not running, or this user cannot access the Docker daemon." >&2
  exit 1
fi

random_key() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 32
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c 'import secrets; print(secrets.token_hex(32))'
  else
    echo "Install openssl or python3 so an API key can be generated." >&2
    exit 1
  fi
}

set_env_value() {
  key=$1
  value=$2
  file=$3
  temp_file="${file}.tmp.$$"
  awk -v key="$key" -v value="$value" '
    BEGIN { found = 0 }
    index($0, key "=") == 1 { print key "=" value; found = 1; next }
    { print }
    END { if (!found) print key "=" value }
  ' "$file" >"$temp_file"
  mv "$temp_file" "$file"
}

if [ ! -f .env ]; then
  cp .env.example .env
  set_env_value API_KEY "$(random_key)" .env
  echo "Created .env with a random API key."
fi
set_env_value GPU_DEVICE_ID "$GPU_DEVICE_ID" .env
set_env_value API_PORT "$API_PORT" .env
mkdir -p models

API_KEY=$(awk -F= '$1 == "API_KEY" { print substr($0, index($0, "=") + 1); exit }' .env)
if [ -z "$API_KEY" ] || [ "$API_KEY" = "replace-with-a-long-random-secret" ]; then
  API_KEY=$(random_key)
  set_env_value API_KEY "$API_KEY" .env
fi

cat <<EOF

Starting OneTriangle mapped prefill on GPU ${GPU_DEVICE_ID}.
API: http://localhost:${API_PORT}
First launch downloads about 25 GB and commonly takes 10-30 minutes.

EOF

docker compose up --build -d

if [ "$wait_for_ready" = "0" ]; then
  echo "Started in the background. Follow progress with: docker compose logs -f runtime api"
  exit 0
fi

attempts=$((WAIT_SECONDS / 5))
[ "$attempts" -gt 0 ] || attempts=1
attempt=1
while [ "$attempt" -le "$attempts" ]; do
  if curl --fail --silent "http://127.0.0.1:${API_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  container_id=$(docker compose ps -q runtime 2>/dev/null || true)
  if [ -n "$container_id" ]; then
    container_state=$(docker inspect --format '{{.State.Status}}' "$container_id" 2>/dev/null || true)
    case "$container_state" in
      exited|dead)
        echo "Runtime stopped before becoming healthy." >&2
        docker compose logs --tail=200 runtime api >&2 || true
        exit 1
        ;;
    esac
  fi
  if [ $((attempt % 12)) -eq 0 ]; then
    echo "Still loading models and mapper... ($((attempt * 5))s elapsed)"
    docker compose ps
  fi
  sleep 5
  attempt=$((attempt + 1))
done

if ! curl --fail --silent "http://127.0.0.1:${API_PORT}/health" >/dev/null 2>&1; then
  echo "Timed out waiting for the API after ${WAIT_SECONDS}s." >&2
  docker compose logs --tail=200 runtime api >&2 || true
  exit 1
fi

API_KEY="$API_KEY" API_ORIGIN="http://127.0.0.1:${API_PORT}" sh ./scripts/smoke_test.sh

cat <<EOF

Ready.

API key: ${API_KEY}

Try it:
curl http://localhost:${API_PORT}/v1/chat/completions \\
  -H "Authorization: Bearer ${API_KEY}" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"kvt-qwen3-1.7b-to-8b","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32}'

Your key is saved in .env. Keep it private.
Stop with: sh stop.sh
EOF
