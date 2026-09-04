#!/usr/bin/env bash
set -euo pipefail

if [[ ${EUID} -ne 0 ]]; then
  echo "Run this installer with sudo." >&2
  exit 1
fi

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
api_key_file=/home/ubuntu/.config/qwen-test-api/api-key

if [[ ! -s /etc/qwen-safety-api.env ]]; then
  [[ -s "$api_key_file" ]] || {
    echo "Missing $api_key_file; create a private upstream key first." >&2
    exit 1
  }
  umask 077
  printf 'VLLM_API_KEY=%s\n' "$(<"$api_key_file")" > /etc/qwen-safety-api.env
fi
chmod 600 /etc/qwen-safety-api.env

if ! command -v nginx >/dev/null 2>&1; then
  DEBIAN_FRONTEND=noninteractive apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends nginx
  systemctl disable --now nginx.service || true
fi

install -m 644 "$source_dir/qwen-safety-gateway.conf" /etc/nginx/qwen-safety-gateway.conf
for service in qwen-safety-8b qwen-safety-32b qwen-safety-gateway; do
  install -m 644 "$source_dir/$service.service" "/etc/systemd/system/$service.service"
done

# Route the existing stable Lambda Spaces hostname through the path proxy while
# retaining Jupyter at the root path.
python3 - <<'PY'
from pathlib import Path

path = Path('/etc/cloudflared/config.yml')
text = path.read_text()
old = '    service: http://localhost:7000\n'
new = '    service: http://localhost:7001\n'
if old in text:
    path.write_text(text.replace(old, new, 1))
elif new not in text:
    raise SystemExit('Unexpected cloudflared ingress configuration')
PY

/usr/sbin/nginx -t -c /etc/nginx/qwen-safety-gateway.conf
cloudflared --config /etc/cloudflared/config.yml tunnel ingress validate
systemctl daemon-reload
systemctl enable qwen-safety-8b.service qwen-safety-32b.service qwen-safety-gateway.service
systemctl restart qwen-safety-gateway.service
systemctl restart cloudflared.service
