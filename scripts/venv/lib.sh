# Sourced by build_env_artifact.sh and restore_env.sh: where env artifacts live, how they are keyed, uv network settings.
# An artifact is ONE file <key>.tar.zst (a relocatable venv + its own CPython) plus <key>.manifest (key=value lines,
# written last, so a manifest means a complete artifact). The key changes whenever uv.lock does.

PY_MINOR=3.12
ENVS_DIR="${KVT_DURABLE:-/workspace/kvt}/envs"

env_key() {  # env_key REPO -> kvt-env-py3.12-x86_64-<first 16 hex of sha256(REPO/uv.lock)>
  echo "kvt-env-py$PY_MINOR-$(uname -m)-$(sha256sum "$1/uv.lock" | cut -c1-16)"
}

manifest_get() {  # manifest_get FIELD FILE
  sed -n "s/^$1=//p" "$2" | head -n 1
}

# Downloads when uv must hit the network: many parallel streams, and a stalled stream times out fast and retries
# instead of hanging for minutes.
export UV_CONCURRENT_DOWNLOADS=16 UV_HTTP_TIMEOUT=60 UV_HTTP_RETRIES=5

say() { echo "$(date -u +%FT%TZ) $(basename "$0" .sh): $*"; }
