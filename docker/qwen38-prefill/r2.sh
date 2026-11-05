#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: kvt-r2 list|pull|push [SUBPATH]

  list  List the configured R2 prefix or SUBPATH.
  pull  Copy R2 objects into KVT_DURABLE[/SUBPATH]. Existing local files are retained.
  push  Copy KVT_DURABLE[/SUBPATH] to R2. Existing remote files are retained.

Required: R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_ENDPOINT, R2_BUCKET
Optional: R2_PREFIX (default: kvt), R2_TRANSFERS (default: 8), R2_CHECKERS (default: 16)
EOF
}

command="${1:-}"
subpath="${2:-}"
[ "$#" -le 2 ] || { usage >&2; exit 2; }
case "${command}" in
  list|pull|push) ;;
  -h|--help|help|"") usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

if [ -n "${subpath}" ]; then
  case "/${subpath}/" in
    */../*|*/./*|*//*) echo "kvt-r2: SUBPATH must be a relative object prefix" >&2; exit 2 ;;
  esac
  subpath="${subpath#/}"
  subpath="${subpath%/}"
fi

for name in R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY R2_ENDPOINT R2_BUCKET; do
  if [ -z "${!name:-}" ]; then
    echo "kvt-r2: ${name} is required" >&2
    exit 2
  fi
done

export RCLONE_CONFIG_R2_TYPE=s3
export RCLONE_CONFIG_R2_PROVIDER=Cloudflare
export RCLONE_CONFIG_R2_ACCESS_KEY_ID="${R2_ACCESS_KEY_ID}"
export RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="${R2_SECRET_ACCESS_KEY}"
export RCLONE_CONFIG_R2_ENDPOINT="${R2_ENDPOINT%/}"
export RCLONE_CONFIG_R2_ACL=private
export RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true

prefix="${R2_PREFIX:-kvt}"
prefix="${prefix#/}"
prefix="${prefix%/}"
remote="r2:${R2_BUCKET}"
[ -z "${prefix}" ] || remote="${remote}/${prefix}"
local_root="${KVT_DURABLE:-/workspace/kvt}"
if [ -n "${subpath}" ]; then
  remote="${remote}/${subpath}"
  local_root="${local_root}/${subpath}"
fi
mkdir -p "${local_root}"

common=(
  --fast-list
  --transfers "${R2_TRANSFERS:-8}"
  --checkers "${R2_CHECKERS:-16}"
  --retries 8
  --low-level-retries 20
  --stats 30s
  --stats-one-line
)

case "${command}" in
  list)
    exec rclone lsf "${remote}" --recursive --fast-list
    ;;
  pull)
    exec rclone copy "${remote}" "${local_root}" "${common[@]}"
    ;;
  push)
    exec rclone copy "${local_root}" "${remote}" "${common[@]}"
    ;;
esac
