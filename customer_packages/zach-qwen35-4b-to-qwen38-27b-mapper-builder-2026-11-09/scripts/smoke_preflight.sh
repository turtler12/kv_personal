#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PACKAGE_DIR}"

fail() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

command -v docker >/dev/null 2>&1 || fail "docker is not installed or not on PATH"
docker compose version >/dev/null 2>&1 || fail "Docker Compose v2 is unavailable"

if [[ ! -f .env ]]; then
  fail "copy .env.example to .env and set TARGET_CHECKPOINT before running this check"
fi

TARGET_CHECKPOINT="${TARGET_CHECKPOINT:-}"
CANONICAL_TOKENIZER_DIR="${CANONICAL_TOKENIZER_DIR:-}"
ADAPTER_DIR="${ADAPTER_DIR:-}"
while IFS='=' read -r key value; do
  [[ -z "${key}" || "${key}" == \#* ]] && continue
  case "${key}" in
    TARGET_CHECKPOINT) [[ -n "${TARGET_CHECKPOINT}" ]] || TARGET_CHECKPOINT="${value}" ;;
    CANONICAL_TOKENIZER_DIR) [[ -n "${CANONICAL_TOKENIZER_DIR}" ]] || CANONICAL_TOKENIZER_DIR="${value}" ;;
    ADAPTER_DIR) [[ -n "${ADAPTER_DIR}" ]] || ADAPTER_DIR="${value}" ;;
  esac
done < .env

[[ -n "${TARGET_CHECKPOINT:-}" ]] || fail "TARGET_CHECKPOINT is empty"
[[ "${TARGET_CHECKPOINT}" = /* ]] || fail "TARGET_CHECKPOINT must be an absolute host path"
[[ -d "${TARGET_CHECKPOINT}" ]] || fail "TARGET_CHECKPOINT is not a directory: ${TARGET_CHECKPOINT}"
[[ -r "${TARGET_CHECKPOINT}/config.json" ]] || fail "target config.json is missing or unreadable"

[[ -n "${CANONICAL_TOKENIZER_DIR:-}" ]] || fail "CANONICAL_TOKENIZER_DIR is empty"
[[ "${CANONICAL_TOKENIZER_DIR}" = /* ]] || fail "CANONICAL_TOKENIZER_DIR must be an absolute host path"
[[ -d "${CANONICAL_TOKENIZER_DIR}" ]] || fail "canonical tokenizer directory is missing: ${CANONICAL_TOKENIZER_DIR}"
for tokenizer_file in tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja; do
  [[ -r "${CANONICAL_TOKENIZER_DIR}/${tokenizer_file}" ]] \
    || fail "canonical tokenizer file is missing or unreadable: ${tokenizer_file}"
done

if ! find -L "${TARGET_CHECKPOINT}" -type f \( -name '*.safetensors' -o -name '*.bin' \) -print -quit | grep -q .; then
  fail "target checkpoint has no .safetensors or .bin weight file"
fi

if [[ -n "${ADAPTER_DIR:-}" && "${ADAPTER_DIR}" != "/secure/models/customer-lora" ]]; then
  [[ "${ADAPTER_DIR}" = /* ]] || fail "ADAPTER_DIR must be an absolute host path"
  [[ -r "${ADAPTER_DIR}/adapter_config.json" ]] || fail "adapter_config.json is missing or unreadable"
fi

docker compose config --quiet

printf 'OK: Docker Compose configuration is valid.\n'
printf 'OK: target checkpoint prerequisites are present.\n'
printf 'OK: canonical pinned tokenizer files are present.\n'
printf 'Next: docker compose --profile preflight run --rm preflight\n'
