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
  fail "copy .env.example to .env and set the target/tokenizer mount roots before running this check"
fi

TARGET_MODEL_ROOT="${TARGET_MODEL_ROOT:-}"
TARGET_CHECKPOINT_SUBPATH="${TARGET_CHECKPOINT_SUBPATH:-}"
CANONICAL_TOKENIZER_ROOT="${CANONICAL_TOKENIZER_ROOT:-}"
CANONICAL_TOKENIZER_SUBPATH="${CANONICAL_TOKENIZER_SUBPATH:-}"
BASE_MAPPER_DIR="${BASE_MAPPER_DIR:-}"
BASE_MAPPER_FILENAME="${BASE_MAPPER_FILENAME:-}"
ADAPTER_DIR="${ADAPTER_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
HF_CACHE_DIR="${HF_CACHE_DIR:-}"
while IFS='=' read -r key value; do
  [[ -z "${key}" || "${key}" == \#* ]] && continue
  case "${key}" in
    TARGET_MODEL_ROOT) [[ -n "${TARGET_MODEL_ROOT}" ]] || TARGET_MODEL_ROOT="${value}" ;;
    TARGET_CHECKPOINT_SUBPATH) [[ -n "${TARGET_CHECKPOINT_SUBPATH}" ]] || TARGET_CHECKPOINT_SUBPATH="${value}" ;;
    CANONICAL_TOKENIZER_ROOT) [[ -n "${CANONICAL_TOKENIZER_ROOT}" ]] || CANONICAL_TOKENIZER_ROOT="${value}" ;;
    CANONICAL_TOKENIZER_SUBPATH) [[ -n "${CANONICAL_TOKENIZER_SUBPATH}" ]] || CANONICAL_TOKENIZER_SUBPATH="${value}" ;;
    BASE_MAPPER_DIR) [[ -n "${BASE_MAPPER_DIR}" ]] || BASE_MAPPER_DIR="${value}" ;;
    BASE_MAPPER_FILENAME) [[ -n "${BASE_MAPPER_FILENAME}" ]] || BASE_MAPPER_FILENAME="${value}" ;;
    ADAPTER_DIR) [[ -n "${ADAPTER_DIR}" ]] || ADAPTER_DIR="${value}" ;;
    OUTPUT_DIR) [[ -n "${OUTPUT_DIR}" ]] || OUTPUT_DIR="${value}" ;;
    HF_CACHE_DIR) [[ -n "${HF_CACHE_DIR}" ]] || HF_CACHE_DIR="${value}" ;;
  esac
done < .env

TARGET_CHECKPOINT_SUBPATH="${TARGET_CHECKPOINT_SUBPATH:-.}"
CANONICAL_TOKENIZER_SUBPATH="${CANONICAL_TOKENIZER_SUBPATH:-.}"
BASE_MAPPER_FILENAME="${BASE_MAPPER_FILENAME:-map.safetensors}"
[[ "${TARGET_CHECKPOINT_SUBPATH}" != /* && "${TARGET_CHECKPOINT_SUBPATH}" != *".."* ]] || fail "TARGET_CHECKPOINT_SUBPATH must be a safe relative path"
[[ "${CANONICAL_TOKENIZER_SUBPATH}" != /* && "${CANONICAL_TOKENIZER_SUBPATH}" != *".."* ]] || fail "CANONICAL_TOKENIZER_SUBPATH must be a safe relative path"

[[ -n "${TARGET_MODEL_ROOT:-}" ]] || fail "TARGET_MODEL_ROOT is empty"
[[ "${TARGET_MODEL_ROOT}" = /* ]] || fail "TARGET_MODEL_ROOT must be an absolute host path"
TARGET_CHECKPOINT="${TARGET_MODEL_ROOT%/}/${TARGET_CHECKPOINT_SUBPATH#./}"
[[ -d "${TARGET_CHECKPOINT}" ]] || fail "TARGET_CHECKPOINT is not a directory: ${TARGET_CHECKPOINT}"
[[ -r "${TARGET_CHECKPOINT}/config.json" ]] || fail "target config.json is missing or unreadable"

[[ -n "${CANONICAL_TOKENIZER_ROOT:-}" ]] || fail "CANONICAL_TOKENIZER_ROOT is empty"
[[ "${CANONICAL_TOKENIZER_ROOT}" = /* ]] || fail "CANONICAL_TOKENIZER_ROOT must be an absolute host path"
CANONICAL_TOKENIZER_DIR="${CANONICAL_TOKENIZER_ROOT%/}/${CANONICAL_TOKENIZER_SUBPATH#./}"
[[ -d "${CANONICAL_TOKENIZER_DIR}" ]] || fail "canonical tokenizer directory is missing: ${CANONICAL_TOKENIZER_DIR}"
for tokenizer_file in tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja; do
  [[ -r "${CANONICAL_TOKENIZER_DIR}/${tokenizer_file}" ]] \
    || fail "canonical tokenizer file is missing or unreadable: ${tokenizer_file}"
done

[[ -n "${BASE_MAPPER_DIR:-}" ]] || fail "BASE_MAPPER_DIR is empty"
[[ "${BASE_MAPPER_DIR}" = /* ]] || fail "BASE_MAPPER_DIR must be an absolute host path"
[[ "${BASE_MAPPER_FILENAME}" != */* ]] || fail "BASE_MAPPER_FILENAME must be a filename, not a path"
BASE_MAPPER_PATH="${BASE_MAPPER_DIR%/}/${BASE_MAPPER_FILENAME}"
[[ -r "${BASE_MAPPER_PATH}" ]] || fail "validated general mapper is missing or unreadable: ${BASE_MAPPER_PATH}"
EXPECTED_BASE_SHA256="18f40f9e35d49b1bcc26e418a4306a49067639d58341c04140232628efcc2c28"
if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL_BASE_SHA256="$(sha256sum "${BASE_MAPPER_PATH}" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  ACTUAL_BASE_SHA256="$(shasum -a 256 "${BASE_MAPPER_PATH}" | awk '{print $1}')"
else
  fail "sha256sum or shasum is required to verify the base mapper"
fi
[[ "${ACTUAL_BASE_SHA256}" == "${EXPECTED_BASE_SHA256}" ]] \
  || fail "base mapper SHA-256 mismatch: expected ${EXPECTED_BASE_SHA256}, got ${ACTUAL_BASE_SHA256}"

if ! find -L "${TARGET_CHECKPOINT}" -type f \( -name '*.safetensors' -o -name '*.bin' \) -print -quit | grep -q .; then
  fail "target checkpoint has no .safetensors or .bin weight file"
fi

if [[ -n "${ADAPTER_DIR:-}" && "${ADAPTER_DIR}" != "/secure/models/customer-lora" ]]; then
  [[ "${ADAPTER_DIR}" = /* ]] || fail "ADAPTER_DIR must be an absolute host path"
  [[ -r "${ADAPTER_DIR}/adapter_config.json" ]] || fail "adapter_config.json is missing or unreadable"
fi

OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"
HF_CACHE_DIR="${HF_CACHE_DIR:-./hf-cache}"
mkdir -p "${OUTPUT_DIR}" "${HF_CACHE_DIR}"
[[ -w "${OUTPUT_DIR}" ]] || fail "OUTPUT_DIR is not writable by the host operator: ${OUTPUT_DIR}"
[[ -w "${HF_CACHE_DIR}" ]] || fail "HF_CACHE_DIR is not writable by the host operator: ${HF_CACHE_DIR}"

docker compose config --quiet

printf 'OK: Docker Compose configuration is valid.\n'
printf 'OK: target checkpoint prerequisites are present.\n'
printf 'OK: canonical pinned tokenizer files are present.\n'
printf 'OK: validated general mapper SHA-256 matches.\n'
printf 'OK: output and Hugging Face cache directories are writable.\n'
printf 'Next: docker compose --profile preflight run --rm preflight\n'
