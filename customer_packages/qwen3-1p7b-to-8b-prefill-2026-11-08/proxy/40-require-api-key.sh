#!/bin/sh
set -eu

if [ -z "${API_KEY:-}" ]; then
  echo "API_KEY must be non-empty" >&2
  exit 1
fi
case "$API_KEY" in
  *'"'*|*'\'*|*'$'*|*'`'*|*'{'*|*'}'*|*';'*|*'\n'*|*'\r'*)
    echo "API_KEY contains unsupported configuration characters" >&2
    exit 1
    ;;
esac
