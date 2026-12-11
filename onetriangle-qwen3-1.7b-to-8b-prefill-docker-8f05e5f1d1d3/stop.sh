#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
docker compose down
printf '%s\n' 'Stopped. Downloaded model and mapper caches were kept for the next launch.'
