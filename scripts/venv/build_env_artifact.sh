#!/bin/bash
# Build the kvt Python environment for REPO's uv.lock (all locked deps incl. the "scorers" extra and the dev group, but
# not the kvt project itself) and store it as ONE file on the durable volume for restore_env.sh:
#
#   bash scripts/venv/build_env_artifact.sh [REPO] [--force]     # on a pod, as the only /workspace writer
#
# The build venv is seeded from the newest older artifact when one exists (uv then downloads only the lock delta);
# otherwise it is built cold: a uv-managed CPython bundled inside the venv + `uv sync` with parallel downloads.
# Output: $ENVS_DIR/<key>.tar.zst, then <key>.manifest (written last). No-op if the manifest exists (unless --force).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/lib.sh"
REPO=$(cd "$HERE/../.." && pwd)
FORCE=0
for a in "$@"; do case "$a" in --force) FORCE=1 ;; *) REPO=$(cd "$a" && pwd) ;; esac; done
KEY=$(env_key "$REPO")
WORK=/root/kvt-envbuild   # local disk, deleted at the end
V="$WORK/venv"

if [ $FORCE = 0 ] && timeout 20 test -s "$ENVS_DIR/$KEY.manifest"; then say "$KEY already built"; exit 0; fi
rm -rf "$WORK" && mkdir -p "$WORK/proj"
cp "$REPO/pyproject.toml" "$REPO/uv.lock" "$WORK/proj/"
export UV_CACHE_DIR="$WORK/cache" UV_PYTHON_INSTALL_DIR="$WORK/pythons" UV_LINK_MODE=hardlink

T0=$SECONDS
if ! bash "$HERE/restore_env.sh" "$REPO" "$V"; then
  say "no artifact to seed from: cold build"
  uv python install -q "$PY_MINOR"
  PYDIR=$(dirname "$(dirname "$(readlink -f "$(uv python find --managed-python "$PY_MINOR")")")")
  mkdir -p "$V" && cp -a "$PYDIR" "$V/python"
  uv venv -q --relocatable --allow-existing --python "$V/python/bin/python$PY_MINOR" "$V"
fi
(cd "$WORK/proj" && UV_PROJECT_ENVIRONMENT="$V" uv sync -q --locked --no-install-project --extra scorers --compile-bytecode)
# Relative links so nothing in the env but pyvenv.cfg's home names the build path (restore_env.sh rewrites that).
ln -sfn "../python/bin/python$PY_MINOR" "$V/bin/python"
rm -f "$V/.kvt-env-key"
"$V/bin/python" -I "$HERE/verify_env.py" "$WORK/proj"
say "env synced in $((SECONDS - T0)) s"

T0=$SECONDS
rm -rf "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR"
UNPACKED_KB=$(du -sk "$V" | cut -f1)
tar -C "$WORK" --owner=0 --group=0 --numeric-owner -cf - venv | zstd -q -T0 -9 -o "$WORK/$KEY.tar.zst"
SIZE=$(stat -c %s "$WORK/$KEY.tar.zst")
say "packed $((UNPACKED_KB / 1024)) MB -> $((SIZE / 1048576)) MB in $((SECONDS - T0)) s"

T0=$SECONDS
timeout 20 mkdir -p "$ENVS_DIR"
timeout 1800 dd if="$WORK/$KEY.tar.zst" of="$ENVS_DIR/$KEY.tar.zst" bs=16M conv=fsync status=none
[ "$(timeout 60 stat -c %s "$ENVS_DIR/$KEY.tar.zst")" = "$SIZE" ] || { say "upload size mismatch"; exit 1; }
{
  echo "key=$KEY"
  echo "size=$SIZE"
  echo "unpacked_kb=$UNPACKED_KB"
  echo "lock_sha256=$(sha256sum "$REPO/uv.lock" | cut -d' ' -f1)"
  "$V/bin/python" -I -c 'import sys, torch, transformers; print(f"python={sys.version.split()[0]}\ntorch={torch.__version__}\ntransformers={transformers.__version__}")'
  echo "built_at=$(date -u +%FT%TZ)"
  echo "built_on=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2> /dev/null | head -n 1)"
} > "$WORK/$KEY.manifest"
timeout 60 cp "$WORK/$KEY.manifest" "$ENVS_DIR/$KEY.manifest"
say "uploaded in $((SECONDS - T0)) s: $ENVS_DIR/$KEY.tar.zst"
rm -rf "$WORK"
