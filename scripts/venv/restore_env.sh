#!/bin/bash
# Restore the kvt Python environment for REPO's uv.lock into DEST (local disk; pod_setup uses $UV_PROJECT_ENVIRONMENT)
# with ONE sequential read of $ENVS_DIR/<key>.tar.zst, then verify it (installed versions vs uv.lock, CUDA matmul).
#
#   bash scripts/venv/restore_env.sh REPO DEST
#
# exit 0: DEST holds the exact env for the lock (verified), or, when no exact artifact exists, the newest (built_at) as
#         a SEED (then `uv sync` downloads only the packages the lock changed), or DEST already held a working env
#         (left as is: `uv sync` updates it in place).
# exit 1: nothing usable; DEST is untouched and the caller's `uv sync` builds from scratch.
# Always run `uv sync --locked --extra scorers` afterwards: it installs the editable kvt project (not in the artifact)
# and is a seconds-long no-op check for everything else.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/lib.sh"
[ $# -eq 2 ] || { echo "usage: restore_env.sh REPO DEST" >&2; exit 2; }
REPO=$(cd "$1" && pwd) || exit 2
DEST=$2
case "$DEST" in /*) ;; *) echo "DEST must be absolute" >&2; exit 2 ;; esac
KEY=$(env_key "$REPO")

if [ -e "$DEST" ] && "$DEST/bin/python" -I -c '' 2> /dev/null; then
  say "$DEST exists ($(cat "$DEST/.kvt-env-key" 2> /dev/null || echo "not from an artifact")); uv sync keeps it current"
  exit 0
fi
command -v zstd > /dev/null || { say "zstd not installed"; exit 1; }

MODE=exact
MAN="$ENVS_DIR/$KEY.manifest"
if ! timeout 20 test -s "$MAN"; then
  MODE=seed
  # the newest seed by its manifest's built_at (mtimes on the volume are not reliable)
  MAN=$(timeout 20 grep -H '^built_at=' "$ENVS_DIR"/kvt-env-py"$PY_MINOR-$(uname -m)"-*.manifest 2> /dev/null \
    | sort -t= -k2 | tail -n 1 | cut -d: -f1)
  [ -n "$MAN" ] || { say "no env artifact in $ENVS_DIR"; exit 1; }
fi
AKEY=$(basename "$MAN" .manifest)
ART="$ENVS_DIR/$AKEY.tar.zst"
SIZE=$(manifest_get size "$MAN")
NEED_KB=$(manifest_get unpacked_kb "$MAN")
[ "$(timeout 20 stat -Lc %s "$ART" 2> /dev/null)" = "$SIZE" ] || { say "$ART missing or not $SIZE bytes"; exit 1; }
mkdir -p "$(dirname "$DEST")"
FREE_KB=$(df -Pk "$(dirname "$DEST")" | awk 'NR == 2 {print $4}')
[ "$FREE_KB" -gt $((NEED_KB + 1048576)) ] || { say "need $((NEED_KB / 1048576 + 1)) GB free next to $DEST"; exit 1; }

say "$MODE restore of $AKEY ($((SIZE / 1048576)) MB) into $DEST"
T0=$SECONDS
TMP="$DEST.restore"
rm -rf "$TMP" && mkdir -p "$TMP"
if ! timeout 1800 zstd -dcq < "$ART" | tar -x --no-same-owner -C "$TMP"; then
  rm -rf "$TMP"; say "extract failed"; exit 1
fi
rm -rf "$DEST" && mv "$TMP/venv" "$DEST" && rmdir "$TMP"
# The only absolute path in the env: pyvenv.cfg's home (bin/python is a relative link to the bundled CPython).
sed -i "s|^home = .*|home = $DEST/python/bin|" "$DEST/pyvenv.cfg"
say "extracted in $((SECONDS - T0)) s"

if [ $MODE = seed ]; then
  "$DEST/bin/python" -I -c 'import sys; print(sys.version.split()[0])' > /dev/null || { say "seed python broken"; exit 1; }
  echo "seed $AKEY" > "$DEST/.kvt-env-key"
  say "WARNING: seeded from $AKEY, not $KEY (uv.lock changed; uv sync applies the delta from slow PyPI)."
  say "WARNING: refresh the artifact once: bash scripts/venv/build_env_artifact.sh"; exit 0
fi
T0=$SECONDS
"$DEST/bin/python" -I "$HERE/verify_env.py" "$REPO" || { say "verification FAILED"; exit 1; }
echo "exact $KEY" > "$DEST/.kvt-env-key"
say "verified in $((SECONDS - T0)) s: $KEY"
