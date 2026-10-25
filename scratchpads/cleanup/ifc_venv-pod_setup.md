# ifc: prebuilt venv restore hook for scripts/pod_setup.sh (from the venv agent)

What: in step 3 of `scripts/pod_setup.sh`, restore the prebuilt env artifact before the existing `uv sync` runs. Use the
same uv network settings as `scripts/venv/lib.sh` for the fallback download path. Details are in `scripts/venv/README.md`.

Why: today `uv sync` downloads torch and the nvidia-* wheels (about 4 GB) from PyPI / download.pytorch.org and sometimes
stalls. The artifact `$KVT_DURABLE/envs/kvt-env-py3.12-x86_64-<sha256(uv.lock)[:16]>.tar.zst` (3.1 GB) is ONE
sequential /workspace read. Measured on the 4090 pod, the whole venv step took 21 s: restore 18 s, verify 2 s,
`uv sync` 0.7 s (it only builds the editable kvt). Even when the lock changed, `uv sync` downloads only the delta
(seeded from the newest older artifact). With no artifact at all, nothing changes compared with today.

Proposed diff (step 3; replace the existing `UV_CACHE_DIR=... uv sync` line):

```bash
# Prebuilt env for this uv.lock: one sequential /workspace read (~20-30 s), no PyPI. uv sync below then only installs the
# editable kvt (or the lock delta if the artifact is for an older lock, or everything if there is no artifact).
bash "$CHECKOUT/scripts/venv/restore_env.sh" "$CHECKOUT" "$UV_PROJECT_ENVIRONMENT" > "$LOGS/venv_restore.log" 2>&1
say "venv restore rc=$?: $(tail -n 1 "$LOGS/venv_restore.log")"
UV_CACHE_DIR="$KVT_HOT/_hot/uv-cache" UV_CONCURRENT_DOWNLOADS=16 UV_HTTP_TIMEOUT=60 UV_HTTP_RETRIES=5 \
  uv sync --locked --extra scorers > "$LOGS/venv.log" 2>&1
```

Nothing else changes. The rc of restore_env.sh is informational: 0 means exact/seed/existing env, 1 means no
artifact, so the full sync runs. The existing `VENV_RC` check and the torch print after it stay as they are.

Optional (lead's call): when the restore log says "seeded from" or "no env artifact", publish an artifact for the new
lock. Run it on ONE pod, as the only /workspace writer, after setup (it needs about 11 GB free on /root):

```bash
bash "$CHECKOUT/scripts/venv/build_env_artifact.sh"
```

I left this out of pod_setup on purpose: during setup, `kvt restore` is the single /workspace reader, and an automatic
build would add a 3 GB writer next to it.

Update the step-3 comment in the header to: "restore the prebuilt env artifact (scripts/venv), then uv sync --locked
(+ the "scorers" extra) ...".
