# DeepSeek host conditional cleanup plan — NOT EXECUTED

Scope: **209.20.157.40 only**. Prepared from the read-only service/persistence audit and a bounded symlink inspection on 2026-10-14. User approved private research/database backup **excluding SSH and service credentials**. Original credentials must stay on the host, unchanged; this plan does not authorize copying, deleting, or revoking them. Root owns backup verification and any subsequent execution decision.

## Gates before stopping processes or deleting data

1. Verify research copy at `/lambda/nfs/host-deepseek-flash/preserved-deepseek-host-20261014` against the source allowlist and exclusions, with successful transfer receipts, sizes and content hashes for unique checkpoints/data. Do not treat a directory existing as backup completion. Record files skipped because they changed, exclusions and unresolved symlinks. Preserve source until final stable verification.
2. **Unresolved approval/preservation gate: 20 live KV sessions.** Port8780 currently reports 20 sessions /1,452,130,304 bytes. Event replay matches counts and bytes, but original prefix text/full input IDs are absent; no export API was found. A filesystem or `/dev/shm` backup does not preserve CUDA sessions. Do not stop PID3391547 or its parents, restart its runtime, reset GPUs, or describe all state as saved until root resolves this explicit loss decision or obtains a verified supported preservation method. See [service review](service-review.md), [session reconciliation](session-reconciliation.json).
3. Confirm app backup scope separately: the research-only initial roots in [copy plan](backup-copy-plan.json) do not include `/home/ubuntu/apps/onetriangle`. Application code/builds, shared database/results and migration version must be preserved or retained in place before any app-tree removal. Credential exclusions still apply.
4. Re-identify every PID, parent, command, cwd, GPU UUID and unit immediately before acting; PIDs below are observations, never a blind kill list. Confirm no unrelated new work exists. All shutdown actions remain conditional, not executed by this review.

## Exact service/process allowlist for a later authorized stop

- `onetriangle-backend.service`: PID3724143, uvicorn8001; Restart=on-failure; working directory `/home/ubuntu/apps/onetriangle/current/backend`.
- `onetriangle-frontend.service`: PID3724216, Node4173; Restart=on-failure; cwd `/home/ubuntu/apps/onetriangle/current`.
- `deepseek-gateway.service`: PID2259843 manages Docker container `deepseek-gateway`; Restart=always at systemd level. Container itself has no restart policy and no persistent mount. Preserve source `/home/ubuntu/deepseek-gateway-65321b3` and exact image identity before later removal.
- `cloudflared-deepseek-api.service`: PID516607; Restart=always. Custom tunnel config/token paths remain in place because credentials are excluded from backup authorization.
- `video-worker-tunnel.service`: PID1237381; Restart=always; tunnel29443 to retired GH200 worker. Preserve its SSH key and known-host file, stop only the unit if authorized; do not touch the other host.
- `deepseek-v4.service`: inactive but enabled; Restart=on-failure. Disable automatic future launch if retiring experiments, retaining its unit/config history until archived. It is not the currently loaded GPU model.
- Historical transient units `deepseek-ssm-e01-v4.service` and `deepseek-ssm-e01-v5.service`: failed; capture exact transient unit metadata first, then retire failed state only if part of final cleanup.
- Dense-latent controller **3208322**, gpu-job parent **3797910**, worker **3797915**: Qwen4B→14B campaign on GPU3. Stop the controller's ability to advance and then gracefully settle the worker under the campaign owner's verified shutdown procedure; stopping only the worker is insufficient. No checkpoint consistency claim until the writer has exited and final copy is checked.
- Old demo8776: gpu_job parent **2509659**, server **2509666**, GPU4–6, cwd `/home/ubuntu/onetriangle-qwen-generalization-20261004`, run `runtime/server-run-v3`.
- No-context demo8777: gpu_job parent **2518288**, server **2518292**, GPU7, same cwd, run `runtime/no-context-server-run-v3`.
- Live chat8780: flock parent **3391533**, gpu_job **3391537**, server **3391547**, GPUs0–2, cwd `/home/ubuntu/onetriangle-inference-endpoint-20261007`, run `runs/server-llama70-restore-v2`. **Do not stop before gate2.** The name contains llama70 but live model identity is Qwen8B→32B.

No ubuntu/root crontab or user timers were found. System timers are baseline maintenance. No separate auto-restart contract was established for gpu_job demo parents; stop their actual process trees rather than assuming a service manages them. Full original evidence: [service metadata](service-metadata.json).

## Quiescence and final consistent backup sequence

1. Complete the initial non-destructive bulk copy while writers run; record it as provisional. Preserve logs, source/config and all partial checkpoints, not just a success marker.
2. Once gates and stopping authority are resolved, close custom ingress and stop app backend/queue writers, custom demo servers and campaign orchestration gracefully. Wait for in-flight work to settle; do not discard a partial scientific result or claim it was completed. Keep provider SSH/Jupyter active throughout.
3. Confirm no writer holds the selected research files, database or queued-results storage. Record stopped state and last progress; run final incremental copy of completed/partial research outputs and serving event logs. Verify immutable final copies against source before removal. If writers cannot quiesce, retain the source and report backup limits.
4. Production SQLite: `/home/ubuntu/apps/onetriangle/shared/data/onetriangle.db`; snapshot using the SQLite backup API with a read-only source connection into the private backup destination, or a correctly quiesced file copy including any WAL state. Verify copied database integrity and schema/table counts. Recheck sidecars at final time; none were present during the earlier snapshot, which is not a future guarantee. Preserve `/home/ubuntu/apps/onetriangle/shared/queued-results` and release/migration lineage. Prior aggregate counts:15 users,50 audit events,0 conversations/messages/queued jobs.
5. Only after a final manifest proves preservation may root derive a deletion allowlist from backed-up roots. Reject mount roots, nested mountpoints and symlink ancestors; use one-filesystem deletion without dereferencing symlinks. Never delete the NFS backup destination or its mount. Credential-excluded files are **retention islands**, not deletable omissions.

## Credential and baseline retention boundaries

Keep original `/home/ubuntu/.ssh` (authorized_keys, identities, tunnel key), `/etc/deepseek-gateway.env`, `/etc/cloudflared/deepseek-api.token`, `/etc/cloudflared/jupyter-tunnel.json`, app `shared/backend.env`, `shared/frontend.env`, release `.env` files and any other credential-bearing files excluded from backup. Do not recursively delete their enclosing directories. Keep credential values out of Git, command output, manifests and this report. File metadata/path references are sufficient.

Preserve OS, `/usr`, NVIDIA/CUDA/driver/fabric/persistence components, network, SSH, provider Jupyter, provider `cloudflared.service`, updater and provider credential/config. Provider Jupyter uses `/home/ubuntu/.local/bin/jupyter`; do not delete `.local` wholesale. Normal Cloudflare config `/etc/cloudflared/config.yml` mixes custom `^/ingomoney.*→4173` and `^/v1/.*→8080` routes with default `localhost:7000`. A later approved route edit must remove only retired custom route blocks, preserving the7000 baseline, hostname and provider credentials. The separate API tunnel is custom, but its secret token remains retained.

## Symlink and runtime dependencies for restoration

Bounded read-only inspection covered eight serving/research/app roots to depth7, excluding `.git`, `node_modules`, `site-packages`, `__pycache__`. It found these external runtime dependencies; it is not an exhaustive tensor/package symlink proof:

- Fifteen Python links in dense-latent `runtime`, endpoint `runtime-vllm031`, Qwen–Ministral `runtime`, scale72 `runtime` and `runtime-v2` resolve to **`/usr/bin/python3.10`**. Preserve base interpreter/OS and lockfiles; copying a venv symlink alone is not a standalone runtime.
- Nine links across three OneTriangle backend release environments resolve to **`/home/ubuntu/.local/share/uv/python/cpython-3.14.2-linux-x86_64-gnu/bin/python3.14`**. Preserve this external interpreter, or archive/rebuild the exact runtime with the application's `uv.lock`; do not remove it as an unrelated cache.
- Current app release is **`34c2d9499979f51008fabbc713827da00abef82a`**; `/home/ubuntu/apps/onetriangle/current` points into `releases/`. Preserve link and resolved release plus shared data/config. Frontend service uses **`/home/ubuntu/.local/node-v22.13.1/bin/node`**, an external runtime dependency that must remain/rebuild exactly.
- GPU demos use **`/home/ubuntu/cross-family-scale72-20261003/runtime-v2/bin/python`**, outside their own serving project trees. Deleting scale72 without preserving its runtime dependencies breaks restored demo launch commands.
- 8780 model cache is **`/dev/shm/onetriangle-qwen-cache`**, outside research home roots. Its shared-memory files require separate preservation or exact public-model reconstruction. They do not contain the engine's live GPU session tensors.
- Active mapper is **`/home/ubuntu/onetriangle-qwen-generalization-20261004/weights/best.pt`**, shared by live8780 and declared8776. Preserve payload, hash, mapper metadata and deployed engine implementation together.
- Pinned live models: Qwen/Qwen3-8B revision **`b968826d9c46dd6066d109eabc6255188de91218`**; Qwen/Qwen3-32B revision **`9216db5781bf21249d130ec9da846c4624c16137`**. Preserve tokenizer/config/model identities as well as checkpoint files. Exact model placements are in [metadata](service-metadata.json).
- Inactive DeepSeek deployment specifies **vllm/vllm-openai:v0.25.0**, DeepSeek-V4-Flash-0731, TP2/DP4, fp8 KV and dspark7; model/cache mounts `/var/lib/deepseek/huggingface` and `/var/lib/deepseek/vllm-cache` are outside home backup roots. The gateway image `deepseek-inference-gateway:latest` is not an immutable pin; retain its inspected image digest or privately save it if restoring the exact build matters.

## Completion evidence required after any later execution

Two spaced `nvidia-smi` samples, no experiment compute processes, relevant custom services inactive/disabled and no auto-relaunch; all provider baseline services healthy; local source deletions exactly reconcile to verified backup manifests; database snapshot integrity verified; retained credentials and external runtimes documented; disk usage measured; backup NFS data untouched. Explicitly report whether live KV sessions were preserved or intentionally discarded under resolved authority. **This plan alone clears none of those completion gates.**
