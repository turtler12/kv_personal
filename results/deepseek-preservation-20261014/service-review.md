# DeepSeek host service and persistence preservation review

Read-only SSH audit of **209.20.157.40**, 2026-10-14 ~20:12–20:16 UTC. No service stopped/restarted, no remote files written/deleted, no other host accessed. This is a preservation checklist and evidence, **not a claim that backup or cleanup is complete**.

## Critical: 20 live KV sessions are not captured by a filesystem backup

Port 8780 reports **20 sessions / 1,452,130,304 cache bytes**. Deployed `engine.py` stores `CacheSession` objects in an in-process `self._sessions` dictionary; each holds model alias, complete input IDs, K/V tensor pairs and context/token hashes. The deployed API exposes prefill/transfer/decode/delete plus health/models/results and chat. No session-list/export/persist/import endpoint was found. No export or process instrumentation was attempted.

The endpoint event file `/home/ubuntu/onetriangle-inference-endpoint-20261007/runs/http-events/events.jsonl` has 1,147 rows: 1,081 chat completions, 15 prefills, 18 transfers, 20 decodes and 13 deletes. Replaying created/deleted IDs reconstructs **exactly 20 sessions and 1,452,130,304 bytes**, matching health: **11 Qwen8B prefill sessions + nine Qwen32B transferred sessions**. This strongly reconciles the logs to current state; actual in-memory IDs cannot be listed through the observed API.

**Events are insufficient to rebuild those caches:** prefill events contain context SHA, token SHA and counts, but no original document text or complete input token IDs. Decode events contain suffix token IDs/generated outputs; transfer events bind source IDs and mapper metadata. Chat-completion events record model/usage/mode/timing but do not log prompts or generated chat text. Matching original prefixes might exist in other historical test artifacts, but no complete all-20 prefix mapping was established. Filesystem/shared-memory backup does not preserve CUDA tensor sessions. Stopping the process would lose them; do not report “all state preserved” without addressing this gap.

Evidence: [event reconciliation](session-reconciliation.json), [logging and cache structure](data-boundaries.json), [deployed route/engine hashes](persistence-metadata.json). No user text or PII is printed in these evidence files.

## Live deployment and GPU allocation

- **8780, PID3391547, GPUs0–2:** Qwen3-8B source on GPU0 (17,183 MiB); Qwen3-32B target on GPUs1–2 (38,409/33,321 MiB). Live mapped edge loaded. Parent `gpu_job.py` PID3391537 under flock PID3391533. Cwd `/home/ubuntu/onetriangle-inference-endpoint-20261007`; run directory `runs/server-llama70-restore-v2` is historical naming, not a Llama identity.
- **8776, PID2509666, GPUs4–6:** Qwen8B/Qwen32B demo, 17,965/33,545/33,563 MiB, no cached sessions, mapper declared but not loaded. Parent PID2509659; cwd `/home/ubuntu/onetriangle-qwen-generalization-20261004`.
- **8777, PID2518292, GPU7:** Qwen32B no-context target (64,149 MiB); Qwen8B source on CPU, no mapper or sessions. Parent PID2518288; same generalization cwd.
- All serving GPUs sampled at 0% utilization. **GPU3** runs dense-latent Qwen4B→14B job PID3797915 (~42,063 MiB, 75%) under gpu-job PID3797910 and multi-pair campaign PID3208322. Campaign preservation is a separate owner; controller may advance beyond a stopped child.
- Live model revisions: Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218`; Qwen3-32B `9216db5781bf21249d130ec9da846c4624c16137`.
- Serving mapper: `/home/ubuntu/onetriangle-qwen-generalization-20261004/weights/best.pt`. Python runtime: `/home/ubuntu/cross-family-scale72-20261003/runtime-v2/bin/python`. 8780 HF_HOME is `/dev/shm/onetriangle-qwen-cache`; archive shared-memory model assets or retain exact downloadable identities. Preserve both projects' deployed code and launch/run manifests, event logs, configs and mapper metadata alongside payload.

Evidence: [service/model/process snapshot](service-metadata.json), [allowlisted model config](persistence-metadata.json).

## Services, automatic restart and provider boundary

Custom app units to archive before any later retirement:

- `onetriangle-backend.service`: enabled, Restart=on-failure; uvicorn port8001. Current symlink resolves to `/home/ubuntu/apps/onetriangle/releases/34c2d9499979f51008fabbc713827da00abef82a`; archive release tree, symlink target and `shared/` configuration/data.
- `onetriangle-frontend.service`: enabled, Restart=on-failure; Node22.13.1 `server.mjs`, port4173. Archive code/build/lockfiles and launcher/runtime identity.
- `deepseek-gateway.service`: enabled, Restart=always; manages `deepseek-gateway` Docker container, image `deepseek-inference-gateway:latest`, uvicorn8080. Docker restart itself is “no”; systemd supplies restart. No bind mounts; read-only rootfs and tmpfs `/tmp`. Preserve source `/home/ubuntu/deepseek-gateway-65321b3`, image digest or image archive, unit and `/etc/deepseek-gateway.env` privately.
- `deepseek-v4.service`: **inactive but enabled**, Restart=on-failure. Docker/vLLM0.25.0, DeepSeek-V4-Flash-0731, fp8 KV, TP2/DP4, max131072, dspark7; archive unit and all `.bak*`/`.pre-*` variants for configuration history. Mounts point to `/var/lib/deepseek/huggingface` and `/var/lib/deepseek/vllm-cache`. No DeepSeek model currently loaded on GPUs.
- `cloudflared-deepseek-api.service`: enabled, Restart=always; config `/etc/cloudflared/deepseek-api.yml`, token-file `/etc/cloudflared/deepseek-api.token`. Token values not read into report; preserve privately with restricted permissions.
- `video-worker-tunnel.service`: enabled, Restart=always; SSH tunnel29443 to former GH200 worker. Archive unit, `/etc/inference/video-worker-known-hosts`, credential path `/home/ubuntu/.ssh/video_worker_tunnel` privately; do not disturb baseline SSH authorized_keys.
- Failed historical transient `deepseek-ssm-e01-v4.service` and `deepseek-ssm-e01-v5.service` are listed; capture transient unit metadata if retaining full historical deployment configuration. Earlier shorthand names without `e01` do not identify these units.
- No ubuntu/root crontab and no user timers found. System timers are provider/OS maintenance. Three demo servers are gpu_job-managed processes, not dedicated enabled app units; archive their full launch commands, environment allowlist and run records.

**Keep provider baseline:** `ssh`, NVIDIA/CUDA/persistence, `lambda-jupyter`, and normal `cloudflared` + updater. `/etc/cloudflared/config.yml` mixes custom path routes `^/ingomoney.*→4173`, `^/v1/.*→8080` with the default `localhost:7000` Jupyter route. Any later retirement must remove only custom route blocks and preserve the Jupyter route/credentials. `/etc/cloudflared/jupyter-tunnel.json` is provider credential material and must remain private. Do not delete all Cloudflare config or `.local`: provider Jupyter launches `/home/ubuntu/.local/bin/jupyter`.

## Persistent app data that is separate from experiment results

- Production database: `/home/ubuntu/apps/onetriangle/shared/data/onetriangle.db`, SQLite, 593,920 bytes at inspection. Read-only aggregate counts: **15 users, 50 audit events, zero conversations/messages/queued inference jobs**. No WAL sidecar present at this observation; future writes may create/change state. Use a consistent SQLite backup or quiesced final sync; copying a live file once is not by itself transaction-consistency evidence.
- Queued result storage path: `/home/ubuntu/apps/onetriangle/shared/queued-results`; archive even if currently empty.
- Shared backend/frontend env files, backend release `.env`, custom gateway env, Cloudflare API token and SSH tunnel key may contain credentials. Preserve in a restricted private backup, **not tracked repo metadata or public receipts**. This review records paths only, never credential values.
- DB schema covers users/auth sessions, companies, conversations/messages, billing, usage, queue and video records. Preserve app schema/migrations and versioned release with database so restoration can select the correct schema/application version.

## Required restoration bundle and unresolved gate

A restorable disk deployment needs: both serving projects and mapper payload; live model IDs/revisions and `/dev/shm` cache or reproducible model downloads; runtime lockfiles/source; app release+shared database/results/config; custom service unit files and historical variants; gateway source+image; restricted credentials/config; launch and serving event records; exact hashes/manifests of copied files. Maintain secrets outside Git. Preserve active campaign checkpoint/output state separately before its controller/worker stops.

**Unresolved:** the 20 in-memory KV sessions lack a supported export and complete source-text logging. Disk history cannot prove reconstruction of them. Root must keep this limitation explicit before deciding cleanup; this audit did not alter APIs, attach to the process, or stop anything. Shared NFS preservation is handled separately and no external volume was changed.
