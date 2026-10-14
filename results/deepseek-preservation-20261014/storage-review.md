# DeepSeek host storage preservation review

Observed 2026-10-14 20:12–20:14 UTC on `209.20.157.40`. Read-only metadata inspection; **no backup, deletion, mount change, process change or service change performed by this review**. Sources: [storage metadata](storage-metadata.json), [file classification](storage-classification.json), [preservation manifest](storage-preservation-manifest.json), [parent preflight](preflight.json).

## Preserve before any cleanup

The bulk is research state, not just downloaded models. Preferred coverage is **all nonhidden research directories and research files directly under `/home/ubuntu`, plus `/opt/deepseek-gateway`**, preserving relative layout, symlinks and hardlinks. The manifest enumerates observed project roots and home-top-level file names. Do not follow the home shared-volume symlink into the backup destination or copy provider/SSH credentials as if they were experiment artifacts.

The workstation's reported ~87GiB free space cannot hold this multi-terabyte collection. Preserve bulk data directly into the mounted provider volume, with compact evidence/manifests copied locally. A local summary or checkpoint hash does not substitute for saving actual tensor bytes.

### Highest-priority research trees

- **`cross-family-scale72-20261003`: 1,787.41GiB allocated.** Approximately **83 checkpoint files, 210.49GiB logical**, and **6,912 capture files, 1,425.40GiB logical**, plus source revisions, generated datasets, protocol manifests, intermediate diagnostics, held-out evaluations and logs. Campaign-v11 train contains 23.59GiB checkpoints and 211.18GiB captures; campaign-v5 train contains 13.11GiB checkpoints and 211.18GiB captures. Capture regeneration would require the exact models, data, seeds, code and expensive compute. Preserve all campaign versions, even failed/partial versions, unless a subsequent explicit deduplication verification proves equivalence. Its `models/` is separately ~150.4GiB of public Llama8B/Qwen72B weights; runtime directories are ~173MiB each.
- **`qwen-ministral-long-context-20261007`: 298.73GiB allocated.** **245.55GiB under `runs/`**, mostly **241 saved `.pt` checkpoints (~245.47GiB logical)** from joint/residual/position-coverage/lower-LR experiments. These are unique experiment candidates, not the 51.98GiB public `models/blobs` cache. Preserve data prep, natural-data/public-data, source revisions, all run manifests and metrics. Runtime ~0.75GiB is recreatable only after requirements/pins and local patches are saved.
- **`dense-ladder-20261008`: 297.19GiB allocated.** Pilot-v003 **32.86GiB**, pilot-v004 **135.93GiB**: trained adapters plus generated calibration/evaluation activation caches. These campaign `caches/` directories are important research data and must **not** be caught by generic cache-exclusion rules. `model-cache/` is a distinct **128.39GiB public-model cache**. File enumeration finds 48 checkpoint and 4,745 capture paths; summed logical bytes exceed allocated du totals, consistent with hardlinks/sparse files. Preserve links (`rsync -H` or equivalent); do not infer duplicate content solely from names.
- **`dense-latent-replication-20261008`: 120.35GiB allocated.** Full campaign **18.53GiB**, six-direction engineering **35.15GiB**, engineering-v002 **5.65GiB**. Classification identifies **30 checkpoints (~58.37GiB logical)**, including current `campaign-full-v001/pairs/qwen3-4b-to-14b/latest.pt` **4,043,271,557 bytes**. Preserve all phase-final/latest checkpoints, optimization state, protocol/config JSON, source-v001…v006, prepared data-v002…v004 and raw evaluation records. Other agents own writer/quiescence status. Public models are in `cache/hub/models--...` and `pinned-models/`; runtime ~7.06GiB. `cache/datasets/` (~1.59GiB) and hub dataset snapshots contain exact upstream training/evaluation material, worth preserving for reproducibility even if redownloadable.
- **`onetriangle-model-images-20261010`: 150.54GiB allocated.** Public-model cache **131.45GiB**; **handoff 19.07GiB** includes `llama8b-to-qwen72b-step512.pt` **2,814,780,726 bytes** and other packaged handoff content. Preserve handoff plus mapped-v2, sparse-build-v1, qwen14b-cpu, build metadata/source/checksums; do not assume everything under “model-images” is public weights.
- **`onetriangle-qwen-generalization-20261004`: 17.09GiB.** `weights/best.pt` **2,251,823,395 bytes**, 14.91GiB Nemotron data, raw results/no-context-results, exact source/demo implementation. Preserve checkpoint and data provenance.
- **`onetriangle-inference-endpoint-20261007`: 8.67GiB.** Runtime-vllm031 **8.10GiB**; runs **0.56GiB**, including **64 exchange-layer safetensors (~0.55GiB)**. Preserve exchange/cache handoff records, results and code; classify runtime as recreatable only after saving pins/patches.
- **Small trees and top-level files:** preserve `deepseek_latency_campaign`, `deepseek_kv_transfer_campaign`, `deepseek_ssm_campaign`, `deepseek_fullkv_image`, `deepseek_fullkv_patch`, batch-token experiments, `dense-kv-ablation-20261009`, `musique-structured-calibration-v1`, `onetriangle-recovery`, `deepseek-gateway-65321b3`, `apps/onetriangle`, and the benchmark JSON/log/script/service snapshots at home top level. Small size does not mean low scientific value. Some service/config snapshots could contain operational secrets; archive with appropriate access control and avoid publishing their contents without review.

Counts and “logical” byte totals are metadata classifications, not checksum-verified distinct content. Live files may change while campaigns run. Allocated du sizes and logical file sizes should not be summed together.

## Backup destination

`/lambda/nfs/host-deepseek-flash` is already mounted:

- Source/volume identity: **`8bda2cef-42ed-4795-95a0-2521e0ed8885`**.
- Filesystem: **virtiofs**, options **rw,nosuid,nodev,relatime**.
- Owner/mode: **ubuntu:ubuntu, drwxr-xr-x**.
- Advertised available: **1,968,234,261,643,264 bytes**, approximately 1.75PiB; reported used0 in preflight and initial top-level listing empty.

This is ample *reported* capacity, but provider quotas and write success have not been verified by this read-only worker. The backup owner should create a distinct dated destination, confirm writeability/real quota, preserve metadata, then verify coverage and content before permitting deletion. Do not mistake a successful mount query for a completed backup or independent off-provider copy.

## Hidden home paths

A bounded size check found `.cache` **6,256,373,760 allocated bytes**: ~5.17GiB pip downloads, ~0.46GiB HuggingFace cache, ~0.20GiB uv packages, plus tiny compiler/plot caches. `.humming` is only a tmp/lock tree; `.local` is ~0.60GiB provider Jupyter/pipx, Node and uv runtimes; `.config` is small vLLM/uv/shell/network configuration. No large hidden research checkpoint directory was identified. Preserve the HuggingFace snapshot/revision metadata and research-relevant environment/configuration before dropping recreatable caches; keep SSH/provider credentials separate. [Hidden directory sizes](hidden-storage-sizes.txt)

## Outside home

- `/dev/shm/onetriangle-qwen-cache`: **81,940,004,864 allocated bytes (~76.31GiB)**. Hub metadata identifies only public **Qwen3-8B and Qwen3-32B** caches; almost all space is model blobs. Retain exact refs/snapshot/trees/config provenance; the blobs appear redownloadable. No named research-capture tree was found under `/dev/shm` in the bounded scan.
- Other `/dev/shm` entries are CUDA/PyTorch/Podman shared-memory objects, semaphores and old `psm_*` allocations. Names alone do not prove their purpose or freshness. They are live-runtime IPC, not a verified durable research archive; process ownership is a separate service/cleanup responsibility.
- **`/opt/deepseek-gateway`** contains custom gateway source, tests, Dockerfile, lockfile, ops scripts and `ops/deepseek-optimization-results-20260821.md`. Preserve this tree. Docker gateway reports **no bind/volume mounts**; absence of mounts does not prove its writable layer has no unique data—service reviewer should check `docker diff` if container deletion is planned.
- `/root` inspected to depth2 contains baseline SSH, shell, snap and Docker credential/buildx metadata; no research tree found. Do not copy credential data into research evidence. `/srv` is empty in the bounded listing.
- Preflight reports ~77GiB containerd overlay snapshots and ~28GiB content store. These are largely image/runtime candidates, but preserve custom image recipes/tags/digests or export locally built images before treating them as disposable. No image deletion authorized by this read-only review.

## Verification required before deletion

1. Quiesce or snapshot active writers, copy the explicit full research scope, then perform a final sync after writes stop. Preserve partially completed experiment records and resumable checkpoints.
2. Record every copied relative path, type, size and checksum for unique research files, plus model/revision/dependency metadata. Verify destination reads/checksums against source; resolve changed/missing/unreadable entries.
3. Preserve symlinks without following them and preserve hardlinks. Keep the external backup mount outside traversal/deletion scopes.
4. Confirm coverage of `/opt/deepseek-gateway`, top-level home files and any custom container state, not just the seven largest project directories.
5. Only after verification should the cleanup owner remove originals. This review itself provides **no completed-backup certificate**.
