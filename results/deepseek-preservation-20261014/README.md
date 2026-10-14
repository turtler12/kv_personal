# DeepSeek host preservation — in progress

User authorized cleaning `deepseek_host` only after saving important data, then explicitly approved `/lambda/nfs/host-deepseek-flash/preserved-deepseek-host-20261014` for a private research archive and a consistent OneTriangle database backup. SSH keys and service credentials are excluded. The user subsequently approved the app/gateway backup and expiration of 20 temporary GPU sessions. The campaign stopped gracefully after its latest checkpoint was SHA-256 verified; all three experiment GPU servers stopped. All eight GPUs were observed at 0 MiB with no compute processes. Persistent-file cleanup is handled by the conditional job described below; app services and tunnels remain active pending a separate automatic-review-required shutdown approval.

## Saved and verified so far

- Completed experiment counts and intermediate progress are captured in [research-summary.md](research-summary.md) and [research-summary.json](research-summary.json), extracted from the timestamped campaign inspection. These are historical observations, not live process status.
- OneTriangle's initial SQLite snapshot was created using the online backup API. `PRAGMA integrity_check` returned `ok`; its SHA-256 and creation time are in [backup-live-status.json](backup-live-status.json). Database contents remain private on the approved volume, outside Git. A final snapshot is required after application writers stop.
- A random 1 MiB write/fsync/read test compared source and destination SHA-256 successfully. The backup directory is mode 0700 on the separate shared filesystem with source UUID `8bda2cef-42ed-4795-95a0-2521e0ed8885`. This does not establish future provider retention or completion of the bulk archive.

## Running copy and conditional cleanup

The original serial copy unit was replaced by the eight-worker `codex-preserve-deepseek-parallel-20261014.service` on `ubuntu@209.20.157.40`, independently of the SSH connection. [Parallel copy implementation](copy_parallel_backup.py). [Exact script](copy_research_backup.py), [initial scope](backup-copy-plan.json), and [last observed status](backup-live-status.json) are preserved here. It does not stop processes, delete originals, or claim a verified final backup.

Private remote archive layout:

- `files/home/ubuntu/<research-project>/`: copied research trees, preserving symlinks and within-tree hardlinks.
- `private-database/onetriangle-initial.db`: consistent initial database snapshot.
- `control/status.json`: phase, current root, completed roots and errors.
- `control/copy-*.log`: rsync progress and transfer statistics.
- `control/database-initial.json`, `control/write-read-verification.json`: integrity receipts.

Roughly 2.7 TiB of research storage was inventoried. **The initial job is intentionally incomplete coverage:** credentials, Git metadata, archives and ordinary database files are excluded pending separate classification. A second copy-only unit, `codex-preserve-deepseek-supplement-20261014.service`, copies and SHA-256 verifies 84 explicitly listed research files and reviewed archives; see [its exact allowlist/script](copy_supplement_backup.py). The user subsequently approved app/gateway preservation; `codex-preserve-deepseek-apps-20261014.service` completed that credential-excluded copy. Its [implementation](copy_app_backup.py) is saved. App originals remain in place; final app quiescence, database snapshot and verification are still pending explicit service-shutdown approval. Public model blobs in `/dev/shm` are regenerable; pinned model revisions are recorded in the service review. Do not delete any original based on initial-copy completion alone.

The credential-path review is [recorded here](credential-exclusions.json). It distinguishes public certificates and test fixtures from credential files; an unresolved test-token file is conservatively excluded. The scan is bounded and does not establish every possible credential format is absent.

## Conditional research cleanup job

`codex-finalize-deepseek-research-20261014.service` runs [this reviewed orchestrator](finalize_research_backup.py). It waits for research copy completion, rechecks source writers and filesystem boundaries, performs a final sync, and uses [the reviewed verifier](verify_preserved_root.py) to independently SHA-256-check every eligible file before unlinking verified originals. Seventeen temporary-tree regression tests passed, including content mutation and symlink replacement. App and `/opt` directories, credentials and excluded/unbacked files are retained. Full manifests and deletion journals remain private under archive `control/`. A failure stops further deletion; do not infer complete cleanup merely because the unit was launched.

The last observation was **2026-10-14T20:54:02.249932+00:00**: research copy phase `parallel_initial_copy`; conditional cleanup phase `waiting_for_copy`. Check remote status for newer state.

The stopped 4B→14B evaluation contains **549 parseable rows**, zero JSON parse errors; [final partial-result checksum](final-partial-evaluation.json). Its reported `InterruptedError` is the expected resumable shutdown, not a completed benchmark or new scientific failure. [Shutdown/checkpoint/GPU evidence](post-stop-observation.json).

## Remaining host cleanup beyond the running research job

The conditional job covers only the 18 research trees. It does not remove app directories, `/opt/deepseek-gateway`, home-level research files, Docker/containerd images, `/var/lib/deepseek` or `/dev/shm/onetriangle-qwen-cache`. These remain outstanding; do not call the host fully cleaned after the research job alone completes. The [public-cache inventory](regenerable-cache-inventory.json) records pinned model/kernel revisions and config checksums: 166.52 GiB on disk and 76.31 GiB in shared memory. Custom container images need preservation or complete reconstruction evidence before removal; keep provider container infrastructure.

## Remaining completion checks

1. Finish coverage classification and supplementary copies; preserve or explicitly account for every original artifact, archive, symlink dependency and excluded file. Credential originals remain in place.
2. The user approved expiration of the 20 temporary in-memory GPU sessions; they have expired. Their previous limitation remains documented: filesystem backup cannot reconstruct them. Obtain the pending explicit approval before stopping the listed app/gateway/tunnel services.
3. Gracefully quiesce research/application writers using the reviewed controller shutdown path, then perform a final copy and consistent database snapshot. Keep provider SSH, Jupyter, NVIDIA/CUDA and networking intact.
4. Independently compare complete file coverage, sizes, SHA-256 hashes and symlink targets. Resolve copy errors, changed files and missing dependencies before any deletion. Verify archive accessibility from a fresh connection.
5. Clean only verified, explicitly scoped original research paths and custom services; never delete or detach the preservation volume during cleanup. Save a final receipt and restoration directions.

[Campaign stop/resume review](campaign-review.md), [service/session preservation review](service-review.md), [storage inventory](storage-preservation-manifest.json). These reviews predate final backup and do not prove a checkpoint restore has been tested.
