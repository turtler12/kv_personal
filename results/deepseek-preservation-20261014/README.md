# DeepSeek host preservation — in progress

User authorized cleaning `deepseek_host` only after saving important data, then explicitly approved `/lambda/nfs/host-deepseek-flash/preserved-deepseek-host-20261014` for a private research archive and a consistent OneTriangle database backup. SSH keys and service credentials are excluded. **No host cleanup or process shutdown has occurred in this phase.**

## Saved and verified so far

- Completed experiment counts and intermediate progress are captured in [research-summary.md](research-summary.md) and [research-summary.json](research-summary.json), extracted from the timestamped campaign inspection. These are historical observations, not live process status.
- OneTriangle's initial SQLite snapshot was created using the online backup API. `PRAGMA integrity_check` returned `ok`; its SHA-256 and creation time are in [backup-live-status.json](backup-live-status.json). Database contents remain private on the approved volume, outside Git. A final snapshot is required after application writers stop.
- A random 1 MiB write/fsync/read test compared source and destination SHA-256 successfully. The backup directory is mode 0700 on the separate shared filesystem with source UUID `8bda2cef-42ed-4795-95a0-2521e0ed8885`. This does not establish future provider retention or completion of the bulk archive.

## Running copy

The copy-only systemd unit `codex-preserve-deepseek-20261014.service` runs on `ubuntu@209.20.157.40`, independently of the SSH connection. [Exact script](copy_research_backup.py), [initial scope](backup-copy-plan.json), and [last observed status](backup-live-status.json) are preserved here. It does not stop processes, delete originals, or claim a verified final backup.

Private remote archive layout:

- `files/home/ubuntu/<research-project>/`: copied research trees, preserving symlinks and within-tree hardlinks.
- `private-database/onetriangle-initial.db`: consistent initial database snapshot.
- `control/status.json`: phase, current root, completed roots and errors.
- `control/copy-*.log`: rsync progress and transfer statistics.
- `control/database-initial.json`, `control/write-read-verification.json`: integrity receipts.

Roughly 2.7 TiB of research storage was inventoried. **The initial job is intentionally incomplete coverage:** credentials, Git metadata, archives and ordinary database files are excluded pending separate classification. A second copy-only unit, `codex-preserve-deepseek-supplement-20261014.service`, copies and SHA-256 verifies 84 explicitly listed research files and reviewed archives; see [its exact allowlist/script](copy_supplement_backup.py). App source/shared files and `/opt/deepseek-gateway` remain untouched pending a separate scope decision. Automatic approval review rejected their broad copy because they may include application/user data outside the approved research/database scope; an explicit approval question is pending. The narrower research-only supplement was approved and started. Public model blobs in `/dev/shm` are regenerable; pinned model revisions are recorded in the service review. Do not delete any original based on initial-copy completion alone.

The credential-path review is [recorded here](credential-exclusions.json). It distinguishes public certificates and test fixtures from credential files; an unresolved test-token file is conservatively excluded. The scan is bounded and does not establish every possible credential format is absent.

## Before cleanup

1. Finish coverage classification and supplementary copies; preserve or explicitly account for every original artifact, archive, symlink dependency and excluded file. Credential originals remain in place.
2. Resolve whether the 20 temporary in-memory GPU sessions may expire. They lack a supported export, and logged hashes cannot reconstruct their contents. **The user approved the backup destination and database scope; that answer does not authorize losing these sessions.**
3. Gracefully quiesce research/application writers using the reviewed controller shutdown path, then perform a final copy and consistent database snapshot. Keep provider SSH, Jupyter, NVIDIA/CUDA and networking intact.
4. Independently compare complete file coverage, sizes, SHA-256 hashes and symlink targets. Resolve copy errors, changed files and missing dependencies before any deletion. Verify archive accessibility from a fresh connection.
5. Clean only verified, explicitly scoped original research paths and custom services; never delete or detach the preservation volume during cleanup. Save a final receipt and restoration directions.

[Campaign stop/resume review](campaign-review.md), [service/session preservation review](service-review.md), [storage inventory](storage-preservation-manifest.json). These reviews predate final backup and do not prove a checkpoint restore has been tested.
