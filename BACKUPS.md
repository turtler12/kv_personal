# Saving KV runs

New Inkling development uses [work/inkling](https://github.com/turtler12/kv_personal/tree/work/inkling). On Medha’s Mac the working checkout is `~/Desktop/yc/kv_personal_work`. The login worker pushes commits on registered `work/` and `experiment/` branches and checks the commit ID returned by GitHub. Each completed artifact snapshot gets a private release with a manifest, file paths and SHA-256 checksums.

## When a run finishes

Finish writing the weights, optimizer or resume state, configs, indices, evaluation outputs, and unique inputs needed to reproduce the run. Record the source commit and upstream model and tokenizer revisions with those files. Close every output before writing the completion marker.

The Mac checks registered project directories every 15 minutes while logged in. It recognizes a final `complete.json`, an `index.json` with `"complete": true`, or a `.kv-backup-ready` file. A marker must have been stable for two minutes. The installed watches include the local KV results trees, the Inkling run directories on the training GPU, and its shared KV artifacts directory. Run `kv-save status` to see the exact coverage and last successful scans.

A run outside those directories can be queued directly. The SSH form uses an existing trusted host. For large runs or limited free disk space it streams a deterministic tar through the Mac in verified chunks. The original run stays on the GPU. Small runs use a private staging directory. Keep the source available until the status is `verified`.

```sh
~/.local/bin/kv-save add --tag my-run-id --root /absolute/path/to/finished-run
~/.local/bin/kv-save add --tag another-run-id --ssh user@training-host --root /absolute/remote/run
~/.local/bin/kv-save drain
~/.local/bin/kv-save status
```

Use a fresh tag for a changed run. The worker checks the repository’s immutable ID and private visibility at each scheduled scan and before each upload. If the destination becomes public or its ID changes, writes pause and the Mac requests attention. Offline hosts and interrupted uploads stay in the queue. A tag is bound to the snapshot’s manifest. The backup worker rejects source changes and records the verified remote release URL. Keep machine credentials out of run directories. External file dependencies need their own identified snapshot or downloadable, checksum-pinned upstream revision.

## Restore

From a checkout of this branch, restore a run into a new or empty folder with Python 3.10 or later, `requests`, and private repository access through the Git credential helper or `GH_TOKEN`.

```sh
python3 tools/backup_run.py restore --tag my-run-id --output ./restored-run
```

Restoration verifies each downloaded chunk and reconstructed file. A streamed GPU release restores to `run-files.tar`. The queue also packs a local directory this way when the per-file layout could exceed GitHub’s release asset limit. Extract that tar inside a new directory. The historical repository and bulk checkpoint releases have their own manifests and restore tools attached to each release.

## Set up a replacement Mac

```sh
python3 tools/install_macos_backup.py
~/.local/bin/kv-save track --repo /absolute/path/to/checkout --branch work/inkling
~/.local/bin/kv-save watch --root /absolute/path/to/project/results
~/.local/bin/kv-save watch --ssh user@training-host --root /absolute/path/to/project/runs
```

The queue and receipts live in `~/Library/Application Support/KV Personal Backup`. Logs are under `~/Library/Logs/KV Personal Backup`. The login worker retries pending work after a restart. On Linux or a GPU host with suitable private repository credentials, `python3 tools/backup_run.py publish --tag my-run-id --root /path/to/finished-run` uploads directly. To force the streamed path from the Mac, use `python3 tools/remote_backup.py --ssh user@host --root /finished/run --tag my-run-id`. The Mac holds one upload chunk at a time. Large backfills can also use a short-lived repository-scoped job to upload directly from the training machine.
