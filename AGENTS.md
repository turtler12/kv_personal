# KV project backups

Save every project change to the private repository `turtler12/kv_personal` or a user-authorized private R2 bucket. Give the user the remote location and verification result.

- Commit and push source, configuration, notebooks, notes and figures on a working branch. Use `git ls-remote` to verify the pushed commit.
- At each completed checkpoint and run, save the learned weights, indices, dependencies, optimizer/resume state when available, metrics, and unique inputs/outputs used to reproduce the result. Include the code commit, model and tokenizer revisions, and input hashes with the run.
- Write a completion marker after the last artifact is closed. The Mac watcher recognizes `.kv-backup-ready`, `complete.json`, and an `index.json` with `"complete": true` in registered output trees.
- On Medha’s Mac, enqueue the finished artifact directory with `~/.local/bin/kv-save add --tag RUN-ID --root /absolute/path`. Add `--ssh user@host` for a remote directory. Check `kv-save status` for the verified release. A reusable publisher and restoration instructions live on the repository’s `repository-recovery` branch.
- Verify the remote file sizes and SHA-256 hashes before releasing a GPU or deleting a local copy. Retain and retry any pending upload. Report an access failure if it prevents verification.
- Keep credentials outside backups. For unmodified upstream models, record the exact downloadable revision and checksums. Save locally modified weights and irreplaceable data in full.
