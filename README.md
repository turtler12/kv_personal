# KV cache recovery

[Backup settings and restore instructions](BACKUPS.md) cover new runs, the private release queue, and the active [Inkling working branch](https://github.com/turtler12/kv_personal/tree/work/inkling).

[Recovered Inkling working tree](https://github.com/turtler12/kv_personal/tree/recovery/inkling) · [Original branch list](https://github.com/turtler12/kv_personal/branches) · [Original-object archive](https://github.com/turtler12/kv_personal/releases/tag/kv-recovery-archive-v1)

`inkling` is the last cached upstream branch. `recovery/inkling` adds the 292 local commits and 55 working files, including the cache distribution report and token inspector. The recovered Inkling working tree has the same Git tree ID as the source. Additional recovery branches preserve work from the benchmark, customer delivery, and long-context checkouts.

The regular branches are for browsing and cloning. Some historical files exceed GitHub’s regular Git size limit. Their pointers identify the original Git blobs. The recovery release restores the original object bytes, branch and tag IDs, and local Git LFS payload. The original checkout had a shallow boundary at `b45c63bd07d937e52ede57e7c52513af003c8d15`. Its parent `cb72d84bd30c34cdc69da7dce6049ef3f1d7fae4` was absent from the available backups.

The distribution report is at [docs/inkling/figures/cache-distributions.html](https://github.com/turtler12/kv_personal/blob/recovery/inkling/docs/inkling/figures/cache-distributions.html). Its plots work from a local checkout. The token inspector additionally reads the sibling baseline input directory and, for full per-token coordinates, the separate coordinate store.

[cached-remote-refs.tsv](cached-remote-refs.tsv) records the branch pointers last seen from the original GitHub server and the four configured project machines. All their referenced commit IDs are present in the local recovery history.

[restored-refs.tsv](restored-refs.tsv) maps the 81 branch tips and 55 tags to their original IDs and the corresponding IDs in the browsable repository. The `recovery/qwen38-worktree` branch includes the 505 benchmark files from the separate prefill checkout. Three additional delivery snapshots preserve material recovered from ZIP files, including the 2.435 GB mapper weight on `recovery/qwen-customer-delivery-20261108`.

A test restore into an empty directory reproduced all 81 branch IDs, all 55 tag IDs, and 4,763 reachable commits. The restored repository passed `git fsck --full`. All 54 branches last seen on the original GitHub server also have identical file trees at their tips in this repository.

To restore the original IDs and file bytes, use the release’s `restore.py` in a new empty directory, as described in the release README. GitHub-hosted issues, discussions, pull-request state, and repository settings are separate from the recovered Git history.

[large-files.tsv](large-files.tsv) lists each full-sized file stored as an archival pointer in the browsable history, its byte count, and one historical path. In the exact restored checkout, use `git cat-file blob ORIGINAL_GIT_BLOB > output-file` to extract any listed version directly. A normal GitHub clone can also read the smaller project files directly from their branches and tags.

[Offline token-inspector data](https://github.com/turtler12/kv_personal/releases/tag/inkling-inspector-data-v1) contains the tokenizer, saved documents, and all eight visits of full key/value coordinates. The release includes its installation steps and checksums.

[Mapper checkpoint inventory](CHECKPOINTS.md) lists the verified model pairs, the release containing each mapper, and known gaps.
