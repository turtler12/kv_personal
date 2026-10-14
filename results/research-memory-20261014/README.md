# Research memory and surviving-evidence archive

Created October 14, 2026. Start with [Experiment progress](../../docs/EXPERIMENT_PROGRESS.md), then the linked study notes.

This archive preserves a navigable account of measured results, intermediate development findings and failed approaches. It uses surviving local evidence. It is **not a reconstruction of deleted remote checkpoints**, a full data backup, or a new experimental evaluation.

## Contents

- `local-files.csv`: all regular files inventoried under `results/`, with path, logical byte size, modification time, artifact category and Git status at inventory. The archive itself, symlinks and environment/cache directories are excluded. Paths may be present without being usable checkpoints.
- `inventory-summary.json`: totals by campaign and Git status. Counts are a timestamped snapshot; new research-memory files are deliberately outside that snapshot.
- `inventory_local_results.py`: reproducible local inventory command. Run `python3 results/research-memory-20261014/inventory_local_results.py` from the repository root. It reads metadata and does not deserialize model files or touch remote hosts.
- `*-evidence-candidates.json`: study authors' selected source files for the claims in the notes.
- `evidence-manifest.json`: selected source path, archived/reference path, size, SHA-256 and preservation status. Byte-identical files already committed in Git are referenced in place; selected new or modified evidence is copied under `evidence/` so it can be saved without changing another task's work.
- `evidence/`: selected small source snapshots. Original metadata and findings are retained verbatim. A copied report's old remote paths remain historical, and copied Markdown may contain original relative links; use the study notes and manifest for navigable references.

## Preservation limits

The initial local inventory found 256,759,560,994 logical bytes in 53,887 result files. About 208 GiB was classified by extension as tensor/checkpoint data. Most of that bulk data is ignored by Git and remains local; it has not been uploaded or newly backed up by this task. The classification does not distinguish full models, complete training checkpoints, slices or diagnostic tensors.

Host-local data on seven GPU machines was deleted during the preceding cleanup. Some copies survive locally; others may not. A local file of the same name does not establish full backup coverage. The cleanup audit, deletion manifests and receipts are preserved separately. Shared network volumes were preserved externally and detached. The deepseek host was left untouched. This archive makes no claim that all old jobs can be resumed or all reported results can be reproduced without rebuilding missing artifacts.

No training, inference benchmark, cloud cleanup, remote recovery or new GPU allocation is part of this documentation task. Existing source edits and prior result files are preserved.
