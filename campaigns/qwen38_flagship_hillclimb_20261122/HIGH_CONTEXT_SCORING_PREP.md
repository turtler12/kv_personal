# Final high-context scoring preparation

This workflow covers exactly six final RunPod-owned cells after all TP1/TP2 exact
shards are quiescent:

- MRCR: generic, DevEval, BCB, and receiver-native
- LongBench2: generic and DevEval

It does not launch recovery, materialize an overlay, or run scoring during
preparation. The preparer validates the exact schema-v2 item lock, canonical paths
and result keys, regular non-torn base/shard RowLogs, and locked-ID membership. It
then writes a new directory containing a shard-overlay spec, six exact scorer
commands, and a deterministic SHA-256 inventory.

## Assemble recovery lanes

When TP1 and TP2 recovery artifacts are delivered as shard-only KVT roots, first
combine them with the immutable canonical bases. The assembler validates all six
fixed cell identities, rejects bases in shard inputs, preserved undeclared shards,
symlinks, torn RowLogs, and duplicate/conflicting RIDs, then publishes A/B/C only
after all three lanes stage successfully:

```bash
uv run python -m campaigns.qwen38_flagship_hillclimb_20261122.assemble_high_context_lanes \
  --preserved-root "$RUNPOD_PRESERVED_BASES" \
  --tp1-root "$RUNPOD_TP1_SHARDS" \
  --tp2-root "$RUNPOD_TP2_SHARDS" \
  --recovery-a "$RUNPOD_RECOVERY_A" \
  --recovery-b "$RUNPOD_RECOVERY_B" \
  --recovery-c "$RUNPOD_RECOVERY_C"
```

Each output retains the canonical result path and key, contains one deterministic
merged shard per assigned cell, and includes `high-context-lane-manifest.json` plus
`high-context-lane.sha256`. All six output base-plus-shard unions are directly
accepted by the preparation step below.

## Prepare only

```bash
set -euo pipefail
cd "$REPO"

uv run python -m campaigns.qwen38_flagship_hillclimb_20261122.prepare_high_context_scoring \
  --item-lock "$FINAL_ITEM_LOCK" \
  --preserved-root "$RUNPOD_PRESERVED_ROOT" \
  --recovery-a "$RUNPOD_RECOVERY_A" \
  --recovery-b "$RUNPOD_RECOVERY_B" \
  --recovery-c "$RUNPOD_RECOVERY_C" \
  --destination "$WORK/runpod-highctx-scored" \
  --output-dir "$WORK/highctx-scoring-prepared"

cat "$WORK/highctx-scoring-prepared/prepared.sha256"
```

Both output paths must not exist. Preparation is read-only with respect to all
provider/recovery roots.

## Execute later, only after review and shard completion

The generated script is the exact command sequence, but preparation does not run it:

```bash
cat "$WORK/highctx-scoring-prepared/run-after-exact-shards-complete.sh"
# After review and only when all writers are quiescent:
# "$WORK/highctx-scoring-prepared/run-after-exact-shards-complete.sh"
```

The script first uses `overlay_provider_results` in `shard` mode for all six cells.
That preserves each base RowLog and canonical relative path/result key, adds only
identical or new shards, and accepts an existing score RowLog only when identical or
append-only. It then binds `KVT_DURABLE` to the new destination and invokes
`exact_score_recovery` once per cell. That scorer reads base plus shards, uses
`merge_retry`, scores only the selected final first/retry row, requires every locked
ID exactly once, rejects dangling retries and foreign score IDs, and requires finite
complete scores.

Finally, the script writes sorted `shasum -a 256` lines for every file below
`results/`, plus a checksum of that inventory. Keep `plan.json`,
`overlay-spec.json`, `prepared.sha256`, `scored.sha256`, and
`scored.sha256.sha256` with the preserved destination.

## Scorer-specific blockers

- **MRCR (`mrcr@v1`)** is local and deterministic, but exact scoring remains blocked
  until all 200 schema-v2 locked IDs exist and every out-of-budget first pass has its
  completed retry. Any pending or extra row is a hard failure.
- **LongBench2 (`letter@v1`)** is local and deterministic. It requires the frozen
  answer-pattern metadata to load from the pipeline and all 200 locked rows to be
  complete. Missing frozen data/cache roots (`KVT_HOT`) or pipeline item materialization
  blocks DAG resolution before scoring.
- All six commands require the deployed checkout and frozen data pins used by the
  campaign. `KVT_DURABLE` is set by the generated script to preserve canonical paths.
  The operator must provide the matching `KVT_HOT`; the preparer deliberately does
  not guess or rewrite it.
