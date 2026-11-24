# Checksum-pinned benchmark routing

`BENCHMARK_ROUTING_MANIFEST_20261124.json` selects exactly one complete exact arm for each of the 13 frozen competitor benchmarks. Its starting choices are the per-benchmark `best` records from `LOCAL_ARM_ENVELOPE_20261124.json`, whose SHA-256 is pinned in the manifest.

The router is benchmark-level only. The schema is closed and rejects item selectors, extra routes, missing routes, duplicate benchmarks, partial envelope candidates, symlinks, unsafe paths, checksum drift, item-population drift, and item-schema drift. Every selected result and score artifact is copied byte-for-byte. No rows are merged, filtered, reranked, or rewritten.

## Verify and materialize

```bash
python -m campaigns.qwen38_flagship_hillclimb_20261122.materialize_benchmark_routes \
  /path/to/new-output --verify-only

python -m campaigns.qwen38_flagship_hillclimb_20261122.materialize_benchmark_routes \
  /path/to/new-output

python campaigns/qwen38_flagship_hillclimb_20261122/competitor_gap_gate.py \
  /path/to/new-output/scorecard.json \
  --routing-provenance /path/to/new-output/provenance.json
```

Materialization refuses to replace an existing output. It writes through a staging directory, verifies every copied digest, and renames only after producing:

- `scorecard.json`: deterministic `qwen38-source-scorecard-v1` input for `competitor_gap_gate.py`.
- `provenance.json`: manifest/envelope/scorecard digests, one selected arm per benchmark, result keys, physical eval IDs, exact item-population and schema pins, and copied artifact digests.
- `arms/<eval-id>/`: the immutable selected result and score artifacts.

The gate's comparison remains strictly `source > target`. Equality still fails. `--routing-provenance` only adds checksum and one-route-per-benchmark binding.

## Explicit later substitutions

BCB hybrid, a completed MRCR arm, or a new MATH arm may replace the corresponding single benchmark route only through an explicit manifest edit. Set `source_kind` to `explicit_substitution` and provide the full arm identity, absolute source root, relative paths, exact score string, result key, physical eval ID, total, every artifact SHA-256, primary row count, ordered item-ID population SHA-256, and item-schema SHA-256. The substitution must still be a complete exact arm and must not introduce item-level selection. Re-run `--verify-only` before materialization.

An explicit substitution is intentionally not inferred from directory contents or selected because it scores better. The manifest entry is the routing decision and all source bytes are immutable inputs.
