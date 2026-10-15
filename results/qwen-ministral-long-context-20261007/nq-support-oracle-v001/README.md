# Fixed DEV48 support-oracle preparation

`support_oracle.py` is a pure-stdlib CPU transformation, with original scorer
modules loaded only after exact file-hash verification. It reads only the fixed
DEV manifest and its 48 case files. It does not follow other manifest references.

The generated `cpu-evidence-v001/manifest.json` binds all 48 original and derived
case files and per-case adapter fixtures. It proves 187 positive annotation span
sets / 243 short spans round-trip through the unchanged quote/occurrence adapter
and complete-original-annotation scorer. All 240 original annotations remain.
The synthetic EOS entries in fixtures are explicitly fixture-only: no model was
run, and these JSON answers must never be used as predictions or decoding input.

Each excerpt is exactly one original-prefix substring spanning the full visible
long-support interval and every short span of every positive annotation. It
includes intervening text, without concatenating selected passages. The original
NQ token-index sidecar keeps its length: tokens outside the interval become null,
and inside character coordinates shift by the interval start. Quote occurrence
indices are recomputed among boundary-aligned matches in the exact new excerpt.

Current cases expose `original_budget`, not `budget`. Original full-prefix audit,
query, length and retention metadata are retained under `original_case_metadata`
solely as provenance. New excerpt prefixes/sidecars and their hashes are top-level.
Original annotations, raw annotation arrays, identities and questions are unchanged.
Model tokenizer lengths and new prompt bindings remain to be measured separately.
The original 16K/32K labels do not describe these excerpts' model context lengths.

All 187 positive long-support projections cross removed markup or are ambiguous.
Visible text is retained; original HTML/table structure is not recovered.
Twenty-two cases span multiple long-support intervals. These gold-assisted DEV
inputs are ineligible for training, headroom certification, benchmark adoption,
FINAL, or transfer-success claims.

## API

- `load_cases(bundle)` verifies the pinned original DEV48 manifest and case files.
- `transform_case(original)` returns `(case, derivation)` without mutating input.
- `load_scorers(directory=None)` loads the pinned, unchanged adapter/scorer.
- `verify_roundtrips(case, derivation, projection, scoring)` returns fixture records.
- `build(bundle, output, scorer_directory=None)` writes a new evidence directory;
  existing directories are refused to preserve previous attempts.

## CLI

```sh
research/kv-transfer/.venv/bin/python \
  results/qwen-ministral-long-context-20261007/nq-support-oracle-v001/support_oracle.py \
  --output /path/to/new/evidence-directory
```

Optional `--bundle` and `--scorer-directory` change file locations, but hashes
remain pinned. Tests cover all 48 cases, exact metadata retention and sidecars,
repeated-quote occurrence shifts, duplicate/overlapping spans, malformed annotation
joins, incomplete/ambiguous spans, forbidden FINAL inputs, modified scorer/files,
output preservation, and byte-identical repeat builds. See
`local-verification-v001.json`: **12 passed**, with compile checks passing.
