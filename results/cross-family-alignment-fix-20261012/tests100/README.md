# 100 alignment regression cases

All **100 individually named new cases passed**, with zero failures or skips.
The full cross-family runtime suite, including these cases, finished with
**330 passed and two CUDA-only tests skipped**. Ruff and whitespace checks pass.
Production alignment code is unchanged from the preceding 90-case replay.

## Cases

- **50 real tokenizations:** frozen token IDs and character offsets from the
  exact pinned Llama 3.1 8B and Qwen 2.5 72B tokenizers. Includes 22 snippets
  from the original benchmark failures and 28 multilingual/Unicode texts.
  All 22 failure snippets retain partial overlaps after retokenization;
  37 of the 50 real cases contain partial overlap in at least one tokenizer.
- **30 valid edge cases:** 20 reproducible seeded geometries and ten explicit
  cases covering source/target overlaps, chained overlap, shared starts/ends,
  duplicates with special tokens, unqueried gaps, empty text, specials-only
  text, and trillion-character endpoints without per-character allocation.
- **20 invalid cases:** bad bounds and types, malformed pairs, nonmonotonic
  starts/ends on either side, source coverage holes, special-token mismatch,
  empty source and invalid text length. All three builders must reject them.

## Assertions

Expected weights use an independent per-character calculation with exact
rational arithmetic for small cases, and explicit expected weights for the
huge-endpoint case. Tests check dense/sparse weights, normalized rows, unique
and ordered sparse edges, right-edge selection, actual feature values and
gradients, float32/float64, and three sparse chunk sizes. Every real fixture
also exercises cold/warm dense/sparse prefix preprocessing and returned-copy
isolation, preserving the actual tokenizer IDs.

These are alignment/preprocessing tests, not language-model accuracy tests.
Fixtures are frozen locally; test execution needs no GPU, network or weights.
No training or model decoding was performed.

## Reproduce

```sh
research/kv-transfer/.venv/bin/python -m pytest -q research/tests/real_kv_transfer/test_cross_family_alignment_cases100.py
research/kv-transfer/.venv/bin/python -m pytest -q research/tests/real_kv_transfer/test_cross_family*.py
```

Source: `research/tests/real_kv_transfer/test_cross_family_alignment_cases100.py`.
Real fixtures: `research/tests/real_kv_transfer/fixtures/cross_family_unicode_offsets.json`.
Machine summary and hashes: `summary.json`. Per-case results: `junit.xml`.
Full runtime results: `runtime-junit.xml`. Fixture regeneration inputs and
script: `fixture-texts.json`, `export_fixtures.py` (CPU, pinned remote snapshots).
