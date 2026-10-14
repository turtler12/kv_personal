# Cross-tokenizer overlap fix

Fixed the character-offset alignment used by dense, sparse, and right-edge
cache transfer. Unicode byte pieces may have unequal overlapping character
spans. Validation now accepts such spans when their starts and ends remain
monotonic; malformed bounds, reversed ordering, source coverage gaps, and
mismatched special tokens remain errors.

The overlap policy splits each character interval's mass equally among source
tokens covering it. For source spans `(0,2)` and `(1,2)` aligned to target
`(0,2)`, weights are `0.75, 0.25`. This prevents duplicate counting of the
overlapping character. It is an extension of the existing duplicate-span
pooling policy, not a claim to recover byte-exact boundaries from character
offsets. Sparse construction partitions at endpoints, coalesces edges and
never constructs a dense token-by-token matrix.

The duplicate validators are replaced with one shared validator and source
partition helper, keeping dense and sparse behavior consistent. Prefix metadata
identity is bumped from `character-overlap-v1` to `character-overlap-v2`.

## Verification

- Replayed the original 90 benchmark prefixes using offsets exported from the
  exact pinned Llama and Qwen tokenizers. Data/model hashes and frozen case
  identities are checked by `replay_offsets.py`.
- The original frozen alignment code reproduced all **22** recorded failures.
- The patched code and asynchronous prefix preprocessing passed **90/90**.
- All **68 previously successful plans** have bit-identical indices and
  float32 weights compared with the original implementation.
- Independent character-wise oracle regressions cover overlap weights and
  gradients, mixed duplicates, overlapping target spans, and special tokens.
  Other tests retain malformed-offset, coverage-gap and sparse-memory checks.
- Cross-family runtime suite: **230 passed, 2 skipped** (CUDA-only tests).
- Public benchmark evaluator suite: **33 passed**. Run separately because
  combining the entire runtime suite with this harness in one pytest process
  produces an existing `research` package import collision during collection.
- Ruff and `git diff --check` passed. Independent code review found no blockers.

Machine evidence: `replay-report.json`. Reproduce with:

```sh
research/kv-transfer/.venv/bin/python results/cross-family-alignment-fix-20261012/replay_offsets.py
research/kv-transfer/.venv/bin/python -m pytest -q research/tests/real_kv_transfer/test_cross_family*.py
research/kv-transfer/.venv/bin/python -m pytest -q tests/test_public_cross_family_benchmark.py
```

This verifies the alignment/preprocessing fix on CPU. It does not establish
improved answer quality: no language-model decoding was rerun and no mapper
weights changed. The original benchmark outputs and frozen remote runtime are
preserved; the fix is in the local repository for the next separately versioned
evaluation or training run.
