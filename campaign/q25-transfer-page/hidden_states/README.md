# Qwen2.5 transfer hidden-state diagnostics

This directory is a read-only companion to the Qwen2.5 full campaign. It never
changes benchmark cases or outputs. A capture producer runs separately and emits
one compact NPZ for each `(case_id, capture_arm)` pair. Analysis is CPU-only.

## Capture contract

Use `save_capture_npz` from `diagnostics.py`, or reproduce this schema directly:

- metadata: `schema_version=q25-hidden-state-capture-v1`, `case_id`,
  `capture_arm` (`mapped` or `native`), `context_length`, model/checkpoint pins,
  mapper pin, tokenizer pin, seed, sampled token IDs/positions and layer IDs.
- `hidden`: `[layer, token, width]`, required.
- `key`, `value`: `[layer, token, ...]`, recommended.
- `logits`: `[token, vocabulary]`, recommended.
- `attention`: `[layer, query, key]` or `[layer, head, query, key]`, optional.

Capture in `float16` or `bfloat16` converted to NumPy-compatible `float16` for
compactness. Select tokens/layers before copying tensors to CPU. Include prompt
and model hashes in metadata, not prompt text. The analyzer validates dimensions
and uses `allow_pickle=False`.

## Run

```bash
python campaign/q25-transfer-page/hidden_states/run.py \
  --cases campaign/q25-full-benchmark/cases/all.jsonl \
  --results campaign/q25-full-benchmark/results/raw.jsonl \
  --captures /path/to/q25-captures \
  --output-dir /path/to/q25-hidden-report \
  --seed 25 --max-cases 100 --max-tokens 64 --max-layers 24
```

Outputs are `summary.json`, numeric `metrics.npz`, and a paper-style
`diagnostics.png`. The report includes hidden cosine and linear CKA by target
layer/token position, K/V cosine and mapped/native norm ratios, attention entropy
and sink mass when captured, top-1/logit cosine/KL agreement, correct-vs-error
slices, context-length bins, and singular/PCA variance spectra.

Sampling is stable SHA-256 ranking over indices and namespaces, so increasing the
input set does not consult labels or model outcomes. For exact reruns, pin cases,
results, capture metadata, NumPy, and the analysis git commit.

## Test

```bash
pytest -q campaign/q25-transfer-page/hidden_states/tests
```

Tests use small deterministic fake tensors and perform no model loading or GPU
work.
