# Sibling campaign figures

## Instruct → Thinking overview

`instruct-to-thinking-overview.{png,svg}` tells one connected story:

1. All 36 target layers rank the exact source layer first, with mean key/value
   linear R² of 0.912/0.908. Their R² values have an across-layer correlation
   of 0.890, so key and value predictability usually rise and fall together,
   although the value cache degrades more sharply in the middle layers.
2. The selected static map lowers 32-token oracle-forced KL from 0.0670 to
   0.0438, but recovers only 34.7% of the direct-to-oracle gap against the
   frozen 80% requirement.
3. On the separate blind judged-quality track, the candidate-preference point
   estimate moves from 63.2% for direct reuse to 52.6% for mapped reuse. This
   is a single pinned Qwen3-4B judge and is not a trajectory-fidelity measure.

The graph therefore visualizes the campaign's central caution: strong linear
representation alignment and acceptable boundary behavior do not establish
multistep cache equivalence. Product-facing preference and trajectory fidelity
must remain separate axes.

## Reproduce

From the repository root:

```bash
python research/kv-transfer/plot_sibling_direction.py \
  --run-dir results/kv-transfer/qwen3-4b-sibling-20260815T053200Z \
  --direction instruct-to-thinking
```

The generator reads the retained `summary.json` and exact-layer score artifact,
then writes PNG, SVG, and a compact metrics JSON containing SHA-256 provenance.
The script accepts another sibling run directory and direction with the same
result schema, so future comparisons can use the same visual contract.
