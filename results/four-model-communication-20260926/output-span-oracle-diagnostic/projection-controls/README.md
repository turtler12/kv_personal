# Projection controls

This oracle-only diagnostic corrects the earlier float32 rank tolerance and compares
two metrics over the frozen scaled V2 decoder's same algebraic affine span:

- raw metric: project `native - center` onto rows of
  `concat(decoder, residual_up) * y_scale`;
- normalized metric: project `(native - center) / y_scale` onto rows of
  `concat(decoder, residual_up)`, then rescale and add the center;
- `center = bias * y_scale + y_mean`.

Both bases use CPU float64 thin SVD and the standard float64 shape-scaled tolerance.
The complete 320-value singular spectrum, retained rank, float64 orthogonality,
float32 runtime-basis orthogonality, and float32 direction reconstruction error are
recorded for every layer. The run aborts before loading Phi if raw and normalized
numerical ranks disagree or their transformed spans differ materially.

CPU-only validation and tests load no language model or GPU:

```bash
PYTHONPATH=research research/kv-transfer/.venv/bin/python \
  results/four-model-communication-20260926/output-span-oracle-diagnostic/projection-controls/run.py \
  --validate-only

PYTHONPATH=research research/kv-transfer/.venv/bin/pytest -q \
  results/four-model-communication-20260926/output-span-oracle-diagnostic/projection-controls/test_projection_controls.py
```

The later scheduled MPS command is:

```bash
PYTHONPATH=research research/kv-transfer/.venv/bin/python -u \
  results/four-model-communication-20260926/output-span-oracle-diagnostic/projection-controls/run.py \
  --output results/four-model-communication-20260926/output-span-oracle-diagnostic/projection-controls/mps-scaled-v1 \
  --device mps --dtype float16 --attention eager
```

The run is fixed to checkpoint SHA
`787a01042c7127ef6052cc62dc65051eee9827d727c134fb62c47dd74367befe`
at step 4,608 and the existing excluded 12-case selection. It produces exactly 48
rows: native cache, mapped cache, raw-metric projection, and normalized-metric
projection for eight exact and four natural cases. Every row requires suffix-only
Phi traces: no native prefix use or generation, zero forwarded prefix tokens, a
present cache, and an initial cache length equal to the frozen prefix length. The
config binds the diagnostic script, imported base script, predeclared hypothesis,
model manifest, captures, checkpoint, selection, cases, runtime controls, and token
generation limit by value or SHA-256.

The predeclared descriptive rescue screen is 8/8 exact plus mean paired native NLL
delta at most 0.02 over four complete 64-token natural documents. Passing remains an
oracle description: `oracle_target_prefill_used=true`, `quality_certified=false`, and
`checkpoint_promotion_allowed=false`. Partial improvements are descriptive only.
A metric-specific failure does not prove the algebraic span incapable, and neither
metric identifies a globally optimal rank.

Two 320×6,144 float32 runtime bases add at most about 0.47 GiB. The earlier measured
single-basis non-Phi estimate was 1.31 GiB, so this control adds roughly 0.23 GiB and
should remain near 1.54 GiB excluding Phi3 weights, float64 SVD workspace, allocator
retention, logits, and generation activations.
