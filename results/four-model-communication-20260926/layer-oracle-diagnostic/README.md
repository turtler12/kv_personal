# Layer oracle diagnostic

This development diagnostic intentionally substitutes saved native Phi3 prefix-cache
layers into a Qwen3→Phi3 V2 mapped cache. Every arm sets
`oracle_target_prefill_used=true` and `quality_certified=false`. These measurements
cannot qualify a source-only route.

The frozen selection contains two exact cases per category and four natural documents.
Validate all hashes and capture coverage without loading a language model or GPU:

```bash
PYTHONPATH=research research/kv-transfer/.venv/bin/python \
  results/four-model-communication-20260926/layer-oracle-diagnostic/run.py \
  --validate-only
```

The scheduled MPS run is:

```bash
PYTHONPATH=research research/kv-transfer/.venv/bin/python -u \
  results/four-model-communication-20260926/layer-oracle-diagnostic/run.py \
  --output results/four-model-communication-20260926/layer-oracle-diagnostic/mps-run-v1 \
  --device mps --dtype float16 --attention eager
```

It loads only the Phi3 language model, the selected V2 adapter, and archived paired
captures. It writes 60 rows across mapped, native-layer-0, native-bottom-half,
native-top-half, and all-native-content arms. Exact rows include generated responses,
gold teacher CE, native correctness, cache/logit fidelity, and suffix-only traces.
Natural rows include paired 64-token NLL. Every row includes per-layer raw and
normalized cache MSE.

V2 confines each target layer to an affine output span of at most `256 + 64 = 320`
dimensions: the center is `bias * y_scale + y_mean`, and directions are the rows of
`decoder` and `residual_up` after coordinatewise `y_scale`. Full-prefix projection of
every 6,144-wide native vector into this span is deliberately left for a separate
bounded oracle probe so it does not add a large independent matrix workload to this
layer-substitution experiment.
