# ifc_POOL: interface changes requested by the POOL agent (per-tokenizer stage-1 pools, 2026-10-21)

## 1. Delete `PairConfig.stage1_context_len` (schema + loader)
- **What:** no pair config sets it any more (user rule 2026-10-21: stage-1 docs are 32768 tokens in the pair's own
  tokenizer, each tokenizer its own pool; Mistral / GLM now name their pool via `map_override "stage1.docs.name"`).
  The field and its remap step are dead code and a hidden knob.
- **Diff:** `kvt/config/schema.py` PairConfig: drop the `stage1_context_len` field, its `_check` line and the docstring
  mentions; `kvt/config/load.py` `resolve_map_method`: drop the `stage1_context_len` parameter and the remap
  (`docs["context_len"] = stage1_context_len[...]`), and `_maps` stops passing it; `tests/config/test_config_load.py`
  lines ~142 and ~310-313 (the synthetic `stage1_context_len = { "32768" = 31488 }` case) go away;
  `tests/config/test_presets.py::_pair_map` docstring.
- **Until then:** harmless (empty default); `tests/data_pool/test_pool_configs.py` asserts no shipped pair sets it.

## 2. (optional) PoolSource tokenizer check
- Pool pins now record `provenance.count_tokenizer = {model, id, fingerprint}`. A strict check in
  `PoolSource.select` (fingerprint of the selecting tokenizer == the pool's) would catch a pair reading another
  tokenizer's pool, but it would refuse the legacy entries (GLM / Mistral 31488 / 31500 recipes read the Qwen-cut
  `generic-mix-v1` with their own tokenizer, and `kvt migrate` recomputes their docs sha that way) and the ERNIE pair
  (still on `generic-mix-v1`, see the POOL report). Not added; the configs test checks the fingerprints instead.
