# Ultravox audio KV campaign runners

These are the sequential runners used for the pinned Ultravox v0.5 70B to 8B
campaign. Each phase is a separate process so the 70B source can be released
before the frozen 8B target is loaded.

Expected campaign root: `~/ultravox_campaign`. Run from `research/kv-transfer`
with `PYTHONPATH=..`.

## Locked runtime

The wrapper-declared environment was required for correct and fast loading:

```text
transformers==4.48.2
peft==0.11.1
```

Materialize wrapper configs with `materialize_patched_wrapper_config`. Pass
`patch_nested_device_map=True` for the sharded 70B wrapper. This applies the
fail-closed remote-code fix that dispatches the nested Llama only once while
leaving the immutable downloaded snapshot unchanged.

## Reproduction order

1. Capture all paired caches and native outputs:

   ```bash
   START=0 COUNT=455 python ~/ultravox_campaign/capture_ultravox_70b.py
   START=0 COUNT=455 python ~/ultravox_campaign/capture_ultravox_8b.py
   ```

2. Run `exact_ultravox_8b_cache.py` to prove EOS-aware native-cache reinjection.
3. Run `evaluate_nearest_ultravox.py` as the no-fit negative control.
4. Fit mapper arms using indices 0 through 319 and select only with validation
   indices 320 through 383. The selected arm was:

   ```bash
   TRAIN_START=0 TRAIN_COUNT=320 EVAL_START=320 EVAL_COUNT=64 \
     RIDGE_LAMBDA=10 K=2 python ~/ultravox_campaign/fit_evaluate_ultravox_ridge.py
   ```

5. Evaluate the selected arm once on untouched indices 384 through 454:

   ```bash
   TRAIN_START=0 TRAIN_COUNT=320 EVAL_START=384 EVAL_COUNT=71 \
     RIDGE_LAMBDA=10 K=2 python ~/ultravox_campaign/fit_evaluate_ultravox_ridge.py
   ```

6. Run `benchmark_selected_ultravox_mapper.py` for 12 paired, forced-length
   decode-only TPS trials. It records mapper time separately.

7. Exercise the packaged public API across a real process and serialization
   boundary on preregistered heldout gain sample 386:

   ```bash
   PHASE=source python ~/ultravox_campaign/acceptance_ultravox_public.py
   PHASE=target python ~/ultravox_campaign/acceptance_ultravox_public.py
   ```

   The target phase verifies all transport checksums before loading, processes
   the same real audio through native 8B, maps the serialized 80-layer source
   cache to a 32-layer target cache, reinjects it, and asserts native `B` versus
   transferred `C` against reference `C`.

8. Measure warm-model audio-to-first-token latency in separate source and target
   processes, excluding model loading:

   ```bash
   PHASE=source REPEATS=5 WARMUPS=1 \
     python ~/ultravox_campaign/benchmark_ultravox_end_to_end_ttft.py
   PHASE=target REPEATS=5 WARMUPS=1 \
     python ~/ultravox_campaign/benchmark_ultravox_end_to_end_ttft.py
   ```

   This uses local safetensors serialization as a transport proxy and explicitly
   reports that network transport is not measured.

The full result, per-example outputs, statistics, graphs, and large-artifact
hash manifest are under `results/ultravox-70b-to-8b-audio-20260830/`.
