# Ultravox audio KV campaign runners

These are the exact sequential runners used for the pinned Ultravox v0.5 70B
to 8B campaign. They intentionally use one process per phase so the 70B source
can be released before the frozen 8B target is loaded.

Expected campaign root: `~/ultravox_campaign`

1. `capture_ultravox_70b.py` captures 80-layer source caches in pre-RoPE content
   space and records the 70B output on eight pinned VoiceBench OpenBookQA items.
2. `capture_ultravox_8b.py` captures aligned 32-layer native target caches for
   the same items.
3. `evaluate_nearest_ultravox.py` runs the deterministic normalized-depth copy
   control and measures target-only native versus transferred decode TPS.
4. `fit_evaluate_ultravox_ridge.py` fits a content-space ridge mapper on items
   0 through 5 and evaluates only items 6 and 7. Configure an arm with
   `RIDGE_LAMBDA` and `K`.
5. `exact_ultravox_8b_cache.py` verifies that slicing and reinjecting an
   unchanged native 8B cache preserves greedy output through EOS.

Run from `research/kv-transfer` with `PYTHONPATH=..`. These development runs are
not sufficient for promotion. The frozen protocol requires untouched final
audio tasks and at least 95% of native 8B decode-only TPS.
