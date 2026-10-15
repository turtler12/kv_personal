# Worker 3 — layer-selection sizing probe (2026-10-15)

Branch `manifold-1015` @ `879140d2` (tools/layer_probe.py). GPU: megha 2×H100.

## What was run

- Captures: 32 identical FineWeb-Edu docs × 2048 tokens, stride 16 (4096 rows),
  RoPE-stripped content-space K/V via the exact kvt stage-1 path
  (`kvt.capstore.cached_capture` → `kvt.calibration.capture_content_cache`, bf16 store,
  fp32 on GPU for all Gram matrices / solves). q25-7B (28L, 4 KV heads),
  q25-14B (48L, 8), q25-72B (80L, 8; `KVT_SHARD=q25-72B=cuda:0,1`, plain prefill —
  fits fine on megha, whole pipeline ≈ 6 min GPU wall, far under budget).
- Token ids asserted identical across models (shared Qwen2.5 tokenizer).
- Grids (`results/manifold-20261015/raw/grids_q25-{7B,14B}.npz`):
  - linear CKA between flattened per-position feature matrices [n, heads·128],
    K and V, 28×80 and 48×80;
  - 14B only (KV heads 8 = 72B's 8): same-head ridge R² with the selection probe
    kvt already uses (`kvt.layer_selection.score_source_target_layer_matrix`, λ=1e-6).
    7B (4 heads) skips R² as specified.
- Reference window: the ν4 relative-depth band the champion mappers use
  (`kvt.distill.fit_relative_depth_base` → `relative_depth_scores`: the 4 source
  layers nearest c(t) = t·(S−1)/(T−1), ties → lower index).
- Correctness: `tests/kvt/test_layer_probe.py` (8 passed, CPU) — synthetic duplicated-layer
  pair with known alignment: both CKA and ridge R² recover the true argmax per target
  layer; window construction cross-checked against the distill band formula; analyze
  end-to-end on synthetic grids.

Figures: `figures/layer_probe_heatmaps_*.png`, `figures/layer_probe_overlap_*.png`.
Per-target details: `raw/layer_probe_summary.json`.

## Results (top-4 greedy vs ν4 window)

| pair | metric | mean overlap | mean gain | max gain |
|---|---|---|---|---|
| 7B→72B | CKA K | 0.65 | +0.014 | +0.058 |
| 7B→72B | CKA V | 0.54 | +0.040 | +0.210 |
| 14B→72B | CKA K | 0.39 | +0.025 | +0.101 |
| 14B→72B | CKA V | 0.29 | +0.056 | +0.198 |
| 14B→72B | R² K | 0.31 | +0.020 | +0.118 |
| 14B→72B | R² V | 0.28 | +0.025 | +0.055 |

(gain = mean metric of greedy top-4 − mean metric of the ν4 window, per target layer.)

## Where greedy diverges from relative depth

The divergence is **systematic, not noise**: the argmax source depth follows an
S-shaped warp around the proportional diagonal, consistent across CKA and R² and
across both sources.

1. **Early-mid target layers t≈10–20 want DEEPER sources.** 14B R² K/V argmax sits
   +4 to +4.5 layers above the diagonal there (e.g. t=14–16 pick source 12–17 instead
   of window 7–11; R² gain +0.05–0.06, CKA K gain up to +0.09). 7B shows the same band
   (t=10–16, offset +2.7, CKA K gain +0.05). Interpretation: the 72B "spends" more of
   its early depth than proportionality assumes.
2. **Deep target layers t≈50–79 want SHALLOWER sources, especially for V.** 14B R² V
   argmax is −8 layers below the diagonal across t=50–64 (R² V gain +0.05, R² K
   −3 layers / +0.046); the last layers t≈77–79 are the most extreme for CKA V
   (window CKA ≈ 0.3, greedy ≈ 0.5, gain ≈ +0.2 in both pairs — though partly
   confounded: deep-layer V affinity is low everywhere, row max R² V ≈ 0.18–0.2 vs
   0.33 in the first quartile, so everything deep is poorly matched and the argmax
   is less stable).
3. Middle depths (t≈21–33, t≈46 area for K) mostly agree with the window — overlap
   there is high and gains ≈ 0.

Mean R² gains are modest (+0.02–0.025) because the band half-misses rather than
fully misses: the ν4 window usually still contains 1–2 of the greedy picks.

## Verdict

**A full learned-selection training run is NOT yet justified; a near-free
warped-window arm IS.** The case for learned selection would be "specific bands
diverge with large metric gaps". The bands exist (t≈11–20 shifted +4, t≈50–79
shifted −3…−8 for V), but the metric gaps on the probe that actually drives fitting
(same-head ridge R², the quantity a ν4 fit can exploit) are small-to-moderate
(mean +0.02, peaks +0.05–0.12), and the biggest CKA-V gaps sit in deep layers
where ALL source layers match poorly — selection can't fix a manifold that isn't
there (that is Workers 1/2's territory).

Recommended sequencing:
1. **Cheap first step (no training-recipe change):** refit the ν4 stage-1 base with a
   *warped* relative-depth window — shift the band center by the measured offset
   (+4 source layers for t∈[10,20] scaled, −3 K / −8 V for t≥50; or just use each
   target layer's greedy top-4 from `layer_probe_summary.json` as `layer_scores`).
   Same compute as any ν4 fit. If it moves QuALITY/ContractNLI ≥ ~1 point over the
   1015v_nu4 champion, the correspondence story is real.
2. Only if (1) lands: a learned-selection (differentiable/REINFORCE over source
   assignment) run is worth a training slot, prioritizing the 14B source (its band
   divergence is larger: mean overlap 0.3 vs 7B's 0.6 — relative depth fits 7B→72B
   reasonably well already, which is consistent with 7B ν4 being the current champion).

## Artifacts

- `tools/layer_probe.py`, `tests/kvt/test_layer_probe.py` (8 CPU tests passed)
- `raw/grids_q25-7B.npz`, `raw/grids_q25-14B.npz` (grids + capture metadata)
- `raw/layer_probe_summary.json` (per-target top-4 / window / overlap / gain)
- `figures/layer_probe_heatmaps_q25-{7B,14B}-to-q25-72B.png`
- `figures/layer_probe_overlap_q25-{7B,14B}-to-q25-72B.png`
- Captures on megha `/dev/shm/kvt-cap/{6be7b713…, 69a4862c…, 62330832…}` (7B/14B/72B)
