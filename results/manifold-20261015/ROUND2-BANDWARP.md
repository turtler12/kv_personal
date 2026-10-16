# Round 2 — band-center warp (contiguous ν4 band at S-curve-shifted centers)

Branch `manifold-1015`. Code: `68b6486a` (generator + overrides + configs), `4d143d04`
(basecache pin re-pin). Worker: skunk. GPU: deepseek_host GPUs 4-7 (second slot after
hedgehog's TTFT claim, coordinated with boar).

## What this arm tests

Worker 4's free-set warp (greedy per-layer top-4 from the probe) lost on BOTH pairs
despite winning the proxy metrics, and concluded the ν-band's **contiguity** (each
target layer reads a coherent source neighbourhood; adjacent target layers read
overlapping sources) is load-bearing. The untested variant: keep the ν4 contiguous band
EXACTLY as in `fit_relative_depth_base`, but shift each target layer's band center
c(t) by the probe's measured S-curve depth offset. This preserves contiguity AND
overlap while correcting the systematic depth misalignment Worker 3 measured.

## Mechanism (no kvt code change)

Expressed purely as a `kv_layer_override` JSON through rabbit's merged mechanism.
`tools/make_band_center_warp.py` reads `raw/layer_probe_summary.json` and per target
layer t:

1. raw(t) = argmax_source_depth(t) − c(t) (probe metric: **cka_K** for 7B — a
   4-KV-head source has no same-head ridge R²; **r2_K** for 14B — matching worker-4's
   metric choices);
2. moving-average over a ±3-target-layer window, clamped to ±6 source layers;
3. the band for t = the 4 source layers nearest c(t)+offset (same nearest-k,
   ties→lower rule as the unwarped band), listed nearest-center-first so ν<4 recipes
   consume the correctly shifted contiguous ν-band;
4. monotone overlap repair: warped start increments are confined to
   [max(0, u−1), u+1] around the previous start (u = the unwarped increment), which
   guarantees non-decreasing starts and adjacent-target overlap ≥ unwarped − 1.

CPU contract tested in `tests/kvt/test_band_center_warp.py` (9 tests): zero-offset
band == kvt's relative-depth band including order, MA+clamp semantics, contiguity /
width-4 / in-range / monotonicity / overlap on adversarial and real probe inputs,
ν=2 prefix contiguity, CLI round-trip through `kvt.distill.resolve_layer_override`.

## Overrides (committed)

- `sweeps/overrides/bandwarp_q25-7B_ckaK.json`: 47/80 targets shifted, max |start
  shift| 3. Shape matches Worker 3's S-curve: +1..+3 for t≈7-35, −1..−3 for t≈36-45,
  small elsewhere.
- `sweeps/overrides/bandwarp_q25-14B_r2K.json`: 74/80 shifted, max |shift| 5
  (+2..+5 early-mid, −2..−5 deep — the measured +4/−8 S-curve after smoothing+clamp).

Both carry full diagnostics (raw/smoothed offsets, unwarped vs warped starts,
repaired targets) in the JSON.

## Configs (single knob vs the champions)

- `sweeps/1016_bandwarp_7b.json` (`rc-196974e7d3de`): 1015v_nu4 recipe + the 7B
  override. Only `kv_layer_override` + derived identity fields differ.
- `sweeps/1016_bandwarp_14b.json` (`rc-c9a0b21f1e92`): 1015v_rank64 (ν2 rank64) + the
  14B override, same discipline.

## Results — 7B→72B

STATUS: PENDING (queued second on deepseek 4-7 behind hedgehog's TTFT run).

| arm | QuALITY | ContractNLI | held-out distill KL | stage-1 NRMSE |
|---|---|---|---|---|
| 1015v_nu4 champion | .680 | .687 | 0.202 | — |
| 1016_warp free-set (worker 4) | .587 | .567 | 0.2333 | 0.4228 |
| **1016_bandwarp (this arm)** | TBD | TBD | TBD | TBD |

Eval: `kvt evaluate-benchmark`, quality_d50q10 + contractnli_d50q10, letters, n=150,
`--transfer-split ctx`, seed 0 — identical to the 1015 sweep.

## Results — 14B→72B

STATUS: staged (config + override committed); run only if GPU time allows.

## Secondary: basecache scheme-pin re-pin (`4d143d04`)

`tests/kvt/test_basecache.py` pins the source of the code producing cached stage-1
bases. Both pins were stale from W2+W4-era changes whose default paths are
fit-identical (verified per-ref against pin-era worktrees):
ridge_distill 96094049→bd17c298 (af1e1065 metadata-only source_kv_heads fix +
5071cfb0 default-off override/base_fit dispatch), heterofold 90c532ec→e559ce0e
(2a53fca3 validation-only relaxation). No SCHEME bump: no cached base changes
meaning. kvt CPU suite: 313 passed; remaining failures are pre-existing local-env
(no `transformers` on this Mac, CPU float-tolerance) in modules untouched here.
