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

## Results — 7B→72B (deepseek 4-7, 72B sharded on 3; run 02:57–03:39Z)

| arm | QuALITY | ContractNLI | held-out distill KL | stage-1 NRMSE |
|---|---|---|---|---|
| 1015v_nu4 champion (unwarped band) | **.680** | **.687** | **0.202** | 0.4397 (ν2 slot)¹ |
| 1016_warp free-set (worker 4) | .587 [.507, .66] | .567 [.487, .647] | 0.2333 | 0.4228 |
| **1016_bandwarp (this arm)** | .580 [.500, .660] | .593 [.513, .673] | 0.2266 (best @ 159/160) | 0.4227 |
| q25-7B native (A) | .707 | .507 | — | — |
| q25-72B native (B) | .880 | .767 | — | — |

¹ same caveat as WORKER4-RESULTS.md: the ν4-band NRMSE wasn't cached; 0.4397 is the ν2-band
figure on the same captures.

Eval: `kvt evaluate-benchmark`, quality_d50q10 + contractnli_d50q10, letters, n=150,
`--transfer-split ctx`, seed 0 — identical to the 1015 sweep. Mapper
`mapper-k4-l0.01-s16-std0-503e38cab3e6-ridge_distill.safetensors`, digest `fc4c3dc81eef…`,
file sha256 `84ff6f66df3d5c6b88dd…`; base cache `ridge_distill_base-837a8836cd05abfa`
(override digest `1f714854b0e2daf0`, heldout NRMSE 0.42268). Raw:
`raw/1016_bandwarp_7b_{quality,contractnli}.json`.

**Verdict: clear negative, −.100 QuALITY / −.093 ContractNLI vs the champion — statistically
indistinguishable from the free-set warp (.587/.567).** Preserving contiguity, overlap, and
monotonicity while shifting the band centers by the measured S-curve recovers essentially
nothing. The warped stage-1 again reconstructs *better* (NRMSE 0.4227 vs 0.4397) and its
held-out distill KL (0.2266) lands between the champion (0.202) and the free-set warp
(0.2333), yet both evals regress by the same ~.09-.10 as the free set — the fifth instance of
"proxy metrics rank checkpoints, not configs".

**Interpretation.** Worker 4's hypothesis that contiguity is THE load-bearing property is now
falsified in its strong form: a fully contiguous, overlap-preserving band at shifted centers
loses just as badly as decorrelated free sets. The remaining explanation is that the
*proportional-depth alignment itself* is load-bearing: the distill stage (and possibly the
decode-side attention structure) depends on each target layer reading sources at its
depth-proportional location, and any systematic deviation — however structured — breaks it.
Equivalently: the probe's feature-alignment measurements (CKA/R², computed on content-space
K/V in isolation) do not capture what the 72B decoder actually needs from a transplanted
cache. Layer-selection in ANY probe-guided form (free or banded) is now a dead end for this
campaign; the headroom lives elsewhere (capacity, anchors — per round-2's other arms).

## Results — 14B→72B (hannah; launched 03:33Z)

STATUS: **in flight at the round deadline, left running unattended.** hannah's /dev/shm had
been cleared, so the run had to re-capture (14B 80.5 GB done 03:53Z, 72B 134.2 GB done
~04:30Z) and was accumulating the 104.4 GB fp64 CPU stage-1 moments
(`KVT_STAGE1_MOMENTS=force --fit-device cpu`, matching the 1015 14B bases) at 04:45Z.
Distill + evals (~1h) will land after the window. Crash-resume checkpoints the base, logs at
hannah `~/bandwarp_14b_{run,fit}.log`, config `rc-c9a0b21f1e92`; anyone can harvest
`kvt evaluate-benchmark` output or re-run the two evals from the finished mapper. Given the
7B result (and the free-set 14B result), the prior is strongly negative.

## Secondary: basecache scheme-pin re-pin (`4d143d04`)

`tests/kvt/test_basecache.py` pins the source of the code producing cached stage-1
bases. Both pins were stale from W2+W4-era changes whose default paths are
fit-identical (verified per-ref against pin-era worktrees):
ridge_distill 96094049→bd17c298 (af1e1065 metadata-only source_kv_heads fix +
5071cfb0 default-off override/base_fit dispatch), heterofold 90c532ec→e559ce0e
(2a53fca3 validation-only relaxation). No SCHEME bump: no cached base changes
meaning. kvt CPU suite: 313 passed; remaining failures are pre-existing local-env
(no `transformers` on this Mac, CPU float-tolerance) in modules untouched here.
