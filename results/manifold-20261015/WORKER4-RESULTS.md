# Worker 4 — 1016_warp: warped-window ν4 refit (2026-10-15)

Branch `manifold-1015`. Code: `5071cfb0` (layer_override mechanism). GPU: deepseek_host
(8×H100; GPUs coordinated with Worker 2 — fit/eval ran on whichever bank was free, 72B sharded on 3).

## What this arm tests

Worker 3's probe found an S-shaped depth warp between relative-depth windows and empirically
best source layers. This arm refits the 7B→72B champion (1015v_nu4) with the stage-1
source-layer band replaced by each target layer's **greedy top-4 source layers from the probe**
(same capacity as ν4), everything else identical. Also run for 14B→72B on its own best recipe.

## Mechanism (committed, reusable)

- `DistillConfig.layer_override` / `RunConfig.kv_layer_override` / env `KVT_LAYER_OVERRIDE`:
  JSON `{target_layer: [source layers]}` (or a file with a `"layers"` key). Each target layer
  uses its first ν listed layers. Flows into `TargetLayerMap.source_layers`, which the distill
  stage (`DocObjective.map_layer` → `_concat_source_features`) and the artifact save/load path
  already carry through per layer — verified by CPU round-trip tests.
- Hash discipline: enters `run_hash` / `canonical_tag` / base-cache key **only when set**
  (existing runs, slots, and cached bases unchanged; tested).
- Tests: `tests/kvt/test_layer_override.py` (8 CPU tests, all pass): selection semantics,
  resolver forms, fit→save→load keeps `source_layers` == the JSON, override changes the fit,
  moments == full-tensor fit under an override, run-hash discipline.
- 2-doc GPU smoke (distill-smoke, real 7B→72B pair): smoke artifact's `source_layers` ==
  the override JSON (first ν=2 entries), `layer_scheme=override`, digest carried in metadata.

## Override choice (documented)

- **7B→72B: CKA-K greedy top-4** (`sweeps/overrides/warp_q25-7B-to-q25-72B_ckaK.json`,
  digest `c71deb3bca4b5330`). The 7B source has 4 KV heads ≠ 72B's 8, so the probe has **no
  same-head ridge R² for 7B** — CKA is the only ranking available. K-kind over V-kind because
  the probe showed deep-layer V affinity is low everywhere and its argmax unstable
  (WORKER3-RESULTS.md §2), making CKA-V rankings noisy exactly where they diverge most.
  70/80 target layers differ from the ν4 window.
- **14B→72B: ridge R²-K greedy top-4** (`warp_q25-14B-to-q25-72B_r2K.json`, digest
  `33cabd20e32d4e31`): R² is the quantity a ridge fit can exploit and exists for 14B (8 = 8
  KV heads). 80/80 target layers differ from the ν2 window of the rank64 recipe.
- 14B recipe choice: **1015v_rank64** (14B's own best, .720/.660) for comparability with its
  own champion, as the task allowed. Config `sweeps/1016_warp_14b.json` (`rc-553815cc605f`).

## Results — 7B→72B (config `sweeps/1016_warp_7b.json`, `rc-4e44ff640b40`, seed 0)

Eval: `kvt evaluate-benchmark`, quality_d50q10 + contractnli_d50q10, letters, n=150,
`--transfer-split ctx`, paired rows — identical to the 1015 sweep.

| arm | QuALITY | ContractNLI | held-out distill KL | stage-1 NRMSE |
|---|---|---|---|---|
| 1015v_nu4 champion (relative-depth band) | **.680** | **.687** | **0.202** | 0.4397 (ν2 slot)¹ |
| **1016_warp (greedy CKA-K top-4)** | .587 [.507, .66] | .567 [.487, .647] | 0.2333 (best @ step 159/160) | 0.4228 |
| q25-7B native (A) | .707 | .507 | — | — |
| q25-72B native (B) | .880 | .767 | — | — |

¹ the cached ν2-band base on the same captures; the ν4-band NRMSE wasn't cached on this host.
Mapper: `mapper-k4-l0.01-s16-std0-6ef94c35fd98-ridge_distill.safetensors`, digest
`b5ffaad96e6f…`, file sha256 `ad8cc36e0363bbe6…`. Raw: `raw/1016_warp_7b_eval.json`.

**Verdict: clear negative, −.093 QuALITY / −.120 ContractNLI vs the champion.** Retention of
the A→B headroom drops from ~77/90% to 53/54%. Notably the warped base *reconstructs better*
(NRMSE 0.423 vs 0.440) and its distill KL is only slightly worse (0.233 vs 0.202), yet both
evals regress hard — a fourth instance of the campaign's "KL/NRMSE rank checkpoints, not
configs" finding. Interpretation: the probe's CKA/R² measure per-layer feature alignment of
content-space K/V, but the ν-band's *contiguity* (each target layer reads a coherent
neighbourhood; adjacent target layers read overlapping sources) appears to matter more to the
downstream decode than per-layer greedy alignment. The greedy sets are non-contiguous and
decorrelated across neighbouring target layers, which the distill stage could not repair in
160 steps (same budget the band recipe converges in).

## Results — 14B→72B (config `sweeps/1016_warp_14b.json`, `rc-553815cc605f`, seed 0)

<!-- 14B_RESULTS -->

## Reproduce

```
export KVT_SHARD="q25-72B=cuda:0,1,2"           # 72B on 3 GPUs; 4th runs the source + training
kvt learn  --prefill q25-7B  --decode q25-72B --run-config sweeps/1016_warp_7b.json  --fit-device cuda:3
kvt evaluate-benchmark --prefill q25-7B --decode q25-72B --run-config sweeps/1016_warp_7b.json \
  --benchmarks quality_d50q10 contractnli_d50q10 --examples 150 --option-format letters --transfer-split ctx
# 14B stage-1 moments are 104 GB fp64 -> CPU: KVT_STAGE1_MOMENTS=force ... --fit-device cpu
```
