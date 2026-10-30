# Gemma-4 R6n: a better generic map for Gemma-4-E4B → Gemma-4-31B

R6n is the canonical Gemma map plus two small, generic additions on the receiver's 10 global (full-attention) key slots.
- It beats the canonical map on 8 of 9 evals (6 significant) and ties on the 9th.
- It is trained only on the canonical generic data, costs little to apply, and leaves the receiver unchanged.
- Status: experiment branch `fixmaps-gemma` only. It is not on lily, and the overlay/gain options are experiment-only
  config fields.

Arm label: `map:sup1k_tad_nu4_p128_tok+kgmlp@71ede71e*k_g@xL756a0e`

## 1. What it is
Three parts, applied in this order when the mapped cache is built:

| part | what | file | size |
|---|---|---|---|
| canonical map | `sup1k_tad_nu4_p128_tok`, run key `b8437603d47f1de5`, digest `c9fc4926a5bb48a8` (stage-1 ridge + stage-2 KL, bf16) | `canonical/map.safetensors` + `record.json` | see §6 |
| k_g overlay | a residual MLP on the canonical map's `k_g` output for the 31B's 10 global layers (5, 11, …, 59): `k_g ← k_g + V·gelu(U·x + b1)` | `kgmlp_generic.safetensors` (sha256[:16] `71ede71e79751c4a`, fp32) | 2.6 GB |
| per-layer gains | multiply the overlaid `k_g` of each global layer by g_l = RMS(native k_g) / RMS(overlaid k_g) | `gains_native.json` | — |

The overlay:
- Each layer's MLP has 1 hidden layer of width 4096 and an exact-erf GELU. The last layer is zero-initialised, so it
  starts as the canonical map.
- x is the canonical map's own input features for that slot.
- File metadata: `format = kvt-map-overlay-v1`, `base_digest` = the canonical map digest, `activation`.

The gains (rounded to 4 d.p., as used in every eval):

| layer | 5 | 11 | 17 | 23 | 29 | 35 | 41 | 47 | 53 | 59 |
|---|---|---|---|---|---|---|---|---|---|---|
| g_l | 1.0657 | 1.0788 | 1.0967 | 1.1978 | 1.3073 | 1.3433 | 1.2694 | 1.2471 | 1.2681 | 1.1406 |

The sliding-window slots (`k_sw`, `v_sw`) and everything else are the canonical map unchanged. Gemma's global layers
are k_eq_v (v = v_norm(k_g / w)), so the key gain does not rescale V.

## 2. How it was made (all generic; nothing touches an eval benchmark)
- **Data:** the canonical stage-1 pool `generic-mix-v4-gemma4`, i.e. the same DocSet canonical stage 1 used.
  - 200 train + 32 select docs of 32,768 tokens; families chat 38, multichat 38, code/dialogue/puzzle/web 39 each.
  - DocSet sha `92677ed4c4ba7464`.
  - For each doc: the mapped prefix is built exactly as at eval time, with native `k_g` captured alongside. Every 8th
    row is kept, giving 819,200 train rows and 131,072 select rows per layer.
- **Overlay training** (`scripts/fixg_r5_mlp.py select_pool → capture → train → fold`):
  - k_g MSE only, per layer, centered;
  - lr 1e-3, wd 1e-4, batch 8192, warmup 200, at most 30 epochs;
  - early stopping on the 32 select docs (eval every 250 steps, patience 6).
  - Takes ~25 min of capture plus <1 min of training per layer on B300s.
- **Gains** (`scripts/fixg_r9_gains_native.py`): g_l = RMS(native k_g) / RMS(overlaid k_g), measured on the 32 generic
  select docs. No constant and no eval items.
- **Why it works** (MAP_LESSONS P15/P18):
  - The overlay is a generic refit of the global keys. It cuts held-out k_g error 11-34% vs canonical. In most layers
    the MLP adds little over a linear refit, so read it as "a better key predictor", not "nonlinearity matters".
  - But any MSE predictor shrinks toward the conditional mean. Smaller keys mean flatter attention, and attention mass
    leaks to the native sink rows.
  - The gains restore the native key scale, and with it the attention temperature.
  - Neither part alone is the recipe: the overlay alone ties canonical on docmath (.117), and a flat x1.25 gain is
    weaker (docmath .317-.333 vs R6n's .383).

## 3. Results (vLLM, the Gemma pair's one engine; paired 95% bootstrap, 10k; * = CI excludes 0)
| eval (item set, n) | canonical | R6n | R6n − canonical (won/lost) | E4B source | 31B receiver |
|---|---|---|---|---|---|
| gsminf @on (confirm, 60) | .033 | .267 | +.233 [+.133,+.350]* (14/0) | .167 | |
| docmath @on (confirm, 60) | .267 | .367 | +.100 [.000,+.217] (9/3) | .317 | |
| longreason @on (confirm, 60) | .667 | .783 | +.117 [−.017,+.250] (13/6) | .750 | |
| zebralogic_r @on (confirm, 80) | .812 | .950 | +.138 [+.050,+.225]* (13/2) | .838 | .975 |
| RULER @off (screen, 100) | .640 | .840 | +.199* (30/2) | .907 | .960 |
| MRCR @off (screen, 100) | .061 | .147 | +.087* (71/25) | .283 | .760 |
| LoCoMo @off (screen, 100) | .336 | .487 | +.152* (47/18) | .476 | .651 |
| QuALITY @off (screen, 100) | .640 | .810 | +.170 [+.030,+.310]* (23/6) | .810 | .910 |
| LongBench v2 @off (screen, 100) | .430 | .450 | +.020 [−.090,+.127] (15/13) | .340 | .570 |

- Dev sets agree (gsminf +.233*, docmath +.217*).
- Canonical is below the source on gsminf, docmath and longreason. R6n is above or tied with the source on 7 of 9 evals.
- Item sets and protocol: ~/kvwp/EVAL_PROTOCOL.md (dev = positions 1-20 per bucket, confirm = 21-40).
- Per-run write-ups: ~/kvwp/gemma_r6_replication.md, gemma_r6n_zebra.md, gemma_r6n_screen9.md.
- Full log: reports/1029_fix_maps_gemma_log.md.

## 4. Known weakness: contexts beyond ~64k
On LongBench v2, R6n degenerates into token garbage on 8 of 100 items, 7 of them at 95-123k tokens. Canonical has 0.

| arm (LongBench v2, n=100) | accuracy | garbage rows |
|---|---|---|
| canonical | .430 | 0 |
| R6n | .450 | 8 |
| overlay only | .380 | 4 |
| gains only (diagnostic) | .460 | 1 |

- The overlay was trained on docs of ≤32k tokens and extrapolates badly past that; the gains amplify it.
- Fix (not yet done): train the overlay and fit the gains on long generic docs (64-128k from the canonical pool,
  length-matched, never domain-matched), then re-check LongBench v2.
- Until then, treat R6n as validated up to ~64k context.

## 5. How to use it
On branch `fixmaps-gemma` (code at 4411fe08 or later), in a pipeline job:

```toml
[[jobs]]
pair = "gemma-4-e4b__gemma-4-31b"
maps = ["sup1k_tad_nu4_p128_tok"]
arms = ["map:sup1k_tad_nu4_p128_tok"]
mapped = "vllm:gemma-4-31b-<server>"
map_overlay = "<dir>/kgmlp_generic.safetensors"
map_gain_slots = ["k_g"]
map_gain_layers = { "5" = 1.0657, "11" = 1.0788, "17" = 1.0967, "23" = 1.1978, "29" = 1.3073, "35" = 1.3433, "41" = 1.2694, "47" = 1.2471, "53" = 1.2681, "59" = 1.1406 }
```

- The canonical map must be in the durable root under `maps/gemma-4-e4b__gemma-4-31b/b8437603d47f1de5/`.
- The overlay's `base_digest` must equal the canonical map digest `c9fc4926a5bb48a8`; the loader checks it.
- Reference pipeline: `configs/pipelines/fixg-r9-grid.toml` (third job = R6n).
- Code: `kvt/maps/overlay.py` (overlay format and loading); `JobConfig.map_overlay` / `map_gain_layers` in
  `kvt/config/schema.py` (experiment-only; keyed only when set).
- Moving it to lily would mean promoting those two fields (or folding the overlay and gains into the map artifact) and
  logging a decision row in docs/CANONICAL_RECIPE.md.

## 6. Where the files are
- **Durable copy:** `/workspace/experiments/fixmaps_20261030/maps/gemma_r6n/`, holding `kgmlp_generic.safetensors`
  and `gains_native.json`. The per-layer training checkpoints were deleted; the overlay is their fold.
- **Canonical map:** `/workspace/kvt/maps/gemma-4-e4b__gemma-4-31b/b8437603d47f1de5/`.
- **Lead VM:** `~/kv_cache/weights/gemma-4-e4b__gemma-4-31b/`, holding the canonical map plus `r6n/` (overlay + gains,
  sha256-checked).
- **Off-site:** Cloudflare R2 `onetriangle-research`, under `lily_vm/weights/` and `lily_workspace/`.
