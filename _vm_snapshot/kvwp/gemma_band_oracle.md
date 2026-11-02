# Gemma-4-E4B -> Gemma-4-31B band oracle on the canonical map (fixg round 10)

This is an eval-time diagnostic; nothing was fitted.

- Map: sup1k_tad_nu4_p128_tok (b8437603d47f1de5).
- Eval: docmath@on on the 60 screen-20 items.
- Engine: decoded on vLLM like the canonical rows (server gemma-4-31b-b300g1, GPU 1). Prefixes were built on GPU 0
  with the HF 31B's own prefill for the native slots.
- What changes: native `k_g` on one half of the 31B's 10 global (k_eq_v) layers. The derived value follows `k_g`. The
  other globals and every sliding slot stay mapped.

Code: fixmaps-gemma 6243a1a0 / a7354d43 / 98975adb. It is a hand port of the fixmaps-qwen layer filter,
`JobConfig.oracle_layers` -> `ArmId.native_layers`, keyed only when set. It also makes a vLLM arm with native slots
load the real receiver for its prefix builds. Log: reports/1029_fix_maps_gemma_log.md "Round 10" (accc36f1).

| arm | key | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | median gen tok | acc finished |
|---|---|---|---|---|---|---|---|---|---|
| canonical (vLLM) | 1990f8c611b643f6 | .117 | .20 | .05 | .10 | 0 | 8 | 4468 | .13 (55) |
| A: native k_g L5-29 (vLLM) | 7eba0e0159fdf563 | .183 | .20 | .05 | .30 | 0 | 7 | 5850 | .20 (56) |
| B: native k_g L35-59 (vLLM) | 34444d7bdf392582 | .383 | .45 | .35 | .35 | 0 | 0 | 2332 | .38 (60) |
| natg all 10 globals (HF, engine caveat) | dcfba7d3da504962 | .450 | .45 | .45 | .45 | 0 | 0 | 1942 | .45 (60) |

Paired 95% bootstrap CIs (10k resamples) over items, n = 60:
- B - canonical: +.267 [+.167, +.383]*. Won 16 / lost 0. Significant in every bucket.
- A - canonical: +.067 [-.017, +.167], n.s. Won 6 / lost 2. Only 64k+ is significant: +.20 [+.05, +.40]*.
- B - A: +.200 [+.083, +.317]*. Won 14 / lost 2. At 64k+: +.05, n.s.
- Across engines (natg is an HF row; the R3 control measured HF minus vLLM canonical at +.017, n.s.):
  - B - natg: -.067 [-.167, +.017], n.s.
  - A - natg: -.267*.

Notes:
- Realized relative `k_g` error removed by the splice:
  - Deep band: .96-1.00.
  - Shallow band: .69-.75.
  - So the deep band is also where the map is worst. Depth and error size are confounded.
- Smoke: inside the band, the exported k and the derived v are bit-exact with natg. Outside it, every global and
  sliding layer is bit-exact with the plain map.
- Injection: external_prefix_cache_hits_total went 0 -> 2.50M -> 5.00M.
- Compared with Qwen (deep .633 vs shallow .233 vs s2 .167): the same direction. Gemma's shallow half keeps a small
  64k+ gain.
- Run size: one seed. About 1.7 GPU-h.
- GPUs 0-1 are free; the server is stopped.
