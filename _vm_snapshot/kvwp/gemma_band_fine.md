# Gemma-4-E4B -> Gemma-4-31B finer band oracle on the canonical map (fixg R10b)

This is an eval-time diagnostic; nothing was fitted. It splits R10's deep band (native `k_g` on globals 35-59) in two.

- Map: sup1k_tad_nu4_p128_tok (b8437603d47f1de5).
- Eval: docmath@on on the 60 screen-20 items (= docmath dev).
- Engine: vLLM (gemma-4-31b-b300g1, GPU 1), like the canonical rows. Prefixes were built on GPU 0 with the HF 31B's own
  prefill for the native slots.
- What changes: native `k_g` on a subset of the deep globals; the derived value follows. Every other global and every
  sliding slot stays mapped.

Code: unchanged from R10 (fixmaps-gemma 98975adb). Pipeline `configs/pipelines/fixg-r10b-band-fine.toml`.
Log: reports/1029_fix_maps_gemma_log.md "Round 10b" (f3cc4f07).

| arm | key | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | median gen tok | acc finished |
|---|---|---|---|---|---|---|---|---|---|
| A: native k_g L35, L41 | 7a7d47faf5a7a684 | **.400** | .50 | .40 | .30 | 0 | 0 | 2712 | .40 (60) |
| B: native k_g L47, L53, L59 | 3aa4bc04725f176b | **.300** | .35 | .25 | .30 | 0 | 2 | 2114 | .31 (59) |
| R10 deep band L35-59 | 34444d7bdf392582 | .383 | .45 | .35 | .35 | 0 | 0 | 2332 | .38 (60) |
| canonical (vLLM) | 1990f8c611b643f6 | .117 | .20 | .05 | .10 | 0 | 8 | 4468 | .13 (55) |
| natg all 10 globals (HF, engine caveat) | dcfba7d3da504962 | .450 | .45 | .45 | .45 | 0 | 0 | 1942 | .45 (60) |

Paired 95% bootstrap CIs (10k resamples, seed 0) over items, n = 60:
- A - canonical: +.283 [+.167, +.400]*. Won 17 / lost 0. Significant in every bucket (+.30 / +.35 / +.20).
- B - canonical: +.183 [+.083, +.283]*. Won 11 / lost 0. By bucket: +.15 (CI touches 0) / +.20* / +.20*.
- A - B: +.100 [-.017, +.217], n.s. Won 9 / lost 3. At 64k+: .00.
- Deep band - A: -.017 [-.067, +.033], n.s. (1 / 2).
- Deep band - B: +.083 [-.000, +.183] (7 / 2).
- Across engines (R3 control: HF minus vLLM canonical +.017, n.s.):
  - A - natg: -.050 [-.150, +.050], n.s.;
  - B - natg: -.150 [-.250, -.050]*.

Notes:
- Realized relative `k_g` error removed by the splice (first 6 items):
  - A: L35 .95, L41 .86 (mean .90);
  - B: L47 1.09, L53 .95, L59 1.08 (mean 1.04).
  The layers with the smaller error give the larger gain, though A has 2 layers and B has 3.
- Gains are not additive: A + B = +.467, but the union (deep band) = +.267.
- Compared with Qwen (4 middle-deep layers recover everything; the last 4 do nothing):
  - Gemma's 2 middle-deep globals (35, 41) recover everything the deep band and natg do.
  - Gemma's last 3 globals still give +.183*.
- Injection: external_prefix_cache_hits_total went 0 -> 2.50M (A) -> 5.00M (B).
- One seed, dev items, diagnostic only. About 1.7 GPU-h (08:41-09:31 UTC).
- GPUs 0-1 are free; the server is stopped.
- Copies: /workspace/experiments/fixmaps_20261030/gemma/band_fine/
