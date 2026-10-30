

## Round 9s-lc (fixg screen9): overlay vs gains behind R6n's long-context LongBench v2 garbage (evaluation only)

Question: on long contexts, does R6n's breakdown into token garbage come from the kgmlp overlay or from the per-layer
native-RMS `k_g` gains?

**Setup.** Evaluation only; nothing was fitted. LongBench v2 chat, think off, budget_first 2048. Server, GPUs and
code are the same as Round 9s. The pipeline is configs/pipelines/fixg-screen9-lc.toml.
- (a) **overlay only**, `map:sup1k_tad_nu4_p128_tok+kgmlp@71ede71e` (R6n with the gains dropped): row 5dd332377cb5d9c7.
- (b) **gains only**, `map:sup1k_tad_nu4_p128_tok*k_g@xL756a0e` (canonical with R6n's exact per-layer gains, no
  overlay): row 7817a8243c88480e. The label was expressible, so the x1.25 fallback was not needed.
- kvt has no item filter, so both arms ran all 100 screen items, the same ids as the canonical and R6n rows. The
  >= 64k stratum (43 items) is read from those rows; it holds 7 of R6n's 8 garbage items, and the 8th is at 35.8k.
- Injection verified: `external_prefix_cache_hits_total` rose by exactly the summed context tokens of each arm's rows.
  - (a): +6,333,141 (105 rows, incl. 5 retries)
  - (b): +6,055,244 (102 rows, incl. 2 retries)

### Results, 9s-lc (first pass; paired cluster bootstrap over docs, 10k resamples)

| arm | all 100 | >= 64k (n = 43) | < 64k (n = 57) | garbage rows (all / >= 64k) | of R6n's 8 garbage items | length stops (all / >= 64k) |
|---|---|---|---|---|---|---|
| canonical | .430 | .349 | .491 | 0 / 0 | 0 | 2% / 0% |
| R6n (overlay + gains) | .450 | .395 | .491 | 8 / 7 | 8 | 13% / 19% |
| (a) overlay only | .380 | .302 | .439 | 4 / 4 | 3 | 12% / 12% |
| (b) gains only | .460 | .395 | .509 | 1 / 1 | 0 | 5% / 5% |

| contrast | >= 64k | all 100 |
|---|---|---|
| (a) overlay - canonical | -.047 [-.237, +.152] 6/8 | -.050 [-.158, +.056] 10/15 |
| (b) gains - canonical | +.047 [-.116, +.182] 6/4 | +.030 [-.063, +.114] 12/9 |
| R6n - (a) overlay | +.093 [-.061, +.212] 8/4 | +.070 [-.022, +.160] 16/9 |
| R6n - (b) gains | +.000 [-.188, +.211] 7/7 | -.010 [-.130, +.110] 15/16 |
| (a) - (b) | -.093 [-.276, +.104] 4/8 | -.080 [-.190, +.032] 9/17 |
| R6n - canonical | +.047 [-.132, +.229] 7/5 | +.020 [-.090, +.127] 15/13 |

Scoring retries the kvt way (retry-merged) gives (a) .400 and (b) .470; every contrast keeps its sign and stays n.s.

**Garbage detail.** The "garbage" column counts rows by the same heuristic as `degen_lb.py`.
- (a) overlay only: 4 garbage rows, at 67k, 101k, 107k and 122k; 3 of them are R6n garbage items. It also loops in
  words at shorter contexts, for example "no, it's **Elahere**..." at 27k.
- (b) gains only: 1 garbage row, "l l l", at 80.7k. One more row at 98.6k loops character by character
  ("-l-l-u-n-g-i-a"); the heuristic does not count it. Neither is an R6n garbage item.

### Readings, 9s-lc (no decision)

- **Which half breaks.** Garbage counts: R6n 8, overlay alone 4, gains alone 1, canonical 0. The overlay alone
  reproduces half of R6n's breakdowns, on the same long items. The gains alone barely do (1-2 rows, on other
  items). Adding the gains on top of the overlay doubles the count (4 -> 8).
- **Accuracy.** All arms are within n.s. of each other on >= 64k and on all 100 items. By point estimate:
  - overlay-only is lowest: .302 on >= 64k, .380 overall;
  - gains-only (.395 / .460) and R6n (.395 / .450) are level.
- **Caveats.**
  - The garbage counts are small, and the heuristic is crude.
  - One seed, n = 43 for the long stratum, so these are counts, not a test.
  - (b) is a diagnostic arm only.

**GPU time.**
- vLLM server on GPU 3: 09:27-09:59 UTC.
- Exports on GPU 2: 09:30-09:58.
- About 1 GPU-hour in total.

The server is stopped, and GPUs 2 and 3 are free. GPUs 0 and 1 were not touched.

**Artifacts.**
- On the b300, in /root/kvt/fixg/screen9/:
  - `{eval_lc.sh, chain_lc.sh, analyze_lc.sh, degen_lc.py}`, `eval_lc_{mlp,gains}.log`;
  - `analyze_lc{,_merged}.txt`.
- Rows are in /root/kvt-s9/results, and copied into /root/kvt/results.
- Copies: `/workspace/kvt/fixmaps_20261030/gemma/screen9/longctx_ablation/` (rows/, scripts/, analyses, logs).
- Code on fixmaps-gemma: `configs/pipelines/fixg-screen9-lc.toml` and `scripts/fixg_s9_degen.py` (= degen_lc.py).
