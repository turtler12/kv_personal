# Gemma R6n on screen9chat non-reasoning evals (RULER, MRCR, LoCoMo; QuALITY, LongBench v2; thinking off)

Gemma-4-E4B -> Gemma-4-31B. Question: does R6n hurt, or help, the non-reasoning long-context evals?

**Engine.** vLLM 0.32.0, server gemma-4-31b-b300 (:8102, GPU 3), on an NVIDIA B300. Prefixes were exported on GPU 2. Code
is /root/kvc-fixg @ 1cd822bc. The pipeline is configs/pipelines/fixg-screen9.toml on fixmaps-gemma.

**Items.** These are the suite's own screen sets: n = 100 per eval, `pass = "screen"`, think off, budget_first 2048. All
arms share the same 100 ids.
- MRCR: the pair walk skipped 55 items over the 32k context cap, as it did for the screen9chat rows.
- LoCoMo: the 100 items come from 10 conversations.

## Arms

- **canonical** `map:sup1k_tad_nu4_p128_tok`. The screen9chat canonical rows on disk were HF on H200 (2026-10-25). Their
  keys are 44e91aee / dd61f1e3 / 1c6658d6, and vLLM rows share the HF key. So canonical was **re-decoded on vLLM/B300**
  under the same keys, in a separate hot root, /root/kvt-s9 (symlinks to /root/kvt except `results/`). The HF rows
  are untouched.
- **R6n** `map:sup1k_tad_nu4_p128_tok+kgmlp@71ede71e*k_g@xL756a0e`. This is the generic kgmlp overlay plus per-layer
  native-RMS gains (/root/kvt/fixg/r9/gains_native.json), identical to fixg-zebra / fixg-r9-grid. Row keys:
  - ruler eab370041ea898ab
  - mrcr b467e1d2b5c891ab
  - locomo 1bc0e4a5a7917abf
- **References**, on the same 100 items, all from the 10-25 screen9chat run with budget 2048:
  - canonical HF/H200, the same map on a different engine;
  - E4B native (source), HF/H200;
  - 31B native (receiver), OpenRouter;
  - 31B no-context (qonly), OpenRouter.

**Injection was verified.** `external_prefix_cache_hits_total` rose by exactly the summed context tokens of each arm's
100 items. The increase was the same for both arms:
- ruler: +893,656
- mrcr: +3,352,756
- locomo: +2,277,320

## Results

The metric is the suite scorer's per-item `score`, as in the plots:
- ruler: fraction of needles recalled;
- mrcr: sequence-match ratio;
- locomo: token F1.

CIs are paired 95% bootstrap intervals (10,000 resamples, seed 0) over clusters = docs. For ruler and mrcr, each item
is its own doc. For LoCoMo there are 10 conversations, so the item-level CI is also given. * means the CI excludes 0.
won/lost counts the items where the first arm scores higher, and lower.

| eval | canonical (vLLM) | **R6n (vLLM)** | canonical (HF) | E4B source | 31B receiver | 31B no-ctx |
|---|---|---|---|---|---|---|
| RULER | .640 | **.840** | .618 | .907 | .960 | .010 |
| MRCR | .061 | **.147** | .050 | .283 | .760 | .014 |
| LoCoMo | .336 | **.487** | .330 | .476 | .651 | .235 |

| contrast | RULER | MRCR | LoCoMo (conv clusters) | LoCoMo (items) |
|---|---|---|---|---|
| **R6n - canonical** | **+.199 [+.125, +.277]* 30/2** | **+.087 [+.053, +.123]* 71/25** | **+.152 [+.067, +.248]* 47/18** | +.152 [+.072, +.234]* |
| R6n - E4B source | -.068 [-.141, +.001] 10/16 | -.136 [-.205, -.067]* 33/66 | +.011 [-.063, +.081] 28/33 | +.011 [-.067, +.094] |
| canonical - E4B source | -.267 [-.366, -.171]* 8/37 | -.222 [-.286, -.161]* 17/82 | -.140 [-.206, -.071]* 13/40 | -.140 [-.209, -.071]* |
| 31B receiver - R6n | +.120 [+.065, +.184]* 17/0 | +.613 [+.534, +.689]* 89/11 | +.164 [+.092, +.234]* 42/12 | +.164 [+.095, +.234]* |
| canonical vLLM - HF (engine) | +.022 [-.040, +.087] 12/11 | +.011 [-.006, +.030] 44/46 | +.005 [-.040, +.057] 26/22 | +.005 [-.047, +.058] |

### R6n - canonical by stratum

**RULER, by length:**
- 4k: +.127*, 8/0
- 8k: +.262*, 14/1
- 16k: +.223*, 8/1

**RULER, by task.** The gains are in:
- niah_single_3: +.571*
- niah_multikey_2: +.500*
- niah_multikey_3: +.375*
- cwe: +.362*
- vt: +.229*
- fwe: +.208*

qa_2 is the only negative task, at -.143 (0/1).

**MRCR, by needles.** The gain sits mostly in the easiest setting. R6n also ends fewer items by the length stop (11% vs 23%).
- 2 needles: +.191*, 31/4
- 4 needles: +.033 [-.002, +.064]
- 8 needles: +.022*, 18/12

**LoCoMo, by category:**
- single-hop: +.177*, 23/6
- adversarial: +.381*, 8/0. This category scores abstention; the no-context 31B scores .762 here.
- temporal: +.087*, 8/4
- multi-hop: -.110 [-.270, +.003], 7/7. This is the one negative point estimate; n = 16 and the CI touches 0.
- open-domain: +.023, n = 4.

## Readings (no decision)

- **No eval got worse.** R6n is above canonical on all three retrieval evals, and every CI excludes 0:
  - RULER: +.199, 30 won / 2 lost
  - MRCR: +.087, 71 / 25
  - LoCoMo: +.152, 47 / 18
- **Within-eval negatives.** Two subgroups have negative point estimates, both small n and n.s.:
  - LoCoMo multi-hop: -.110, n = 16
  - RULER qa_2: -.143, n = 7, one item
- **Map bar (beat the source).**
  - LoCoMo: R6n ties the E4B source (+.011).
  - RULER: R6n is just below the source (-.068), with the CI touching 0.
  - MRCR: R6n is still below the source (-.136*).
  - Canonical is below the source on all three (*).
- **Engine check.** Canonical on vLLM matches canonical on HF on all three evals (+.022 / +.011 / +.005, all n.s.).
  The comparison is therefore not an engine artifact.
- **Caveats:**
  - n = 100 screen sets, one seed.
  - The references are the 10-25 rows (HF/H200 for the source, OpenRouter for the receiver), not re-decoded.
  - The screen items were seen in earlier screen9 rounds, but nothing in R6n was fitted or selected on them.

**GPU time.**
- vLLM server on GPU 3: 07:57-08:42 UTC.
- Exports on GPU 2: 07:58-08:41.
- About 1.5 GPU-hours in total.

The server is stopped, and GPUs 2 and 3 are free. GPUs 0 and 1, /root/kvc-fixq and the Qwen files were not touched.

## Artifacts

- On the b300:
  - Scripts, logs and analyses: `/root/kvt/fixg/screen9/{eval.sh, chain.sh, analyze.sh, analyze2.sh, fixg_s9_analyze.py, eval_*.log, analyze_*.txt}`.
  - New rows: `/root/kvt-s9/results/{ruler,mrcr,locomo}@off/mapped/gemma-4-e4b__gemma-4-31b/`. These hold the canonical vLLM
    rows under the HF keys, plus R6n.
  - The R6n rows are also copied into /root/kvt/results; their keys are distinct.
- Copies: `/workspace/experiments/fixmaps_20261030/gemma/screen9/` (rows/, scripts/, analyses, logs).
- Code: `scripts/fixg_s9_analyze.py` and `configs/pipelines/fixg-screen9.toml` on fixmaps-gemma @ 759a90a3 (log section "Round 9s").

## QuALITY and LongBench v2 (MC half, added 09:25 UTC)

The same R6n vs canonical comparison on the suite's two multiple-choice long-context evals, quality_chat and
longbench2_chat (think off, n = 100 screen sets, budget_first 2048, scorer `letter@v1`, score = accuracy).

**Setup.** Same arms, server, GPUs, code (/root/kvc-fixg @ 1cd822bc), and separate hot root /root/kvt-s9 as above.
The pipeline is configs/pipelines/fixg-screen9-mc.toml (only `evals` differs from fixg-screen9.toml).
- canonical re-decoded on vLLM under its HF keys: quality 04fa823210c976b3, longbench2 81b3396116ce791b.
- R6n row keys: quality c4dcfc9e07877dfb, longbench2 a92db261a28ab944.
- QuALITY: the 100 items come from 10 articles, so CIs cluster by article (item-level CIs also given).
- LongBench v2: 100 items from 90 docs. Contexts run 10k-125k tokens. The pair walk skipped 70 items beyond the
  window, as for the screen9chat rows; the receiver/source/q-only references cover the same 100 ids.
- The HF canonical longbench2 row has only 91 of the 100 items, so the engine check uses those 91.

**Injection verified.** `external_prefix_cache_hits_total` rose by exactly the summed context tokens of each arm's rows:
- quality: +634,170 for each arm;
- longbench2: canonical +6,042,035 (102 rows, incl. 2 budget retries), R6n +6,598,540 (108 rows, incl. 8 retries).

### Results

First-pass scores, as in Round 9s. Scoring retries the kvt way (a retry row replaces an out-of-budget first pass)
leaves every vLLM-arm number unchanged; only the E4B source on longbench2 moves (.340 -> .350).

| eval | canonical (vLLM) | **R6n (vLLM)** | canonical (HF) | E4B source | 31B receiver | 31B no-ctx |
|---|---|---|---|---|---|---|
| QuALITY | .640 | **.810** | .640 | .810 | .910 | .290 |
| LongBench v2 | .430 | **.450** | .429 (n = 91) | .340 | .570 | .310 |

| contrast | QuALITY (article clusters) | QuALITY (items) | LongBench v2 (90 doc clusters) |
|---|---|---|---|
| **R6n - canonical** | **+.170 [+.030, +.310]* 23/6** | +.170 [+.070, +.270]* | **+.020 [-.090, +.127] 15/13** |
| R6n - E4B source | +.000 [-.060, +.060] 11/11 | +.000 [-.090, +.090] | +.110 [+.011, +.210]* 19/8 (retry-merged: +.100 [+.000, +.200] 19/9) |
| canonical - E4B source | -.170 [-.260, -.080]* 8/25 | -.170 [-.280, -.060]* | +.090 [-.030, +.210] 21/12 |
| 31B receiver - R6n | +.100 [+.030, +.170]* 13/3 | +.100 [+.030, +.180]* | +.120 [+.011, +.220]* 22/10 |
| R6n - 31B no-ctx | +.520 [+.390, +.650]* 56/4 | | +.140 [+.020, +.260]* 28/14 |
| canonical vLLM - HF (engine) | +.000 [-.090, +.090] 7/7 | +.000 [-.070, +.070] | +.022 [-.062, +.099] 9/7 (91 items) |

**LongBench v2, R6n - canonical by context length** (all n.s.):
- < 32k (n = 35): -.029, 4/5
- 32-64k (n = 22): +.045, 4/3
- >= 64k (n = 43): +.047, 7/5

**Output behaviour.**
- QuALITY: canonical answers bare ("Answer: B") on 61 of 100 items, R6n on 33; median generated tokens 4 vs 85. R6n mostly explains first,
  as the E4B source and the 31B receiver do (median 88 and 104 tokens).
- LongBench v2, degeneration: 8 R6n first passes end in "l / la / de" token garbage (heuristic: > 60% of the words in
  the last 300 characters; `degen_lb.py`). One more, at 71k, slips into "la l l l" mid-answer.
  - Their contexts: 35,768, then 94,639-122,462 tokens. Seven of the eight sit among the 28 items with >= 90k context.
  - Canonical shows none of this on the same items.
  - On these 8 items R6n scores 0/8 and canonical 1/8. On the other 92 items, R6n .489 vs canonical .457.
  - First-pass length stops: R6n 13%, canonical 2%. The 4096-token retries do not recover the degenerate items.

### Readings (no decision)

- **QuALITY:** R6n is above canonical, +.170, 23 won / 6 lost; the CI excludes 0 with article clusters (10) and
  with items. R6n ties the E4B source exactly (.810 vs .810, 11/11), where canonical sits -.170* below it.
  The receiver is still +.100* above R6n.
- **LongBench v2:** R6n ties canonical, +.020 [-.090, +.127], 15/13. Both maps score above the E4B source; R6n's
  margin, +.110, has a CI just above 0 (+.100 with the CI touching 0 when retries are merged). Canonical's margin, +.090,
  is n.s. The receiver is +.120* above R6n.
- **New failure mode:** R6n degenerates into token garbage on 8-9 of the longest LongBench v2 contexts (mostly >= 90k).
  Canonical does not. These are longer than anything in RULER / MRCR / LoCoMo (32k cap) or QuALITY (< 8k).
- **Engine check:** canonical on vLLM matches HF on both evals (+.000, +.022, n.s.).
- **Caveats:**
  - n = 100, one seed, first pass.
  - QuALITY has only 10 articles, hence the wide clustered CI.
  - The references are the 10-25 rows, not re-decoded.

**GPU time (MC half).**
- vLLM server on GPU 3: 08:44-09:23 UTC.
- Exports on GPU 2: 08:47-09:22.
- About 1.3 GPU-hours in total.

The server is stopped, and GPUs 2 and 3 are free. GPUs 0 and 1 were not touched.

**Artifacts (MC half).**
- On the b300, in /root/kvt/fixg/screen9/:
  - `{eval_mc.sh, chain_mc.sh, analyze_mc.sh, degen_lb.py}`, `eval_{quality_chat,longbench2_chat}_*.log`;
  - `analyze_quality_chat{,_byitem,_merged}.txt` and `analyze_longbench2_chat{,_ctx,_merged,_degenerate}.txt`.
- Rows: `/root/kvt-s9/results/{quality_chat,longbench2_chat}@off/mapped/gemma-4-e4b__gemma-4-31b/`. The R6n rows are also
  copied into /root/kvt/results.
- Copies: `/workspace/experiments/fixmaps_20261030/gemma/screen9/` (rows/, scripts/, analyses, logs).
- Code: `scripts/fixg_s9_analyze.py` (new `--merged`, `--ctx-edges`; default output unchanged) and
  `configs/pipelines/fixg-screen9-mc.toml` on fixmaps-gemma.
## Long-context ablation: overlay vs gains behind R6n's LongBench v2 garbage (added 10:05 UTC)

Question: on long contexts, does R6n's breakdown into token garbage come from the kgmlp overlay or from the per-layer
native-RMS `k_g` gains?

**Setup.** Evaluation only; nothing was fitted. LongBench v2 chat, think off, budget_first 2048. Server, GPUs and
code are the same as above. The pipeline is configs/pipelines/fixg-screen9-lc.toml.
- (a) **overlay only**, `map:sup1k_tad_nu4_p128_tok+kgmlp@71ede71e` (R6n with the gains dropped): row 5dd332377cb5d9c7.
- (b) **gains only**, `map:sup1k_tad_nu4_p128_tok*k_g@xL756a0e` (canonical with R6n's exact per-layer gains, no
  overlay): row 7817a8243c88480e. The label was expressible, so the x1.25 fallback was not needed.
- kvt has no item filter, so both arms ran all 100 screen items, the same ids as the canonical and R6n rows. The
  >= 64k stratum (43 items) is read from those rows; it holds 7 of R6n's 8 garbage items, and the 8th is at 35.8k.
- Injection verified: `external_prefix_cache_hits_total` rose by exactly the summed context tokens of each arm's rows.
  - (a): +6,333,141 (105 rows, incl. 5 retries)
  - (b): +6,055,244 (102 rows, incl. 2 retries)

### Results (first pass; paired cluster bootstrap over docs, 10k resamples)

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

### Readings (no decision)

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
- Copies: `/workspace/experiments/fixmaps_20261030/gemma/screen9/longctx_ablation/` (rows/, scripts/, analyses, logs).
- Code on fixmaps-gemma: `configs/pipelines/fixg-screen9-lc.toml` and `scripts/fixg_s9_degen.py` (= degen_lc.py).
