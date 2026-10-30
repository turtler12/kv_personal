# fixmaps-joint J1 (Gemma-4-E4B -> 31B): context taps + joint stage 2 — log

Copy of ~/kvwp/gemma_taps_joint.md (pod scripts /root/kvt/fixg/j1; artifacts /workspace/kvt/fixmaps_20261030/gemma/).


Branch `fixmaps-joint-gemma` (from `fixmaps-joint-run`); pod checkout `/root/kvc-jointg`; scripts + logs under
`/root/kvt/fixg/j1`, `/root/kvt/logs/fixg_j1_*`. Pipeline `configs/pipelines/fixg-j1-gemma-ctx124.toml`.

## Contrast (one knob)
- Arm J1g = `sup1k_tad_nu4_p128_tok_ctx124_r512`: canonical `sup1k_tad_nu4_p128_tok` + stage-1 context taps
  {1, 2, 4} (rank 512) on `k_g` of the 10 global layers (5, 11, ..., 59), adapters trained jointly under the
  canonical stage-2 KL.
- Held fixed: generic-mix-v4-gemma4 stage-1 pool (200 train / 32 select), type_abs_depth band, nu 4, embed_t_tm1 token
  features, stage-2 data (generic-selfstudy-v4-gemma4, 1536 / 120 rows), lr, patience 128, adapter rank, vLLM engine
  `gemma-4-31b-b300` (B300, vLLM 0.32), reason4 16k budgets, item sets.
- Stage-1 base `sup1k_s1_tad_nu4_tok_ctx124_r512`: tapped stats 93c4df7e (312.6 GB fp64), fit with
  KVT_HELDOUT_DOCS=0 (no stage-1 held-out pass).

## Stage 2 (joint, canonical settings)
Map `d23ada9c644eb3ba` (digest 7d937408d480c072), TP2 on GPUs 2-3, ~15-21 s/step.

| step | 0 | 10 | 20 | 30 | 40 | 60 | 80 | 100 | 120 |
|---|---|---|---|---|---|---|---|---|---|
| J1g held-out KL | .677 | .299 | .264 | **.255** | .283 | .283 | .285 | .297 | .284 |
| canonical held-out KL | .705 | .331 | .279 | .262 | .274 | .249 | .244 | .245 | **.238** |

- J1g best .255 @ step 30, then drifts up to .28-.30 while its train loss also rises (.22-.26 at steps 15-45 ->
  .31-.42 at 65-80). Canonical keeps improving to .238 @ 120.
- Finalized by exact key at step 121 (not improving; canonical best range). The saved map is the step-30 checkpoint.
- Tapped s1 starts better (step 0 KL .677 vs .705), but is worse from step ~40 on.


## Evals: CONFIRM sets (60 items each, positions 21-40 per bucket), vLLM gemma-4-31b-b300, B300
Injection verified: external_prefix_cache_hits_total 0 -> 6.16e6 (gsminf), 8.20e6 (docmath), 9.12e6 (longreason).
Baseline rows: canonical gsminf 6bbcb6cace6c9304 / docmath 1990f8c611b643f6 / longreason 22a8eb768392f181;
R6n gsminf 12e82e4d6c489c9b / docmath a2e5ffb5508292d7 / longreason 55215fc84f51b905.
J1g rows: gsminf 70830c5145a7370f, docmath ea51ee466e2762a5, longreason fd03072b87b031d6.
CIs: paired item bootstrap, 10k resamples (`/root/kvt/fixg/r7/fixg_analyze.py`); * = excludes 0.

| eval | canon | R6n | J1g | J1g - canon | won/lost | J1g - R6n | won/lost |
|---|---|---|---|---|---|---|---|
| gsminf@on | .033 | .267 | .050 | +.017 [-.033, +.067] | 2/1 | -.217 [-.350, -.100]* | 2/15 |
| docmath@on | .267 | .367 | .217 | -.050 [-.167, +.050] | 4/7 | -.150 [-.283, -.033]* | 3/12 |
| longreason@on | .667 | .783 | .483 | -.183 [-.300, -.067]* | 3/14 | -.300 [-.417, -.183]* | 1/19 |

Loop % / cap % (at 16k max_new):

| eval | canon | R6n | J1g |
|---|---|---|---|
| gsminf | 15 / 2 | 18 / 12 | 27 / 3 |
| docmath | 5 / 0 | 2 / 2 | 2 / 0 |
| longreason | 15 / 0 | 5 / 12 | 27 / 7 |

Per bucket (0-16k / 16k-64k / 64k+): longreason J1g .90 / .50 / .05 vs canon .95 / .80 / .25 (J1g loops 60% at 64k+);
docmath J1g .45 / .10 / .10 vs canon .50 / .20 / .10; gsminf J1g .10 / .05 / .00 vs canon .10 / .00 / .00.
References on confirm (R9): 31B native gsminf .683 / docmath .500 / longreason .917; E4B native .167 / .317 / .750;
31B no-context .017 / .067 / .683. Full tables: `/root/kvt/fixg/j1/analyze_<eval>_confirm.txt`.

## Evals: DEV sets (60 items each, positions 1-20 per bucket; already reused, optimistic)
Same engine; injection hits rose in every dev run (e.g. 6.39e6 -> 1.21e7 on gsminf).

| eval | canon | R6n | J1g | J1g - canon | won/lost | J1g - R6n | won/lost | loop / cap % J1g (canon) |
|---|---|---|---|---|---|---|---|---|
| gsminf@on | .017 | .250 | .000 | -.017 [-.050, .000] | 0/1 | -.250 [-.367, -.150]* | 0/15 | 32 / 8 (17 / 0) |
| docmath@on | .117 | .333 | .117 | .000 [-.100, +.083] | 4/4 | -.217 [-.333, -.100]* | 1/14 | 5 / 3 (8 / 0) |
| longreason@on | .750 | .783 | .633 | -.117 [-.233, .000] | 4/11 | -.150 [-.267, -.033]* | 2/11 | 18 / 3 (7 / 0) |

longreason dev 64k+: J1g .25 vs canon .55. Full tables: `/root/kvt/fixg/j1/analyze_<eval>_dev.txt`.

## Diagnostic: held-out k_g NRMSE on the 32 generic select docs (uncentered / centered)
`scripts/fixg_s1_heldout.py` (oracle build path, no chat head). Centered = |x - n| / |n - mu|, mu = per-head native
mean per doc.

| layer | s1 canon | s1 tapped | s2 canon (step 120) | s2 J1g (step 30) |
|---|---|---|---|---|
| 5 | .470 / .498 | .459 / .487 | .562 / .595 | .480 / .508 |
| 11 | .486 / .543 | .483 / .540 | .611 / .683 | .501 / .559 |
| 17 | .502 / .545 | .499 / .541 | .583 / .632 | .521 / .565 |
| 23 | .606 / .666 | .602 / .661 | .678 / .744 | .625 / .686 |
| 29 | .699 / .763 | .698 / .762 | .778 / .849 | .757 / .827 |
| 35 | .736 / .801 | .736 / .801 | .898 / .978 | .813 / .885 |
| 41 | .677 / .734 | .676 / .732 | .792 / .858 | .773 / .837 |
| 47 | .661 / .729 | .659 / .727 | .985 / 1.088 | 1.218 / 1.344 |
| 53 | .678 / .754 | .677 / .753 | .905 / 1.007 | .905 / 1.007 |
| 59 | .533 / .657 | .529 / .651 | 1.056 / 1.301 | 1.334 / 1.643 |
| pooled 5-29 | .562 / .613 | .558 / .609 | .649 / .708 | .589 / .642 |
| pooled 35-59 | .664 / .742 | .662 / .740 | .927 / 1.036 | 1.022 / 1.142 |

- The {1, 2, 4} taps lower stage-1 held-out k_g NRMSE by at most .011 (layer 5); on the deep globals 35-59 by .002.
- Stage 2 moves k_g away from native in both maps (KL does not target slot error); J1g ends further away on 47 / 59.

## Caveats
- The joint s2 map is the step-30 checkpoint (best held-out KL); the canonical map is step 120. Different effective
  training lengths are part of what this run produced, not a separate knob.
- Confirm = 60 items per eval (20 per bucket); CIs are wide; n.s. = tie.
- I did not delete the base Gemma stats (592 GB free at start, above the 420 GB threshold), but 6a6a4d28644c7945 (233 GB) was gone by 05:35 UTC (stats dir mtime; nothing in my step logs removed it). Left on disk: tapped stats 7a85b6c15d79e76a (292 GB), s1 map 1b25648628da16a3 (20 GB), s2 map d23ada9c644eb3ba (20 GB); 296 GB free.
