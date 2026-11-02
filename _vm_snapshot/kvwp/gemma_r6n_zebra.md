# Gemma R6n on zebralogic_r@on (4th reason4 eval)

Gemma-4-E4B -> Gemma-4-31B, vLLM 0.32.0 gemma-4-31b-b300 on B300 (GPU 3; exports GPU 2). Branch fixmaps-gemma @ c0fd2498; full section in reports/1029_fix_maps_gemma_log.md ("Round 9z").
**Item sets.** zebralogic_r has no length buckets. Its strata, which are also its plot_split, are `meta.bucket` =
small / medium / large / xlarge, by search space. The sets come from the same seeded, stratified pair walk:
- dev = items 1-20 per bucket;
- confirm = items 21-40 per bucket.

That gives **80 items per set** (4 buckets x 20), not 60. The walk skips 0 items, and walk(20) ⊂ walk(40) ⊂ walk(50).
The lists are /root/kvt/items/zebralogic_r_{dev,confirm}.txt and ~/kvwp/items/ (/root/kvt/fixg/zebra/items.py).

**Arms.**
- **canonical** sup1k_tad_nu4_p128_tok, rows **683cc3d216ead902**. These are the reason4 rows from 2026-10-28
  (n = 50 per bucket, 200 rows, code 4de9d2ac), on the same server name, vLLM 0.32.0 and B300.
  - The step key resolves to them: the canonical step added 0 rows and the file is unchanged (mtime 2026-10-28).
  - They cover all 160 dev + confirm items, so nothing was decoded for canonical.
- **R6n** `map:sup1k_tad_nu4_p128_tok+kgmlp@71ede71e*k_g@xL756a0e`, rows **fbc843ff2bc2e300** (160 new rows, dev +
  confirm). It uses the gains from /root/kvt/fixg/r9/gains_native.json, as in R9.
- **Injection verified:** `external_prefix_cache_hits_total` rose from 0 to 57,205 over the R6n step. That equals the
  summed context tokens of the 160 items (57,205).

**References** (same items):
- source: E4B native 85bb1fd777f50c21, HF on B300;
- receiver: 31B native 683a4a70e68b3db6, served by vLLM 0.32.0 on B300.

Both are reason4 rows. There is no 31B no-context row for zebralogic_r.

### Results

CIs are paired 95% bootstrap intervals over items (10,000 resamples, seed 0); * means the CI excludes 0. won/lost
counts the items the first arm gets right and the second wrong, and the reverse. cap % = reached 16384 tokens without a
loop stop; loop % = ended by a loop stop. Analyzer output: /root/kvt/fixg/zebra/analyze_zebralogic_r_{dev,confirm}.txt.

| set | arm | all | small | medium | large | xlarge | cap % | loop % | think closed % | median gen tok |
|---|---|---|---|---|---|---|---|---|---|---|
| **confirm (80)** | canonical | .812 | 1.00 | 1.00 | .80 | .45 | 1 | 1 | 98 | 4573 |
| | **R6n** | **.950** | 1.00 | 1.00 | .95 | .85 | 2 | 0 | 99 | 4278 |
| | E4B native (HF) | .838 | 1.00 | .95 | .75 | .65 | 0 | 0 | 100 | 4050 |
| | 31B native (vLLM) | .975 | 1.00 | .95 | 1.00 | .95 | 0 | 1 | 100 | 3996 |
| dev (80) | canonical | .725 | 1.00 | .85 | .65 | .40 | 1 | 0 | 99 | 4377 |
| | R6n | .950 | 1.00 | 1.00 | .95 | .85 | 0 | 0 | 100 | 3690 |
| | E4B native (HF) | .900 | 1.00 | 1.00 | .90 | .70 | 1 | 1 | 99 | 3926 |
| | 31B native (vLLM) | .912 | .95 | 1.00 | .90 | .80 | 2 | 1 | 99 | 3849 |

**Paired contrasts**

| contrast | confirm | dev |
|---|---|---|
| **R6n - canonical** | **+.138 [+.050, +.225]* 13/2** | +.225 [+.138, +.325]* 19/1 |
| R6n - E4B source | +.113 [+.025, +.200]* 11/2 | +.050 [-.025, +.125] 7/3 |
| canonical - E4B source | -.025 [-.113, +.062] 6/8 | -.175 [-.275, -.075]* 3/17 |
| 31B receiver - R6n | +.025 [-.037, +.087] 4/2 | -.037 [-.100, +.025] 2/5 |

R6n - canonical by bucket:

| bucket | confirm | dev |
|---|---|---|
| small | .000, 0/0 | .000, 0/0 |
| medium | .000, 0/0 | +.150 [.000, +.300] 3/0 |
| large | +.150 [.000, +.300] 3/0 | +.300 [+.050, +.550]* 7/1 |
| xlarge | +.400 [+.100, +.650]* 10/2 | +.450 [+.250, +.650]* 9/0 |

Caps and loops are rare in both arms. On confirm, canonical has 1 cap and 1 loop (both xlarge); R6n has 2 caps (one
large, one xlarge) and no loops.

### Readings (no decision)

- **Confirm:** R6n .950 vs canonical .812, +.138 [+.050, +.225]*, 13 won / 2 lost.
  - The gain sits in the large and xlarge buckets. Small and medium are at ceiling for both arms.
- **Map bar:** R6n is above the E4B source on confirm (+.113*). It is within .025 of the 31B native (n.s.).
  Canonical ties the source on confirm (-.025) and is below it on dev (-.175*).
- **Across the 4 reason4 confirm sets,** R6n - canonical:
  - gsminf +.233*
  - docmath +.100, CI touches 0
  - longreason +.117, n.s.
  - zebralogic_r +.138*
- **Caveats:**
  - n = 80 per set, one seed.
  - Canonical rows are from the 10-28 reason4 run, with the same key, engine and hardware but a different session; the
    R6n rows are from today.
  - Dev and confirm are both fresh for zebralogic_r: no arm or parameter was chosen on them.

**GPU time:**
- vLLM server on GPU 3, 07:37-07:53 UTC.
- R6n exports on GPU 2, 07:42-07:52.
- About 0.4 GPU h in total.

The server is stopped. GPUs 2 and 3 are free, with no process of mine left. GPUs 0 and 1, /root/kvc-fixq and the Qwen
files were not touched.

**Artifacts:**
- b300: `/root/kvt/fixg/zebra/{items.py, eval.sh, eval_{canon,r6n}.log, analyze.sh, fixg_analyze.py,
  analyze_zebralogic_r_{dev,confirm}.txt, vllm_start.log}`.
- Rows: `/root/kvt/results/zebralogic_r@on/mapped/gemma-4-e4b__gemma-4-31b/fbc843ff2bc2e300.{jsonl,scores}`.
- Copies: `/workspace/experiments/fixmaps_20261030/gemma/zebralogic/`.

**Code:** `scripts/fixg_analyze.py` gained `--buckets`, for evals whose strata are not the length buckets.
