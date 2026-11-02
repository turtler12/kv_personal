## Round 7 (fixg R7): replication of the R6 map on fresh items (evaluation only)

**What ran.** The R6 arm was run unchanged: the canonical map sup1k_tad_nu4_p128_tok (b8437603d47f1de5), the generic
kgmlp overlay 71ede71e79751c4a and the 10 per-layer `k_g` gains from R6. Label
`map:sup1k_tad_nu4_p128_tok+kgmlp@71ede71e*k_g@xLd14151`. It was compared with the plain canonical map. Nothing was
fitted or tuned. Every arm decodes on vLLM gemma-4-31b-b300 (:8102, GPU 3); the R6 prefixes were exported on GPU 2.
Held fixed from R6: thinking on, budget_first 16384, no retry, seed 0, loop stop, temp 1.0 / top_p .95 / top_k 64, the
pinned E4B / 31B revisions, KVT_DURABLE=/root/kvt-fixg-durable. Pipeline `configs/pipelines/fixg-r7-rep-docmath.toml`
(docmath screen_n 40, longreason n 20). Steps were run by exact key with `python -m kvt step`
(/root/kvt/fixg/r7/eval.sh). No runner was used.

**Items.**
- **DocMath (disjoint):** items 21-40 per bucket of the same seeded, stratified pair walk that produced screen-20. That
  gives 60 items, 20 each in 0-16k / 16k-64k / 64k+. Checked: walk(20) equals screen20_docmath_ids.txt exactly, and
  walk(20) is a subset of walk(40). The replication set is walk(40) minus screen-20, with 0 overlap
  (/root/kvt/fixg/r7/rep_docmath_ids.txt).
- **LongReason:** set up for this pair on vLLM, so it was used, not gsminf. It uses its own screen-20: 20 per bucket,
  60 items, 0 skipped (/root/kvt/fixg/r7/screen20_longreason_ids.txt).

**Canonical rows reused, not re-decoded.** The canonical arm's step keys resolved to rows that already exist on the
same vLLM server. Its steps added 0 rows.
- DocMath 1990f8c611b643f6: 150 rows (50 per bucket), from the improve session, copied from /root/kvt/fixg/ref into
  results/.
- LongReason 22a8eb768392f181: 150 rows, from the reason4 run on 2026-10-28, served by vllm-0.32.0 gemma-4-31b-b300.

The R6 arm decoded 60 new docmath rows (appended to 025eeb89a843f935) and 60 longreason rows (605ed127b982610e). A
backup of the pre-R7 R6 docmath file is in /root/kvt/fixg/r7/bak/.

**Injection verified.** `external_prefix_cache_hits_total` rose 0 -> 5.51M over the R6 docmath step and 122k -> 5.51M
over the R6 longreason step.

### Results

Column definitions: cap % = rows that hit 16384 tokens with no loop stop; loop % = rows ended by a loop stop. CIs are
paired 95% bootstrap intervals (10,000 resamples, seed 0); * means the CI excludes 0.

**docmath@on, 60 disjoint items**

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok |
|---|---|---|---|---|---|---|---|---|
| R6 overlay + gains (025eeb89a843f935) | **.383** | .60 | .35 | .20 | 2 | 2 | 97 | 3739 |
| canonical (1990f8c611b643f6) | .267 | .50 | .20 | .10 | 0 | 5 | 95 | 4104 |

- **R6 - canonical: +.117 [+.000, +.250], 11 won / 4 lost.** Not significant: the lower bound sits at 0, and 3.6% of
  resamples are <= 0.
- By bucket:

  | bucket | R6 - canonical | won / lost |
  |---|---|---|
  | 0-16k | +.100 [-.150, +.350] | +4 / -2 |
  | 16k-64k | +.150 [.000, +.300] | +3 / -0 |
  | 64k+ | +.100 [-.150, +.350] | +4 / -2 |

- Loops: canonical 15% in the 64k+ bucket, R6 5%. Caps: one R6 row at 64k+.

**longreason@on, screen-20 (60 items)**

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok |
|---|---|---|---|---|---|---|---|---|
| R6 overlay + gains (605ed127b982610e) | .767 | .85 | .85 | .60 | 2 | 8 | 90 | 1350 |
| canonical (22a8eb768392f181) | .750 | .90 | .80 | .55 | 0 | 7 | 93 | 1754 |

- **R6 - canonical: +.017 [-.083, +.117], 5 won / 4 lost.** A tie.
- By bucket:

  | bucket | R6 - canonical | won / lost |
  |---|---|---|
  | 0-16k | -.050 [-.150, .000] | +0 / -1 |
  | 16k-64k | +.050 [.000, +.150] | +1 / -0 |
  | 64k+ | +.050 [-.200, +.300] | +4 / -3 |

- Loops at 64k+: R6 25%, canonical 15%.

**Context: docmath, 120 items = screen-20 + disjoint (description only).** These are not independent evidence: half
are the reused screen items.

| arm | all | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| R6 | .400 | .53 | .38 | .30 |
| canonical | .192 | .35 | .12 | .10 |

R6 - canonical: +.208 [+.125, +.292]*, 29 won / 4 lost.

### Readings (no decision)

- **The size of the gain did not replicate.** On fresh docmath items R6 still leads canonical by +.117, but the CI
  touches 0. On the screen items the lead was +.300 [+.183, +.417]*.
- **Most of the shrink is in the canonical arm, not R6.** Canonical scores .267 on the fresh items against .117 on
  screen-20. R6 is roughly stable: .383 against .417. The screen items were unusually hard for the canonical map,
  which inflated the original contrast.
- **The fresh-item gap is now about the size of R6's old margin over the x1.25 control (+.100).** x1.25 was not
  re-run on the fresh items; that was not in scope.
- **LongReason: no effect.** R6 ties canonical (.767 vs .750). Both arms are near the ceiling at 0-16k and 16k-64k.

**GPU time:** vLLM server 23:54-00:20 UTC on GPU 3; R6 exports 23:56-00:19 on GPU 2. About 0.9 GPU h. Server stopped;
GPUs 2 and 3 are free, with no process of mine left. GPUs 0 and 1 were not touched.

**Artifacts (b300):**
- `/root/kvt/fixg/r7/{eval.sh, eval_*.log, vllm_start.log, rep_docmath_ids.txt, screen20_longreason_ids.txt,
  all120_docmath_ids.txt, analyze_docmath_rep.txt, analyze_longreason.txt, analyze_docmath_all120.txt, bak/}`
- Rows under `/root/kvt/results/{docmath,longreason}@on/mapped/gemma-4-e4b__gemma-4-31b/`

**Code:** `scripts/fixg_analyze.py` gained `--exclude` and `--pipeline/--eval` (buckets from item meta, for longreason,
whose scores carry no bucket).

## Round 8 (fixg R8): canonical x1.25 control on the R7 items (evaluation only)

**What ran.** This is the R4 arm, unchanged: the canonical map sup1k_tad_nu4_p128_tok (b8437603d47f1de5) with a
map-side gain of 1.25 on its mapped `k_g` rows, on the 31B's 10 global layers. There is no overlay and there are no
per-layer gains. Label `map:sup1k_tad_nu4_p128_tok*k_g@x1.25`. It was decoded on the R7 items:
- docmath: the 60 disjoint items, /root/kvt/fixg/r7/rep_docmath_ids.txt
- longreason: screen-20, 60 items, /root/kvt/fixg/r7/screen20_longreason_ids.txt

Nothing was fitted or tuned. Pipeline `configs/pipelines/fixg-r8-x125-rep.toml` is the R7 pipeline with the overlay and
layer gains replaced by `map_gain = 1.25`, `map_gain_slots = ["k_g"]`, exactly as in fixg-r4-gain125. It runs on the
same vLLM server (gemma-4-31b-b300, :8102, GPU 3), with exports on GPU 2. Everything else is held fixed from R6/R7:
thinking on, budget_first 16384, no retry, seed 0, loop stop, temp 1.0 / top_p .95 / top_k 64, the pinned revisions,
and KVT_DURABLE=/root/kvt-fixg-durable. Steps were run by exact key with `python -m kvt step` through
/root/kvt/fixg/r8/eval.sh. No runner was used.

**Rows.**
- **DocMath:** the step key resolved to the R4 result key **f20d8c068185c1c5**. Its 60 screen-20 rows were reused, and
  60 new rows were appended, giving 120. A pre-R8 backup is in /root/kvt/fixg/r8/bak/.
- **LongReason:** new key **44d314fd28caf297**, 60 rows.
- **Comparison arms (rows reused, not re-decoded):** canonical 1990f8c611b643f6 / 22a8eb768392f181, and R6
  025eeb89a843f935 / 605ed127b982610e.

**Injection verified.** `external_prefix_cache_hits_total` rose from 0 to 5.51M over the two steps, which ran side by
side on one server.

### Results

Column definitions are as in R7. CIs are paired 95% bootstrap intervals (10,000 resamples, seed 0). * means the CI
excludes 0.

**docmath@on, 60 disjoint items**

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok |
|---|---|---|---|---|---|---|---|---|
| R6 overlay + gains (025eeb89a843f935) | .383 | .60 | .35 | .20 | 2 | 2 | 97 | 3739 |
| **canonical x1.25 (f20d8c068185c1c5)** | **.333** | .55 | .30 | .15 | 0 | 0 | 100 | 3676 |
| canonical (1990f8c611b643f6) | .267 | .50 | .20 | .10 | 0 | 5 | 95 | 4104 |

| contrast | all | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| x1.25 - canonical | +.067 [-.033, +.167], +7 / -3 | +.050 [-.150, +.250] | +.100 [.000, +.250] | +.050 [-.100, +.200] |
| **R6 - x1.25** (direction at matched scale) | **+.050 [-.033, +.133], +5 / -2** | +.050 [-.100, +.200] | +.050 [.000, +.150] | +.050 [-.100, +.200] |
| R6 - canonical (R7, unchanged) | +.117 [+.000, +.250], +11 / -4 | +.100 | +.150 | +.100 |

- Loop stops: x1.25 0% (canonical 15% at 64k+, R6 5%).
- Caps: x1.25 0%.

**longreason@on, screen-20 (60 items)**

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok |
|---|---|---|---|---|---|---|---|---|
| R6 overlay + gains (605ed127b982610e) | .767 | .85 | .85 | .60 | 2 | 8 | 90 | 1350 |
| **canonical x1.25 (44d314fd28caf297)** | **.750** | .80 | .85 | .60 | 0 | 7 | 93 | 1478 |
| canonical (22a8eb768392f181) | .750 | .90 | .80 | .55 | 0 | 7 | 93 | 1754 |

| contrast | all | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| x1.25 - canonical | +.000 [-.117, +.117], +6 / -6 | -.100 [-.250, .000] | +.050 [.000, +.150] | +.050 [-.250, +.350] |
| **R6 - x1.25** | **+.017 [-.067, +.100], +4 / -3** | +.050 [.000, +.150] | .000 | .000 [-.250, +.250] |

- Loop stops at 64k+: x1.25 15%, canonical 15%, R6 25%. x1.25 also has one loop at 0-16k (5%).

**Context: docmath, 120 items = screen-20 + disjoint (description only).** Half of these items are the reused screen
items that R4/R6 were selected on, so this table is not independent evidence.

| arm | all | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| R6 | .400 | .53 | .38 | .30 |
| x1.25 | .325 | .42 | .30 | .25 |
| canonical | .192 | .35 | .12 | .10 |

Paired differences on the 120 items:
- x1.25 - canonical: +.133 [+.058, +.208]*, +20 / -4
- R6 - x1.25: +.075 [+.017, +.142]*, +12 / -3
- R6 - canonical: +.208 [+.125, +.292]*

### Readings (no decision)

- **Fresh docmath: neither step is significant on its own.**
  - Scale: x1.25 - canonical is +.067, CI [-.033, +.167].
  - Direction at matched scale: R6 - x1.25 is +.050, CI [-.033, +.133].
  - Both point the same way and roughly split R6's +.117 over canonical.
  - On screen-20, R4/R6 had measured x1.25 - canonical at +.200* and R6 - x1.25 at +.100*. Both shrink on fresh items.
- **x1.25 is stable across item sets:** .317 on screen-20, .333 on fresh. As in R7, most of the shrink comes from
  canonical (.117 to .267).
- **x1.25 removes loop stops on docmath.** It has 0% loops on the fresh items, against canonical 15% at 64k+.
- **LongReason: all three arms tie** (.750 / .767 / .750).

**GPU time:**
- vLLM server on GPU 3, 00:21-00:44 UTC.
- Exports on GPU 2, 00:24-00:43 (docmath and longreason side by side).
- About 0.8 GPU h in total.

The server is stopped. GPUs 2 and 3 are free, with no process of mine left. GPUs 0 and 1 were not touched.

**Artifacts (b300):** `/root/kvt/fixg/r8/{eval.sh, eval_x125_docmath.log, eval_x125_longreason.log, vllm_start.log,
analyze.sh, analyze_docmath_rep.txt, analyze_longreason.txt, analyze_docmath_all120.txt, bak/}`.

## Round 9 (fixg R9): the fixed eval grid (dev + confirm x 3 evals) for canonical, x1.25, R6 and R6n (evaluation only)

**Protocol** (~/kvwp/EVAL_PROTOCOL.md). Every row was decoded on vLLM 0.32.0, server gemma-4-31b-b300 (:8102), on an
NVIDIA B300; all rows are stage 2. Settings: thinking on, budget_first 16384, no retry, seed 0, loop stop,
temp 1.0 / top_p .95 / top_k 64, pinned E4B ee0ef602 / 31B 842da379. KVT_DURABLE=/root/kvt-fixg-durable.
Steps were run by exact key with `python -m kvt step` (/root/kvt/fixg/r9/eval.sh). Pipeline:
`configs/pipelines/fixg-r9-grid.toml`, screen_n 40 per bucket. No runner. Nothing was fitted on eval items.

**Item sets.** All three evals use the same seeded, stratified pair walk:
- dev = items 1-20 per bucket (60);
- confirm = items 21-40 per bucket (60).

Lists are in /root/kvt/items/ and ~/kvwp/items/ as `<eval>_{dev,confirm}.txt`. Checks:
- walk(20) is nested in walk(40) for all three evals.
- docmath dev equals screen20_docmath_ids.txt, and docmath confirm equals the R7 replication set.
- longreason dev equals the R7 screen-20.
- gsminf and longreason skip 0 items; docmath skips 17 (over the pair's window).

**Arms.** Each differs from canonical by the knob named:
- **canonical** sup1k_tad_nu4_p128_tok (b8437603d47f1de5). Existing rows were reused; the step keys resolve to them
  and added 0 rows. They were decoded on the same server and hardware on 2026-10-28:
  - gsminf 6bbcb6cace6c9304
  - docmath 1990f8c611b643f6
  - longreason 22a8eb768392f181
- **x1.25**: map-side gain 1.25 on mapped `k_g` (the R4 arm). **Diagnostic reference only:** 1.25 was picked on
  docmath screen-20 = dev.
- **R6**: generic kgmlp overlay 71ede71e plus per-layer gains g_l = 1.25 * RMS(canon) / RMS(overlay). Label
  `...*k_g@xLd14151`.
- **R6n** (new, coordinator request): the same overlay plus per-layer gains g_l = RMS(native k_g) / RMS(overlay k_g).
  - Measured on the 32 generic select docs of the canonical pool generic-mix-v4-gemma4 (docs sha 92677ed4c4ba7464).
  - Uses the R6 machinery (`scripts/fixg_r9_gains_native.py`), with no constant.
  - Label `...+kgmlp@71ede71e*k_g@xL756a0e`. R6n differs from R6 only in the gain values.

**R6n gains** (/root/kvt/fixg/r9/gains_native.json). The plain gains were evaluated. The centered gains match the RMS
about the per-channel row mean; they were computed and reported only, not evaluated. "R6 keys / native" is R6's
resulting key RMS over native, so R6n = 1.000 by construction.

| layer | 5 | 11 | 17 | 23 | 29 | 35 | 41 | 47 | 53 | 59 |
|---|---|---|---|---|---|---|---|---|---|---|
| R6n plain g_l | 1.066 | 1.079 | 1.097 | 1.198 | 1.307 | 1.343 | 1.269 | 1.247 | 1.268 | 1.141 |
| centered g_l (not run) | 1.072 | 1.095 | 1.115 | 1.248 | 1.383 | 1.438 | 1.328 | 1.318 | 1.364 | 1.225 |
| R6 g_l | 1.264 | 1.307 | 1.276 | 1.312 | 1.338 | 1.468 | 1.372 | 1.668 | 1.542 | 1.783 |
| canonical RMS / native | .949 | .969 | .931 | .877 | .819 | .874 | .865 | 1.070 | .973 | 1.251 |
| R6 keys / native | 1.186 | 1.211 | 1.164 | 1.096 | 1.024 | 1.093 | 1.081 | 1.337 | 1.216 | 1.563 |

**Rows.**
- New, 120 each: gsminf x1.25 619542ca794cc46f, R6 fd4b5c03d04dae1c, R6n 12e82e4d6c489c9b; docmath R6n
  a2e5ffb5508292d7; longreason R6n 55215fc84f51b905.
- Appended confirm (60 to 120): longreason x1.25 44d314fd28caf297, R6 605ed127b982610e.
- docmath x1.25 / R6 were already complete (f20d8c068185c1c5 / 025eeb89a843f935).
- Pre-R9 backups are in /root/kvt/fixg/r9/bak/.
- **Injection verified:** `external_prefix_cache_hits_total` rose from 0 to 27.2M over the run.

**References.** Same items; native rows with their engines:

| set | 31B native (vLLM, B300) | 31B no-context (vLLM, B300) | E4B native (HF, B300) |
|---|---|---|---|
| gsminf dev / confirm | .633 / .683 | .000 / .017 | .217 / .167 |
| docmath dev / confirm | .450 / .500 | .050 / .067 | .367 / .317 |
| longreason dev / confirm | .933 / .917 | .333 / .683 | .700 / .750 |

### Results

Column notes:
- CIs are paired 95% bootstrap over items (10,000 resamples, seed 0); * = CI excludes 0.
- won/lost = items the first arm gets right and the second wrong, and vice versa.
- cap % = hit max_new without a loop stop; loop % = loop stop.
- Analyzer output: /root/kvt/fixg/r9/analyze_<eval>_<set>.txt.

**Arm scores**

| eval / set | canonical | x1.25 (diag) | R6 | R6n |
|---|---|---|---|---|
| gsminf dev | .017 | .067 | .283 | .250 |
| **gsminf confirm** | .033 | .083 | .167 | **.267** |
| docmath dev | .117 | .317 | .417 | .333 |
| **docmath confirm** | .267 | .333 | .383 | **.367** |
| longreason dev | .750 | .750 | .767 | .783 |
| **longreason confirm** | .667 | .733 | .767 | **.783** |

**Paired contrasts**

| eval / set | x1.25 - canon | R6 - x1.25 | R6 - canon | R6n - canon | R6n - R6 |
|---|---|---|---|---|---|
| gsminf dev | +.050 [-.017, +.117] 4/1 | +.217 [+.100, +.333]* 14/1 | +.267 [+.167, +.383]* 16/0 | +.233 [+.117, +.350]* 15/1 | -.033 [-.167, +.100] 8/10 |
| **gsminf confirm** | +.050 [-.017, +.117] 4/1 | +.083 [-.033, +.200] 9/4 | +.133 [+.050, +.217]* 8/0 | **+.233 [+.133, +.350]* 14/0** | **+.100 [-.017, +.217] 10/4** |
| docmath dev | +.200 [+.100, +.317]* 13/1 | +.100 [+.017, +.200]* 7/1 | +.300 [+.183, +.417]* 18/0 | +.217 [+.117, +.333]* 13/0 | -.083 [-.150, -.017]* 0/5 |
| **docmath confirm** | +.067 [-.033, +.167] 7/3 | +.050 [-.033, +.133] 5/2 | +.117 [.000, +.250] 11/4 | **+.100 [.000, +.217] 9/3** | **-.017 [-.100, +.067] 3/4** |
| longreason dev | .000 [-.117, +.117] 6/6 | +.017 [-.067, +.100] 4/3 | +.017 [-.083, +.117] 5/4 | +.033 [-.083, +.150] 7/5 | +.017 [-.033, +.083] 2/1 |
| **longreason confirm** | +.067 [-.067, +.200] 10/6 | +.033 [-.083, +.150] 8/6 | +.100 [-.033, +.233] 12/6 | **+.117 [-.017, +.250] 13/6** | **+.017 [-.083, +.117] 5/4** |

R6n - x1.25 (diagnostic):
- gsminf: dev +.183*, confirm +.183 [+.050, +.317]*
- docmath: dev +.017, confirm +.033 [-.067, +.133]
- longreason: dev +.033, confirm +.050 [-.083, +.183]

**Generation diagnostics, cap % / loop %**

| eval / set | canonical | x1.25 | R6 | R6n |
|---|---|---|---|---|
| gsminf dev | 0 / 17 | 7 / 20 | 15 / 37 | 12 / 28 |
| gsminf confirm | 2 / 15 | 5 / 23 | 20 / 27 | 12 / 18 |
| docmath dev | 0 / 8 | 0 / 5 | 0 / 0 | 0 / 0 |
| docmath confirm | 0 / 5 | 0 / 0 | 2 / 2 | 2 / 2 |
| longreason dev | 0 / 7 | 0 / 7 | 2 / 8 | 5 / 3 |
| longreason confirm | 0 / 15 | 0 / 18 | 2 / 10 | 12 / 5 |

Where the caps and loops sit:
- gsminf confirm, think closed %: canonical 83, x1.25 72, R6 55, R6n 72.
- longreason confirm 64k+: canonical loops 40%, R6n caps 35% / loops 15%, R6 caps 5% / loops 30%.

Per-bucket accuracy (0-16k / 16k-64k / 64k+), confirm:
- gsminf: canonical .10/.00/.00, x1.25 .15/.00/.10, R6 .30/.05/.15, R6n .35/.25/.20
- docmath: canonical .50/.20/.10, x1.25 .55/.30/.15, R6 .60/.35/.20, R6n .60/.25/.25
- longreason: canonical .95/.80/.25, x1.25 .95/.80/.45, R6 .90/.95/.45, R6n .95/.95/.45

### Readings (no decision)

**Confirm sets (the claim sets).**
- **R6n - canonical** has the same sign on all three evals:
  - gsminf +.233*
  - docmath +.100, CI touches 0
  - longreason +.117, CI [-.017, +.250]
- **R6 - canonical:** gsminf +.133*, docmath +.117 (touches 0), longreason +.100 (n.s.).
- **R6n vs R6** is a tie on docmath (-.017) and longreason (+.017). On gsminf it is +.100 [-.017, +.217] (n.s.).
- On docmath dev, R6n is below R6: -.083*, 0/5. Dev is the set on which R6's 1.25 target and design were chosen.

**gsminf.** The canonical map is near the no-context floor (.017 / .033, against 31B no-context .000 / .017).
- R6 and R6n reach .283 / .250 on dev and .167 / .267 on confirm. The E4B source scores .217 / .167 and the 31B
  native .633 / .683.
- Their long generations end more often in caps and loops. R6n has fewer of these than R6 on confirm (cap 12% vs 20%,
  loop 18% vs 27%).

**x1.25 (diagnostic only)** is within +.067 of canonical on every confirm set (all n.s.). On docmath dev it is
+.200*; that is the set the 1.25 was picked on.

**Map bar (mapped vs E4B source native), confirm:**
- gsminf (E4B .167): canonical .033 and x1.25 .083 are below. R6 ties at .167. R6n is above at .267.
- docmath (E4B .317): canonical .267 is below. x1.25 .333, R6 .383 and R6n .367 are above.
- longreason (E4B .750): canonical .667 and x1.25 .733 are below. R6 .767 and R6n .783 are above.

**GPU time:**
- vLLM server on GPU 3, 00:49-03:42 UTC. The server was KV-cache bound (about 99% KV usage, about 700 gen tok/s).
- Prefix exports on GPU 2, 00:53-03:40, 6 steps side by side. The R6n longreason export ran on GPU 3, beside the
  server.
- R6n gains: GPU 2, under 1 min.
- About 6 GPU h in total.

The server is stopped. GPUs 2 and 3 are free, with no process of mine left. GPUs 0 and 1 (the Qwen job),
/root/kvc-fixq and the Qwen files were not touched.

**Artifacts (b300):** `/root/kvt/fixg/r9/`:
- `items.py`, `gains_native.{py,json,log}`, `keys.py`, `eval.sh`, `eval_*.log`, `analyze.sh`,
  `analyze_<eval>_<set>.txt`, `refs.{py,txt}`, `vllm_start.log`, `bak/`
- Item lists: `/root/kvt/items/`.
