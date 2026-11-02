# Qwen3.5-4B -> Qwen3.8-27B J1: context taps + joint stage 2 (fixmaps-joint)

Map sup1k_s2_tok_ctx124_r512 (digest 4b386d3eb5841eb4, map dir 99b9818053156056) = canonical sup1k_s2_tok + stage-1
context taps {1, 2, 4} (rank 512) on the k / v slots of the 16 full-attention layers, trained jointly under the
canonical stage-2 KL. One knob vs canonical s2 (sup1k_s2_tok, digest fedaf565543273da, map dir bde6c40991a72115).
Its stage 1 alone: sup1k_s1_tok_ctx124_r512 (102f3a132d9a3ea4).
Code: branch fixmaps-joint-run 90f20f90 (pushed). The pod checkout /root/kvc-joint got the last 3 commits by `git am`
(no GitHub access from the pod), so its rows carry code_commit 5f31713f = same tree as 90f20f90. Engine: HF fast path, NVIDIA B300 SXM6 AC, GPUs 0-1, for every mapped and source
row; the receiver native rows are OpenRouter (DeepInfra bf16). Evals: reason4 protocol, thinking on, budget 16,384,
no retry. Paired 95% bootstrap CIs over items (10,000 resamples); * = CI excludes 0.

## Fit

| map | stage-2 best held-out KL | best step | stop |
|---|---|---|---|
| canonical s2 (bde6c40991a72115) | 0.0811 | 160 | early stop at 180 (patience 4) |
| J1 (99b9818053156056) | 0.0748 | 225 | finalized by the watcher at 225 (still improving: 0.0786 @ 160) |

The watcher's rule (finalize at step >= 220, or >= 160 with no new best for 40 steps) stopped J1 at 225, past
canonical's 160-180; the held-out KL set is the same stage-2 held-out split for both.

## gsminf@on (J1 rows d448978fa71f688d, 120 = dev + confirm; decoded ids == gsminf_dev.txt + gsminf_confirm.txt exactly)

Baseline: canonical s2 rows cf78246b4417fa90 (same key protocol, HF, B300, positions 1-50 per bucket, all 120 ids
present). Source = Qwen3.5-4B native de7445c717bb118f (HF, B300); receiver = Qwen3.8-27B native 828c79332a5b425d
(OpenRouter DeepInfra bf16, reference only).

| set | arm | all | 0-16k | 16k-64k | 64k+ | at 16,384 % | loop % | acc finished |
|---|---|---|---|---|---|---|---|---|
| dev | J1 | .033 (2/60) | .05 | .00 | .05 | 60 | 33 | .50 (4) |
| dev | s2 | .167 (10/60) | .15 | .20 | .15 | 55 | 28 | 1.00 (10) |
| dev | source 4B | .600 (36/60) | .85 | .45 | .50 | 37 | 2 | .97 (37) |
| dev | receiver 27B | .900 (54/60) | .95 | .80 | .95 | 7 | 0 | .96 (56) |
| confirm | J1 | .117 (7/60) | .15 | .05 | .15 | 60 | 27 | .88 (8) |
| confirm | s2 | .117 (7/60) | .30 | .00 | .05 | 57 | 25 | .64 (11) |
| confirm | source 4B | .617 (37/60) | .75 | .60 | .50 | 37 | 2 | 1.00 (37) |
| confirm | receiver 27B | .967 (58/60) | 1.00 | .95 | .95 | 3 | 0 | 1.00 (58) |

Paired (n = 60):
* dev: J1 - s2 -.133 [-.233, -.033]* (won 1 / lost 9); J1 - source -.567 [-.683, -.433]* (0 / 34).
  Buckets J1 - s2: 0-16k -.100 [-.300, +.100]; 16k-64k -.200 [-.400, -.050]* (0 / 4); 64k+ -.100 [-.250, .000].
* confirm: J1 - s2 +.000 [-.100, +.100] (won 4 / lost 4); J1 - source -.500 [-.633, -.350]* (2 / 32).
  Buckets J1 - s2: 0-16k -.150 [-.350, +.050] (1 / 4); 16k-64k +.050 [.000, +.150] (1 / 0); 64k+ +.100 [.000, +.250] (2 / 0).
* Loop % by bucket (0-16k / 16k-64k / 64k+): dev J1 25 / 35 / 40 vs s2 30 / 20 / 35; confirm J1 20 / 40 / 20 vs
  s2 35 / 10 / 30. At-cap % confirm J1 65 / 50 / 65 vs s2 30 / 90 / 50.

## docmath@on confirm (J1 rows 236f3e8ca6dbb91d, 60; decoded ids == docmath_confirm.txt exactly)

Item note: docmath_confirm.txt comes from the shared walk; for this pair 5 of its 60 ids (all 64k+:
test:complong-test-{848,676,259,682,994}) sit past position 50, so the canonical reason4 rows 26f1159f664b6189 (HF,
B300, 2026-10-28) had 55 of 60. The 5 were decoded for canonical s2 under the SAME result key (HF, B300, same
protocol; rows 26f1159f664b6189.shard{0,1}.jsonl, code 5f31713f). Source / receiver natives cover only the 55.

| arm | n | all | 0-16k | 16k-64k | 64k+ | at 16,384 % | loop % | acc finished | median gen tok |
|---|---|---|---|---|---|---|---|---|---|
| J1 | 60 | .483 (29/60) | .50 | .55 | .40 | 8 | 2 | .54 (54) | 5978 |
| s2 | 60 | .517 (31/60) | .60 | .55 | .40 | 12 | 2 | .60 (52) | 6036 |
| J1 | 55 | .473 (26/55) | .50 | .55 | .33 | 7 | 2 | .52 (50) | 5956 |
| s2 | 55 | .527 (29/55) | .60 | .55 | .40 | 11 | 2 | .60 (48) | 6044 |
| source 4B (e8ade52973dd3213, HF B300) | 55 | .509 (28/55) | .65 | .55 | .27 | 2 | 0 | .52 (54) | 6906 |
| receiver 27B (0b8e61a9957fed59, OpenRouter) | 55 | .491 (27/55) | .55 | .60 | .27 | 0 | 0 | .49 (55) | 4564 |

Paired: n = 60 J1 - s2 -.033 [-.133, +.067] (won 4 / lost 6); by bucket -.100 [-.300, +.100] (1 / 3), .000 (0 / 0),
.000 [-.250, +.250] (3 / 3). n = 55: J1 - s2 -.055 [-.164, +.055] (3 / 6); J1 - source -.036 [-.164, +.091] (6 / 8);
s2 - source +.018 [-.091, +.145] (6 / 5). (64k+ has 15 items in the 55-set.)

## longreason@on confirm (J1 rows 99dff229a4ff73d0, 60; decoded ids == longreason_confirm.txt exactly)

Baseline: canonical s2 reason4 rows 72d104f449d3e21d (HF, B300, 2026-10-28; all 60 present). Source 66c6ccf716b94880
(HF, B300); receiver 76939928b05c1664 (OpenRouter DeepInfra bf16). Buckets from the items' meta (letter scores carry
none): 8k -> 0-16k, 32k -> 16k-64k, 128k -> 64k+.

| arm | all | 0-16k | 16k-64k | 64k+ | at 16,384 % | loop % | acc finished | median gen tok |
|---|---|---|---|---|---|---|---|---|
| J1 | .783 (47/60) | .90 | .65 | .80 | 3 | 7 | .87 (54) | 1080 |
| s2 | .783 (47/60) | .90 | .85 | .60 | 5 | 7 | .89 (53) | 1064 |
| source 4B | .867 (52/60) | .90 | .85 | .85 | 0 | 0 | .87 (60) | 3771 |
| receiver 27B | .900 (54/60) | .90 | .90 | .90 | 0 | 0 | .90 (60) | 935 |

Paired (n = 60): J1 - s2 +.000 [-.117, +.117] (won 6 / lost 6); J1 - source -.083 [-.183, +.017] (2 / 7);
s2 - source -.083 [-.167, .000] (1 / 6). Buckets J1 - s2: 0-16k .000 (0 / 0); 16k-64k -.200 [-.400, -.050]* (0 / 4;
J1 loops 15% there vs 0%); 64k+ +.200 [-.050, +.450] (6 / 2; s2 loops 20% there vs J1 5%).

## Confirm summary (J1 - canonical s2, n = 60 each)

| eval | J1 | s2 | J1 - s2 [95% CI] | won / lost | J1 - source |
|---|---|---|---|---|---|
| gsminf@on | .117 | .117 | +.000 [-.100, +.100] | 4 / 4 | -.500 [-.633, -.350]* |
| docmath@on | .483 | .517 | -.033 [-.133, +.067] | 4 / 6 | -.036 [-.164, +.091] (n = 55) |
| longreason@on | .783 | .783 | +.000 [-.117, +.117] | 6 / 6 | -.083 [-.183, +.017] |

Map bar (mapped vs source native): gsminf J1 and s2 both far below source; docmath and longreason within CI of source.
Dev gsminf (reused, optimistic set): J1 - s2 -.133 [-.233, -.033]*.

## Diagnostics (generic data / non-screen prompts)

Held-out stage-1 NRMSE on the 32 stage-1 select docs (docs_sha 87b9756f8d5244db), pooled, uncentered / centered:

| map | 3-31 k | 3-31 k_c | 3-31 v | 3-31 v_c | 35-63 k | 35-63 k_c | 35-63 v | 35-63 v_c |
|---|---|---|---|---|---|---|---|---|
| canonical s1 | .466 | .587 | .615 | .659 | .522 | .633 | .435 | .664 |
| tapped s1 (s1ctx) | .458 | .577 | .610 | .654 | .515 | .624 | .433 | .662 |
| canonical s2 | .503 | .633 | .632 | .677 | .537 | .650 | .445 | .680 |

Slot gate (realised attention-slot NRMSE, 6 long non-screen gsminf prompts, mean, nrmse / nrmse_c):

| map | 3-27 k | 3-27 v | 31-55 k | 31-55 v | 59-63 k | 59-63 v |
|---|---|---|---|---|---|---|
| canonical s1 (R5) | .539/.755 | .702/.800 | .770/.908 | .832/.915 | .795/.915 | .579/.878 |
| canonical s2 (R5) | .565/.790 | .723/.824 | .784/.924 | .844/.927 | .800/.920 | .586/.890 |
| J1 s2ctx | .557/.779 | .715/.815 | .784/.925 | .843/.927 | .799/.919 | .586/.891 |

## Cost and files

GPU (GPUs 0-1 of b300): gsminf 120 items 26 min; docmath + longreason 120 items + 5 canonical items 39 min
(05:33-06:45 UTC). GPUs 0-1 idle from 06:45.
Saved to /workspace/experiments/fixmaps_20261030/qwen/: j1/results/{gsminf,docmath,longreason}@on (J1 rows + scores, the 5
extra canonical docmath rows + the canonical score file after they were added), j1/*.json (held-out NRMSE, slot gate,
map record), j1/*.sh, j1/logs (all fixq_j1* logs), j1/analysis (fixq_analyze outputs, docmath 55-id list, longreason
bucket tsv), j1r (chain3 + id checks), r7 (band-oracle analyses), r8 (R8 rmlp16g-n files + its gsminf rows/scores
63cd7f8923d4f79f), items. No maps copied (J1 map on the pod: /root/kvt/maps/qwen3.5-4b__qwen3.8-27b/99b9818053156056).
Pod hot: analysis in /root/kvt/fixq/j1/analysis, chain3 in /root/kvt/fixq/j1r.
