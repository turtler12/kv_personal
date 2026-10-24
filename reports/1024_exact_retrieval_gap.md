# The exact-retrieval / binding gap: where the map loses to its own source (Qwen3 1.7B -> 8B)

2026-10-24. Purpose: a self-contained brief to start iterating on "the map can't do exact retrieval / binding".
Everything measured 2026-10-24 unless marked "last night" (2026-10-23 v1-mix maps) or "older runs".

Setup held fixed everywhere below unless a row says otherwise: screen split, n = 100 items per eval, the SAME items
for every arm (paired); D29 pair window 32k; protocol D27 (native head: the question / answer turn runs natively on
the receiver over the mapped context); thinking off. Canonical recipe `sup1k_tok` = KVLingo stage 1 (reldepth ridge,
nu 8, + token features `embed_t_tm1`) then stage 2 (rank-16 correction, KL to receiver answers); data v4 = 5
families + WildChat multichat. Canonical v4 map 1.7B -> 8B = `9bbf03d7a308c142`. `*` = paired 95% bootstrap CI
excludes 0. Bar (the user's): the map must beat the 1.7B SOURCE native.

## Answer

**The map clears the source on tasks that need the gist, and falls below it on tasks that need a verbatim string bound
to a multi-token key.** Long-doc multiple choice is logit-scored (option NLL), so a roughly right representation of the
document is enough; RULER / MRCR / LoCoMo are generated answers that must reproduce an exact value (UUID, number,
earlier message, date), and there the map is below the source. The gap is not a length or position effect (it is
already there at 4k and flat over needle depth). It grows with the number of same-template lines that differ only in
a multi-token key (RULER mk1 .88 -> mk2 .62 -> mk3 .00). Main hypothesis (not shown yet): the mapped keys do not carry a
sharp, receiver-readable hash of multi-token context, so key-based addressing fails once keys must be told apart by
more than one token. First experiment: a K/V swap probe (eval-only), see the fix plan.

| eval (n = 100, scoring) | map 1.7->8 (v4) | native 1.7B (source) | map - source [95% CI] | native 8B | 8B no-context |
|---|---|---|---|---|---|
| LongBench v2 (option NLL) | .450 | .280 | **+.170 [+.05,+.29]\*** | .510 | .370 |
| QuALITY (option NLL) | .640 | .560 | +.080 [-.04,+.20] (n.s.) | .760 | .470 |
| DevEval (generate, code) | .280 | .280 | .000 [-.07,+.07] | .400 | .220 |
| RULER (generate, exact string) | .667 | .878 | **-.211 [-.288,-.136]\*** | .915 | .030 |
| MRCR v2 (generate, recall an earlier message) | .244 | .290 | -.046 [-.127,+.035] | .408 | .024 |
| LoCoMo (generate, multi-session QA) | .294 | .334 | -.040 [-.112,+.033] | .461 | .084 |

(All six rows re-checked read-only from the pod result files and score sidecars today; CIs reproduce. By the
"clearly winning" rule QuALITY and DevEval are ties with the source; LongBench v2 is the only clear win, RULER the only
clear loss. MRCR and LoCoMo are below the source on point estimate but n.s. at n = 100.)

Last night's v1-mix maps (same eval code, v1 items, several seeds / variants) show the same split: above the source on
reasoning / code (MATH-500 .80-.84 vs .71; DevEval .31-.33 vs .26; ZebraLogic .43-.47 vs .43, tie) and below it on
exact retrieval (RULER .64-.70 vs .85; MRCR v1 .22-.27 vs .33).

## 1. Not length, not position

* Length: on the RULER length ladder the map-minus-source gap is already -.12 at 4k and widens to -.23 at 16k. Longer
  windows add to it; they do not create it.
* Needle position: correct counts by needle depth are flat for the map (early 94/112, mid 141/161, late 129/147).
* MRCR: the 32B early-stop failure (section 4) appears in every length bin.

So absolute / RoPE-phase position features are a low-priority lever.

## 2. RULER by task (screen n = 100, ~8 items per task: one item moves a cell by ~.12)

| task | native 1.7B | native 8B | map 1.7->8 | stage-1 only `s1_tok` | map 4->32 `sup1k` | map 4->32 `sup1k_tok` | native 32B |
|---|---|---|---|---|---|---|---|
| single_1 | 1.0 | 1.0 | 1.0 | 1.0 | .75 | .88 | 1.0 |
| single_2 | 1.0 | 1.0 | .88 | .75 | .75 | 1.0 | 1.0 |
| single_3 (word -> UUID) | 1.0 | 1.0 | .86 | .43 | .43 | .29 | 1.0 |
| multikey_1 (one needle among distractor text) | 1.0 | 1.0 | .88 | .88 | .75 | 1.0 | 1.0 |
| multikey_2 (word keys, every line a needle) | 1.0 | 1.0 | .62 | .00 | .38 | .88 | 1.0 |
| multikey_3 (UUID keys, every line a needle) | 1.0 | 1.0 | **.00** | .00 | .00 | .00 | 1.0 |
| multivalue | .97 | 1.0 | .81 | .59 | .88 | .72 | 1.0 |
| multiquery | 1.0 | 1.0 | 1.0 | .53 | .97 | .97 | 1.0 |
| vt (variable tracking) | .77 | .49 | .20 | .09 | .57 | .89 | 1.0 |
| cwe (common words) | .54 | .93 | .26 | .26 | .78 | .78 | .97 |
| fwe (frequent words) | ~native | | | | | | |
| qa | ~source | | | | | | |

Reading: unique needles survive (single_1, multiquery); the map collapses as the haystack becomes same-template lines
that differ only in a multi-token key (mk1 .88 -> mk2 .62 -> mk3 .00). mk3 is 0 for every map, at 8B and 32B, with or
without token features. The source (1.7B) solves mk3, so the information exists on the source side.

## 3. Error taxonomy (older runs, n = 390, map 1.7->8 `sup1k_tok`)

| item type (n) | correct | near-copy of gold | exact value of another key | near-copy of another key's value | echoes the native query key | invented | no value |
|---|---|---|---|---|---|---|---|
| word -> number (360) | 342 | 5 | 4 | 1 | – | 7 | – |
| word -> UUID (30) | 22 | 8 (Levenshtein 1-2) | – | – | – | – | – |
| UUID -> UUID, mk3 (30) | **0** | – | 1 | 5 | **8** | 12 | 4 |

* Query-key echo: the prediction starts with the right first 6-8 hex characters of the gold value and then continues
  with the tail of the QUERY key, which is the only copy of that string the receiver computes natively (it is in the
  native question turn). Typical: gold `38b89fc4-...`, pred `38b89f42-e471-48a9-8888-0637e92126db`.
* Replicates on mk3 (30 items each): seed replica 14/30 echoes; 1.7->14B 10/30; 1.7->4B 17/30; `tok_copy` (copy-dense
  stage-2 data) 6/30 correct. Native 1.7B 29/30.
* Stage 1 vs stage 2: stage 1 alone answers "not present" on 28/30 mk3 items and near-copies 110/360 numbers; stage 2
  trades "not found" for invented or echoed UUIDs. Stage 2 makes the receiver answer confidently; it does not restore
  the binding.

## 4. MRCR v2 (real multi-turn chat; history mapped including the chat markers, final turn native)

Map 1.7->8, n = 100: the required prefix is right on 100/100. Outcome: wrong instance of the same request 49; matches
no history message 18; right 16 (+5 partial); early stop 10; a different request 2.

| split | map 1.7->8 score |
|---|---|
| 2 needles | .342 |
| 4 needles | .196 |
| 8 needles | .182 |
| gold late | .379 |
| gold mid | .119 |
| gold early | .140 |

Wrong instance (49/100) is the MRCR analogue of mk3: several same-type requests ("write a poem about X"), the map must
pick the k-th one and picks another. Score falls with the number of look-alike needles, as on RULER.

4B -> 32B is a separate failure: MRCR .056 (`sup1k`) / .070 (`sup1k_tok`) vs native 32B .363 and native 4B .355.
The 32B receiver emits the prefix then `<|im_end|>` (54/100 `sup1k`, 41/100 `sup1k_tok` stop within 12 tokens).
Known facts:
* Pre-existing under v1 data (1.7B -> 32B .111, 43/93 prefix-only), so not caused by v4.
* It hits the same items on which the 32B no-context arm stops (12/30 overlap check).
* A/B on 30 items: the v2 bench is harder for every arm (native 32B .454 -> .393); D27 head on vs off is n.s.
* Not a code bug: the mapped layout was rebuilt and verified token-exact.
* Hypothesis (not tested): the 32B receiver reads the mapped history as "nothing usable here" and behaves like its
  no-context arm; plausibly the same addressing failure as wrong-instance at 8B, showing up as abstention.

## 5. LoCoMo by category (conv-26, adversarial excluded, n = 100)

| category (n) | map 1.7->8 | `s1_tok` | native 1.7B | native 8B | 8B no-context |
|---|---|---|---|---|---|
| temporal (37) | .213 | .074 | .277 | .438 | .056 |
| open-domain (13) | .239 | .196 | .375 | .246 | .206 |
| multi-hop (32) | .392 | .192 | .382 | .503 | .052 |
| single-hop (18) | .325 | .225 | .335 | .590 | .113 |

Temporal misses: 23/37 answer with another session's date (source 24/37, 8B 12/37). The map is at the source's level
on LoCoMo; the error that 8B fixes (date of the right session) is the source's own error, so LoCoMo is weaker
evidence for a map-specific binding loss than RULER / MRCR.

## 6. What token features bought (one knob: `sup1k_tok` vs `sup1k`)

| contrast | RULER | MRCR | other |
|---|---|---|---|
| 1.7->4B | +.069\* | +.026 | ARC -.038\*, QuALITY -.038\* |
| 1.7->8B seed 0 | +.058\* | +.096\* | MATH-500 -.034\* |
| 1.7->8B seed 1 | +.049\* | +.058 | |
| 1.7->14B | +.05..+.07\* | | |
| 4->32B | +.089\* (+.047\* without UUID tasks) | +.015 (tie) | |

DevEval / LongBench v2 / ZebraLogic tie; ARC / QuALITY -.01..-.04 (significant at 4B only). Token identity helps
copying a bit; it does not fix mk3 (still 0) or wrong-instance.

Data v4 multichat vs last night's v1-mix tok map, 30 paired MRCR items: +.033 [-.004,+.079] (tie). Caveat: stage 2
early-stopped at step 55 (~440 rows seen, ~70 multichat rows, each once), so v4 has barely been exposed to its new
family.

## 7. Root cause (hypothesis, ranked)

1. **Hypothesis A, key path (main):** mapped K does not carry a sharp receiver-readable hash of multi-token context.
   Evidence consistent with it: unique needles work; accuracy falls as lines differing only in a multi-token key
   multiply (mk1 .88 -> mk2 .62 -> mk3 0; MRCR 2 -> 8 needles .34 -> .18); when context addressing fails, attention
   lands on the only exact copy of the key the receiver computed itself, the native query (query-key echo, 8-17/30);
   the source solves mk3 (.97-1.0), so the binding is in its residual stream but is lost through the map. Likely the
   same mechanism as MRCR wrong-instance (49/100), and plausibly the 32B no-context-like stops. Not yet separated from
   a value-path failure: that is experiment 1.
2. **Hypothesis B, copy fidelity (secondary):** per-token value fidelity is imperfect even when addressing works
   (Levenshtein-1-2 UUIDs on single_3, 8/30; near-copies of numbers).

Ruled out or deprioritized by data above: length (gap at 4k), needle position (flat), a layout bug at 32B
(token-exact), D27 head (n.s.), pooled token windows (`tokwin` null, round 5), attention-map KL (round 5, -.021\*),
rank 64 everywhere (-.04: more capacity spread over all heads did not help).

## 8. Fix plan (ranked; each is one knob vs the canonical v4 map unless stated)

| # | experiment (one knob) | arms / n | decisive outcome | cost |
|---|---|---|---|---|
| 1 | **K/V swap probe** (eval-only, run first) | 4k RULER mk2 / mk3 / single_3 / mk1-control, 30 items each, 1.7->8. Arms: mapped K+V; native K + mapped V; mapped K + native V; native K+V; native K on the top-5% retrieval heads only (rest mapped). Splice receiver slots per slot name before `from_slots`. | native-K / mapped-V >= .8 on mk3 => key path (A); mapped-K / native-V high instead => value path (B). Retrieval-heads-only native K close to full native K => target those heads in 2. | GPU, no training |
| 2 | Head-targeted capacity: full-rank or rank-128 K correction on retrieval heads only, on top of rank 16 | stage 2 retrain, 1.7->8 | mk3 >= .3 and MRCR up; screen-6 evals within -.01 of canonical. (Rank 64 on every head was -.04: tests targeting, not breadth.) | 1 stage-2 run |
| 3 | Source residual-stream features: add the source hidden state h_l at 2-3 mid layers to the stage-1 design (next to `embed_t_tm1`) | stage 1 `s1+h` vs `s1_tok` | mk2 above `s1_tok`'s 0/30, and held-out stage-1 loss down (selection on held-out loss, not evals). Rationale: the source solves mk3, so the binding lives in its residual. | stage-1 refit (moments size grows) |
| 4 | Attention-output matching on retrieval queries: per-head MSE of softmax(qK)V, mapped vs native, at answer tokens of key-value / refer-back rows | stage 2 aux loss | mk2 >= +.15 with no screen-6 drop. Differs from the failed attention-map KL: it matches what the head reads out, not the attention pattern. | stage-2 run + loss code |
| 5 | Receiver-native anchors (CacheBlend-style selective recompute of ~5-10% of tokens) | oracle first: recompute only the needle lines | if the oracle restores mk3, a selection rule is worth building. Breaks "no receiver pass over the context": the user's decision before any non-oracle version. | eval-only oracle |

Lower priority: absolute / RoPE-phase position features (position is flat); pooled windows (`tokwin` null); more
binding-heavy data (copy data lifted UUID tasks only); ordered last-k-token hash features, only if experiment 1 points
at K. Also open, independent of the above: stage-2 exposure (early stop at 55 steps, v4 multichat seen ~once) and a
multichat-heavier stage-2 mix, both aimed at MRCR.

## Not yet measured

* 4B -> 32B v4 maps by RULER task and the MRCR breakdown (wrong instance / early stop / by needles).
* Similarity of mapped vs no-context outputs on 32B (does the mapped 32B behave like its no-context arm item by item).
* All GPU probes in the fix plan, starting with experiment 1.
* Significance of the per-task RULER cells (~8 items each) and of the error-taxonomy differences between replicas.

Caveats: screen n = 100 per eval, one canonical v4 map (seed 0) for the headline; per-task RULER cells and the
taxonomy counts are small; the taxonomy (n = 390) is from older `sup1k_tok` 1.7->8 runs, not re-counted on
`9bbf03d7a308c142`; last night's numbers are on v1 items and are not paired with today's.
