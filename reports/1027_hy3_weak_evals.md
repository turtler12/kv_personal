# Hy-1.8B -> Hy3: why ARC, RULER and ZebraLogic are weak (2026-10-27)

Map `sup1k_nu10_tok`, screen9chat n = 200 (plots: `reports/hy3_plots/n200`). Mapped vs the 1.8B alone: ARC .425 vs
.585, RULER .463 vs .823, ZebraLogic@on .555 vs .740. Evidence: local only (plot CSVs, reviewer transcripts that read
pod rows, other pairs' final_plots, the nu-sweep / fit records); no new GPU runs.

## Not the budget
ARC answers are clean 4-token "Answer: X" (0 truncated); RULER misses are near-miss values (3914404 -> 3164404), not
cut replies. ZebraLogic hits the 8,192 cap on 46/100 mapped rows (native 12), but 22 of them are recitation loops and
finished rows are 51/54 right: the cap is the symptom.

## Most likely: exact single-occurrence detail is lost through the map (values are the weak slot)
* RULER by category, mapped vs source: retrieval (NIAH, n=123) .30 vs .88; aggregation .76, variable tracking .85,
  QA .60 (source .40). Retrieval collapse is unique to Hy (Qwen maps .80-.93, Gemma .65-.69).
* Stage-1 v held-out NRMSE stays ~.75-.79 for every nu (2 -> 32; Qwen pairs .45-.49), growing with depth (.18 L0,
  ~.6 L14, .75-.81 L38-50); k is normal (.43-.46). The sweep's "NRMSE" column is pooled and dominated by k.
* Stage 2 removes a smaller share (final / step-0 KL .39 vs .25-.34 on other pairs); v deltas are 1.4-3.6%.
* ZebraLogic: reasoning stumbles on entity lists ("Names: Alice, Peter, Carrot? Wait..."); grids <= 4x4 46/51,
  >= 4x5 0/37 (native 27/37): more single-mention facts, more failure.
* Against: the Qwen 1.7B -> 8B copy test (reports/1009) found keys, not values, the bottleneck; MATH (.86) shows
  short exact spans can pass.

## ARC specifically: Hy3 reads the source's answer instead of solving
Question + options sit in the mapped span (split = question) and the reply is a bare "Answer: X". The mapped letter
equals the 1.8B's on 56/99, its letter distribution matches the source's, and where the 1.8B is wrong the mapped arm
is right on only 8/40 (below chance). Where Hy3 writes its own tokens (MATH .86) or reads native options
(QuALITY .645) the map beats the source. No thinking-off stage-2 row has the question inside the mapped span.

## Also contributes
* nu 10 vs 32: stage-1 boundary NLL 2.27 vs 1.95 (3.0 SE), gain from copy-like docs; v does not move with nu.
* Ruled out / low: under-training (<= .005 KL left), truncated thinking targets (GLM is more truncated, KL .12),
  bf16 application, RoPE strip, source position dependence (flat by length), short spans / early positions (MATH).

## Tests (one knob each)
1. Oracle K/V swap (mapped K + native V, native K + mapped V) on ~50 RULER needle items at 4k + 50 ARC items:
   locates the loss in k or v, no training (needs a small script). Free CPU precheck: classify each RULER miss as a
   corrupted gold value (v) or another key's value (k addressing).
2. ARC with the options native (stem-only split) or `arc_chat@on`: copy-the-source vs garbled options.
3. ZebraLogic's 46 cut rows at a 16k budget (expected +.05-.10 at most).
4. `sup1k_nu32_tok` vs `sup1k_nu10_tok` (the only knob with held-out-loss evidence; expected to help addressing, not v).
5. If v is confirmed: different stage-1 v inputs (source [k;v] / residual stream); later k_gain, rank, docs.

Thin: stage-1 NLL on 32 tokens; no per-family stage-2 KL; ARC / Zebra row stats at n = 100; few-item RULER categories
on other pairs.

## ARC resolved: a protocol artifact, not the map (eval-only, same map, n = 200, mapped arms on vllm:hy3-b300)
| ARC variant | mapped | Hy-1.8B | Hy3 native |
|---|---|---|---|
| arc_chat@off (options mapped, bare letter) | .485 (HF engine .425; paired +.06 [-.005, +.125], tie) | .585 | .955 |
| arc_chat_stem@off (options native) | .900 | .565 | .960 |
| arc_chat@on (thinking, options mapped) | .955 | .725 | .975 |
With the options native or with thinking on, the map beats the source by +.335 / +.23 and nearly matches the receiver.
The loss came from the bare-letter answer read straight off a mapped question + options (it copied the 1.8B's letter).
arc_chat is the only screen9chat MC eval with its options in the mapped span. RULER (needle values) and ZebraLogic (clue
details, 24/200 recitation loops; stage-2 targets have none) remain the evals that lose to the source.

## ZebraLogic at a 16k retry budget (eval-only, n = 200; mapped on vllm:hy3-b300)
| arm | 8k | 16k |
|---|---|---|
| Hy3 native | .900 (20 cut) | .990 (2 cut; mean 3,035 tokens) |
| Hy-1.8B | .740 (50 cut) | .810 (31 cut) |
| mapped | .555 (85 cut, 24 loops) | .610 (69 cut, 8 loops; mean 7,215 tokens) |
Mapped - 1.8B at 16k: -.200 [-.26, -.14]. Both gain ~.06-.07; the map still cannot converge on large grids (69 cut at
16k while Hy3 solves .990 in ~3k tokens): missing information in the mapped cache, not a budget artifact.

## Oracle K/V swap (scripts/oracle_kv_swap.py, our engine, greedy, 50 items each)
| arm | keys | values | ARC (arc_chat@off) | RULER retrieval 4k |
|---|---|---|---|---|
| native | Hy3 | Hy3 | .920 | 1.000 |
| mapped | map | map | .540 | .590 |
| mapK_natV | map | Hy3 | .760 | .430 |
| natK_mapV | Hy3 | map | .920 | .540 |
ARC: native keys restore it fully, so the mapped KEYS (addressing) are the deficit; the mapped values carry the question.
RULER: neither half restores it; the mapped values lack the exact needle digits and the mapped keys misaddress.
Mapped keys hurt more in both. Stage 2 trains K and V jointly (L79 keys rewritten past E|y|^2), so a stage-1-only swap
would isolate what the 1.8B cannot supply from what stage 2 distorted.
