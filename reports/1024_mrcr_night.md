# Can the map do multi-turn? MRCR night, Qwen3-1.7B -> Qwen3-8B

2026-10-24 night, branch `mrcr-investigate` (pipeline `configs/pipelines/mrcr-night.toml`; tools and running notes in
`scratchpads/mrcr/`; numbers re-checkable from `/root/kvt/logs/mrcr/*.json`, `/root/kvt/probe/*/`). Screen n = 100,
D29 items, the same items for every arm of an eval; `*` = paired 95% doc-clustered bootstrap CI excludes 0. Bar (the
user's): above the 1.7B SOURCE native on MRCR without degrading DevEval / ZebraLogic / RULER much. Reviewed by an
adversarial critic against the result files (its corrections are applied below).

## Answer

**No arm clearly clears the bar tonight.** The canonical generic map ties its source on multi-turn GIST and is below it
(n.s.) on multi-turn VERBATIM RECALL:
* LoCoMo, 10 conversations x 10 QA (non-canonical slice): map .292 vs 1.7B .242 (+.050 [-.021,+.115], a tie; 8B .384).
  On the canonical one-conversation screen (conv-26) the map is .294 vs .334.
* MRCR: map .244 vs 1.7B .290 (-.046 n.s.), 8B .408. The best MRCR arm, an MRCR-matched task map (seed 1), is .354
  (+.064 [-.006,+.135] vs the source, n.s. vs the 8B) but costs RULER -.081* and ZebraLogic -.22* (seed 0: .327,
  ZebraLogic -.16*). The guard-safe version (generic + 48% MRCR rows) ties the source on MRCR on both seeds (.279 /
  .266) and keeps every guard (DevEval +.10* / +.06); at 74% MRCR rows it is .303 (a tie) and the guards start to slip.

**Where MRCR is lost (measured):**
* Outcomes: picking the wrong instance of a repeated request is the RECEIVER's own habit (8B 60/100, map 47). The
  map's own losses are verbatim copying (exact 3 vs the source's 14) and replies that match no history message (31 vs
  17).
* K / V splices: making only the history's ASSISTANT-REPLY rows receiver-native lifts the map to .358 (exact 26,
  invented 5: 62% of the map-to-native gap); user-request rows .274; the middle third of the layers .335. Teacher-forced
  copy of the gold reply: per-token top-1 .951 (map) / .980 (task map) / .991 (native reply rows) / .991 (native).
* Precision: mapped V is ~.65 relative error (cos ~.75) in the middle / late layers, K ~.32-.38 (cos .92-.94), the
  same for user and assistant rows. Moving every K / V row toward native (alpha x the map's error) gives .38-.43 for
  alpha <= .5, .300 at .75, .244 at 1: MRCR is very sensitive to the map's precision.

**What did not recover it:** thinking on (map .244 -> .240; but thinking barely helps the natives on MRCR either, so
this does not separate "absent" from "reasoning does not help copying"); same-position feature changes in offline
held-out fits (source residual stream, the 8B's own embedding rows, an ordered t-1 / t-2 window, a small residual MLP:
0-2% lower V error at layers 18 / 30, 6% at layer 6 for h; possibly data-limited: 36 docs x 4k tokens); stage-2 knobs
(KL on the first 64 answer tokens, rank 64); generic "repeat your answer" rows (the 8B teacher copies only 17% of
them: not a copy test); copy-aware decoding on top of the map's own choice (oracle bound +.01-.03).

**What could help (the first two are the user's call):**
1. Receiver-side compute on the replies: .358 is an UPPER bound (native rows from a full-context prefill) and the
   replies are 73% of MRCR's context tokens (p50 79%), so this is close to a full receiver prefill.
2. A cross-position (contextual) mapper: untested; the same-position filters did not find the missing precision, so
   if it exists in the 1.7B's states it is not local — or it is computation the 1.7B never performs (then no mapper
   over its states supplies it). Gate it on an offline held-out test first; note the alpha curve is not a general
   target (it moves error only toward native).
3. MRCR-matched stage-2 data (a task map): the only lever that moved MRCR tonight (+.08 / +.11* vs the canonical map).
   It trades against the guards along a line: MRCR share 0% / 48% / 74% / 100% -> MRCR .244 / ~.27 / .303 / ~.34 and
   ZebraLogic .43 / ~.43 / .39 / ~.24; no share is clearly above the source on MRCR.

## 1. MRCR outcome breakdown (scratchpads/mrcr/breakdown.py)

Each reply is classified by its best full-ratio match among the history's assistant replies (sibling replies to one
request are very unlike each other: gold vs nearest sibling ratio p50 .08).

| arm | MRCR | exact | right msg, not verbatim | wrong instance | other msg | invented |
|---|---|---|---|---|---|---|
| native 1.7B | .290 | 14 | 11 | 48 | 10 | 17 |
| native 8B | .408 | 32 | 5 | 60 | 1 | 2 |
| map sup1k_tok | .244 | 3 | 17 | 47 | 2 | 31 |
| task map task_mrcr_tok | .327 | 11 | 18 | 59 | 5 | 7 |

By sub-task (1.7B / 8B / map): 2 needles .447 / .630 / .342, 4 needles .237 / .367 / .196, 8 needles .163 / .188 /
.182; gold reply late .465 / .598 / .418, mid .170 / .332 / .176, early .185 / .250 / .099.

## 2. K / V splice probes (eval-only; scratchpads/mrcr/probe.py; single runs, re-run noise ~.02)

Receiver-native K / V from its own full-context prefill, spliced into the mapped cache:

| native on | MRCR | exact | invented | select (exact + right) |
|---|---|---|---|---|
| nothing (the map; re-run = canonical) | .244 | 3 | 31 | 20 |
| everything (sanity; pipeline 8B .408) | .427 | 33 | 2 | 39 |
| assistant-reply rows only (73% of tokens) | .358 | 26 | 5 | 31 |
| replies to the asked request only (gold not singled out) | .320 | | | |
| user-request rows only | .274 | 3 | 31 | 23 |
| layers 12-23 / 24-35 / 0-11 | .335 / .294 / .242 | | | |
| K only / V only | .304 / .208 | | | |
| task map + assistant-reply rows | .383 (task map re-run .349) | | | |

Dose-response (all rows / layers, native + alpha x (mapped - native)): .25 -> .383, .50 -> .392, .75 -> .300, 1 ->
.244 (flat ~.38-.43 for alpha <= .5, steep drop above). Copy test (copytest.py; gold reply teacher-forced after the
native question): flip-free replies after the first 16 tokens: map 1, task map 13, native reply rows 41, native 43.

## 3. Reasoning on (mrcr@on / ruler@on)

| | off: 1.7B / 8B / map | on: 1.7B / 8B / map |
|---|---|---|
| MRCR (off / on item sets differ; 90 shared: 1.7B .296->.315, 8B .395->.433, map .254->.232) | .290 / .408 / .244 | .326 / .425 / .240 (map -.086* vs 1.7B) |
| RULER (same items) | .878 / .915 / .667 | .745 / .790 / .568 (map -.178*) |
| RULER multikey_3 (n = 8) | 1.00 / 1.00 / .00 | .50 / 1.00 / .00 |
| RULER vt (n = 7) | .77 / .49 / .20 | .97 / 1.00 / .71 |

multikey_3 = 0 is a property of sup1k_tok, not of the source: other 1.7B -> 8B maps on the pod (copy-data recipes)
score 1-3 of 8 on the same items with thinking off. vt: every arm gains with thinking; the map stays below the source.

## 4. Offline feature filters (NOT results of record; scratchpads/mrcr/feas_*.py)

Ridge as stage 1 (nu 8 band, lam .01), 36 pool docs x 4,096 tokens, 12 held out; held-out relative error L18 V / L30 V:
band K / V + source embeddings (today's design) .714 / .686; band K / V + h (no token features) .712 / .672 (L6 V
.498 -> .468); receiver embeddings instead .715 / .686; + ordered t-1, t-2 window .727 / .695 (overfits); + residual
MLP .714 / .672. Re-run with twice the docs (every 3rd pool row: 84 train x 4k tokens, 12 different held-out docs),
L18 V: ridge .649 (cos .742) vs ridge + MLP .646 (.744): the MLP still adds < 1% with 2x data (the ridge baseline moved
with the different held-out docs; not comparable to .714).

## 5. Training-side candidates (one knob each)

| map | MRCR (vs 1.7B) | RULER | DevEval | ZebraLogic | LoCoMo slice |
|---|---|---|---|---|---|
| native 1.7B / 8B | .290 / .408 | .878 / .915 | .280 / .400 | .430 / .480 | .242 / .384 |
| sup1k_tok canonical, seed 0 / 1 | .244 / .229 | .667 / .656 | .280 / .300 | .430 / .460 | .292 / .293 (+.050 / +.051 n.s.) |
| task_mrcr_tok (240 eval-disjoint MRCR conversations), seed 0 | .327 (+.036) | .662 | .310 | .270* | .186 (-.056) |
| task_mrcr_tok, seed 1 | .354 (+.064 [-.006,+.135]) | .585* | .340 | .210* | .225 (-.017) |
| + KL on the first 64 answer tokens only | .288 | | | | |
| + adapter rank 64 | .259 | | | | |
| mix_mrcr_tok (v4 + 48% MRCR rows) | .279 (-.012) | .680 | .380 (+.100*) | .440 | .304 (+.062 [+.003,+.128]*) |
| mix_mrcr_tok, seed 1 | .266 (-.024) | .639 | .340 (+.060 [+.000,+.126]) | .420 | .290 (+.048 n.s.) |
| mix2_mrcr_tok (74% MRCR rows) | .303 (+.013) | .637 | .270 | .390 | .269 (+.027) |
| sup1k_tok_rc (v4 + 276 "repeat your answer" rows) | .249 | .675 | .310 | .440 | |

The LoCoMo slice (vs 1.7B in brackets) is a NON-canonical diagnostic (the canonical screen is one conversation, one
bootstrap cluster). The generic+MRCR mix keeps every guard on both seeds (DevEval +.10* / +.06; LoCoMo slice +.062* /
+.048) but ties the source on MRCR (.279 / .266): it is a guard-safe map, not an MRCR fix.

## 6. Open decisions for the user

* Whether a receiver pass over recalled content is acceptable (the measured path toward native MRCR; ~73% of the
  context in MRCR).
* Whether to invest in a cross-position mapper (keeps the pure claim; gate on an offline test first).
* Whether MRCR-matched data may enter a shipped map (task map), given its RULER / ZebraLogic cost in the pure version.
* The LoCoMo screen definition (one conversation today; a multi-conversation screen would give CIs).

## Caveats

n = 100; splice / alpha / slice / copytest arms are single runs without paired CIs (re-run noise ~.02); splices use
native rows from a full-context prefill (optimistic for any real re-read); offline filters are 2-3 target layers on
4k-token pool docs; `cont.source = "student"` (on-policy) exists in the schema but is not wired in `kvt/fit.py` (not
run); MRCR@on / @off item sets differ (90 shared).
