# Can the map do multi-turn? MRCR night, Qwen3-1.7B -> Qwen3-8B

2026-10-24 night, branch `mrcr-investigate` (pipeline `configs/pipelines/mrcr-night.toml`, tools and running notes in
`scratchpads/mrcr/`, numbers re-checkable from `/root/kvt/logs/mrcr/*.json` and `/root/kvt/probe/`). Screen n = 100,
D29 items, the same items for every arm of an eval; `*` = paired 95% doc-clustered bootstrap CI excludes 0. Bar (the
user's): above the 1.7B SOURCE native on MRCR without degrading DevEval / ZebraLogic / RULER much.

## Answer

**Partly.** The map does multi-turn GIST: across ten LoCoMo conversations it is at or above its source (.292 vs .242,
n.s.), carried by multi-hop questions, and a multi-hop chain it misses directly it follows with reasoning on (RULER vt
.20 -> .71). It does NOT do multi-turn VERBATIM RECALL: on MRCR the canonical map is .244 vs the source's .290 (n.s.
below) and the 8B's .408, and reasoning does not help (.240 with thinking on).

**Why (measured, not assumed):** the information MRCR needs (the exact text of an earlier reply, and which of several
look-alike replies is meant) is not in the mapped cache precisely enough. The map's K / V are uniformly ~.65 relative
error (V cosine ~.75) in the middle / late layers; MRCR needs that error roughly HALVED (fidelity dose-response: half
the map's error -> .392 ≈ the 8B). Every same-position feature we tried (the source's residual stream, the 8B's own
embedding rows, an ordered window of earlier positions) and a nonlinear MLP on the stage-1 features lower that error by
0-2%: the 1.7B's per-position state does not carry more of the 8B's mid / late K / V than ridge already reads.
Data can move the stage-2 correction (an MRCR-matched task map reaches .327 / .354 over two seeds, the best at +.064
[-.006,+.135] over the source) but it buys copy fidelity, not the missing information, and it costs ZebraLogic.

**What would fundamentally help** (ranked; the first two change what the user's claim means and are the user's call):
1. Receiver-side compute on the content that must be recalled: natively recomputed assistant-reply rows restore native
   MRCR (.358 with mapped everything else; copy fidelity = native). Cheaper partial forms (only the replies of the
   asked request: .320) recover less. Breaks "no receiver pass over the context" for those rows.
2. A cross-position (contextual) learned mapper — a small sequence model over the source states producing receiver
   K / V — is the only path that keeps the pure "the map does it" claim; the per-position filters say the missing part
   is contextual, not local. Untested, weeks of work; gate it on an offline held-out-error test against the
   dose-response target (25% error cut ties the source, 50% reaches the 8B).
3. MRCR-matched stage-2 data inside a generic mix (keeps the guards; DevEval even +.10*), with the MRCR share raised
   (74% mix: see table) — a task map, not the generic recipe; at best a tie-to-slightly-above-source on MRCR.
Not worth it (measured null tonight): KL on the first 64 answer tokens, adapter rank 64, source h features, receiver
embedding features, ordered windows, nonlinear per-position MLP, copy-aware decoding on top of the map's selection
(+.01-.03), generic "repeat your answer" rows built from WildChat (the 8B teacher itself copies only 17% of them).

## 1. Where MRCR fails: outcome breakdown (scratchpads/mrcr/breakdown.py)

Every reply is classified by its best full-ratio match among the history's assistant replies (sibling replies to the
same request are very unlike each other: gold vs nearest sibling ratio p50 .08, so classes are unambiguous).

| arm | MRCR | exact | right message, not verbatim | wrong instance of the request | invented (matches nothing) |
|---|---|---|---|---|---|
| native 1.7B | .290 | 14 | 11 | 48 | 17 |
| native 8B | .408 | 32 | 5 | 60 | 2 |
| map sup1k_tok | .244 | 3 | 17 | 47 | 31 |
| task map task_mrcr_tok | .327 | 11 | 18 | 59 | 7 |

Wrong instance is the receiver's own ordinal habit (the 8B: 60/100), not a map failure. The map's own losses are
copying (exact 3 vs 14) and replies that match nothing (31 vs 17). By sub-task (1.7B / 8B / map): 2 needles .447 /
.630 / .342, 4 needles .237 / .367 / .196, 8 needles .163 / .188 / .182; gold reply late .465 / .598 / .418, mid
.170 / .332 / .176, early .185 / .250 / .099.

## 2. Where the information is lost: K / V splice probes (eval-only; scratchpads/mrcr/probe.py)

Receiver-native K / V (from its own prefill of the same history) spliced into the mapped cache, MRCR n = 100:

| native on | MRCR | exact | invented | select (exact + right) |
|---|---|---|---|---|
| nothing (the map) | .244 | 3 | 31 | 20 |
| everything (sanity; 8B native .408) | .427 | 33 | 2 | 39 |
| assistant-reply rows only | .358 | 26 | 5 | 31 |
| replies to the asked request only (no gold leak) | .320 | | | |
| user-request rows only | .274 | 3 | 31 | 23 |
| layers 12-23 / 24-35 / 0-11 | .335 / .294 / .242 | | | |
| K only / V only | .304 / .208 | | | |

Fidelity dose-response (all rows, all layers, K / V = native + alpha x (mapped - native)): alpha .25 -> .383, .50 ->
.392, .75 -> .300, 1 -> .244. Teacher-forced copy of the gold reply (scratchpads/mrcr/copytest.py): per-token top-1
map .951 (1 reply of 100 flip-free after its first 16 tokens), task map .980 (13), native reply rows .991 (41), native
.991 (43).

Mapping error by row role (fidelity.py; ||mapped - native|| / ||native||): assistant rows are NOT mapped worse than
user rows (V layers 12-23: .645 vs .667) — the map is uniformly imprecise and verbatim recall is the task that cannot
tolerate it.

## 3. Is the information there at all? Reasoning on, and feature filters

Thinking on (mrcr@on / ruler@on, n = 100, items of the @on window, same for every arm):

| | off: 1.7B / 8B / map | on: 1.7B / 8B / map |
|---|---|---|
| MRCR | .290 / .408 / .244 | .326 / .425 / .240 |
| RULER multikey_3 (UUID key -> UUID value) | 1.00 / 1.00 / .00 | .50 / 1.00 / .00 |
| RULER multikey_2 | 1.00 / 1.00 / .62 | .75 / 1.00 / .62 |
| RULER vt (multi-hop chain) | .77 / .49 / .20 | .97 / 1.00 / .71 |

Offline held-out error of a stage-1-style map (ridge, nu 8 band, 36 pool docs x 4,096 tokens, 12 held out; L18 V /
L30 V relative error): source K / V + source embeddings (today's design) .714 / .686; + source residual stream h
.712 / .672; receiver embeddings instead .715 / .686; + ordered window t-1, t-2 .727 / .695; + residual MLP .714 / .672.
Target from the dose-response: ~.36 / ~.34.

## 4. Training-side candidates (one knob each; MRCR / guards)

| map (one knob) | MRCR (vs 1.7B) | RULER | DevEval | ZebraLogic | LoCoMo slice |
|---|---|---|---|---|---|
| native 1.7B / 8B | .290 / .408 | .878 / .915 | .280 / .400 | .430 / .480 | .242 / .384 |
| sup1k_tok, canonical (seed 0 / seed 1) | .244 / .229 | .667 / .656 | .280 / .300 | .430 / .460 | .292 |
| task_mrcr_tok (stage-2 prompts = 240 eval-disjoint MRCR conversations), seed 0 | .327 (+.036) | .662 | .310 | .270* | .186 |
| task_mrcr_tok, seed 1 | .354 (+.064 [-.006,+.135]) | .585* | .340 | .210* | |
| + KL on the first 64 answer tokens only | .288 | | | | |
| + adapter rank 64 | .259 | | | | |
| mix_mrcr_tok (v4 + 48% MRCR rows) | .279 (-.012) | .680 | .380 (+.100*) | .440 | |
| mix2_mrcr_tok (74% MRCR rows) | PENDING | | | | |
| sup1k_tok_rc (v4 + 276 "repeat your answer" rows; teacher copies only 17%) | .249 | .675 | .310 | .440 | |

(LoCoMo slice = 10 QA x 10 conversations, a NON-canonical diagnostic: the canonical LoCoMo screen is 100 QA of one
conversation, one bootstrap cluster; whether the screen should span conversations is an open decision for the user.)

## 5. Open decisions for the user

* Whether a partial receiver pass over recalled content (two-pass: mapped retrieval, native re-read of the selected
  reply / replies) is acceptable — it is the only measured path to native-level MRCR tonight.
* Whether to invest in a cross-position mapper (the only path that keeps the pure claim), gated on an offline test.
* Whether MRCR-matched data may enter a shipped map (task map) given its ZebraLogic cost in the pure version.
* The LoCoMo screen definition (one conversation today).

## Caveats

n = 100 per eval; most splice / oracle arms are single runs (decode nondeterminism ~.02; canonical seed spread .015,
task-map seed spread .027). The gold-only oracle (.482) is leaky and not used for conclusions. The feature filters are
offline held-out regressions on 48 pool documents, not end-to-end maps. `cont.source = "student"` (on-policy) exists in
the schema but is not wired in `kvt/fit.py`: not run.
