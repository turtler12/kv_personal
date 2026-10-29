# Fixing the Qwen3.5-4B -> Qwen3.8-27B map in the attention layers: round log

Pod b300 (4x B300), qwen track on GPUs 0, 1. One knob per round. Headline: gsminf@on on the 60 screen-20 items
(`/workspace/kvt/improve/screen20_ids.txt`, 20 per bucket), reason4 protocol, HF engine. Paired 95% bootstrap CIs over
items (10,000 resamples; `scripts/fixq_analyze.py`); n.s. = tie. Baselines are the EXISTING rows on the same items (no
re-runs): canonical s2 `cf78246b4417fa90` (.167), source `de7445c717bb118f` (.600), receiver `828c79332a5b425d` (.900).
"at 16,384" = rows whose generation reached max_new; "loop" = loop stops; "cut" = either (`finish = length`).

## Round 1: canonical stage 2 + a stage-2 attn_out term on the 16 full-attention layers

**Hypothesis.** The improve oracles put the gsminf loss in the 16 attention layers' k and v (native k+v there .617 vs
s1 .000; k or v alone ~0), so the error is coupled. Canonical stage 2 trains only next-token KL. A direct
attention-output target lets stage 2 fit k and v jointly in the softmax-aware quantity, at the continuation queries,
end to end through the mapped DeltaNet residual. Prediction: gsminf >= .267 (>= 16 / 60), fewer loop stops.

**Knob.** `stage2.loss.terms.attn_out = {kind = "attn_out", weight = 1.0, layer_every = 4}`: per-layer relative MSE of
the gated attention output (o_proj output, mapped vs native receiver, continuation rows) on layers 3, 7, ..., 63 (=
`per_layer_layers(64, 4)` = the adapter's `attn_layers` on the real Qwen3.8-27B config, checked), mean over layers,
added to the KL with weight 1.0. Recipe `sup1k_s2_tok_aout16`, run key b55ef7cc8cb0a58b, digest 2b835121de5fad26.

**Held fixed (all of sup1k_s2_tok, run key bde6c40991a72115).** Preset kvlingo-32k, nu 2, lam .01, uncentered,
embed_t_tm1, stage-1 docs generic-mix-v4-qwen3.8, same stage-1 key (resume unit 103226cd7af34696/681257359318561b,
stats key c2192dbc41db1a5c); lowrank r16 adapter on k / v / q_pre / k_pre / v_pre / a / b (90.8M params), lr 3e-4,
eff_batch 8, 640 max steps, warmup 32, early stop patience 4 on held-out KL every 5 steps; the same 1536 / 120
self-study rows and teacher answers b35ff7c190712df5; native head; bf16 map; reason4 gsminf@on (thinking on,
budget_first 16384, no retry, seed 0, loop stop), HF engine, same 60 items.

**Code (branch fixmaps-qwen).**
* `Qwen35Adapter.per_layer_capture` (270dabc7): forward hooks on `self_attn` (gated o_proj output) / the layer output of
  full-attention layers, autograd kept; `attn_probs` raises `CapabilityError` (attn_out only, never attn_map).
* `configs/pipelines/fixq-r1-qwen.toml`; `scripts/fixq_eval_shard.py` (one shard of a screen-phase eval node, rows
  `.shard<i>.jsonl`; the DAG shards only full-phase evals); `scripts/fixq_analyze.py`; `scripts/fixq_aout_probe.py`.

**Validity checks.**
* Plan (`scripts/improve_r3_plan.py`): the canonical recipe on this pipeline resolves to fit bde6c40991a72115 and eval /
  score cf78246b4417fa90, both **done**, so the items and arm keys match the reference rows. The new recipe shares the
  stage-1 resume unit and stats key; only stage 2 differs. Answers b35ff7c190712df5 done.
* Stage-1 base: absent on b300 hot (stats moments deleted too), so it was copied from
  `/workspace/kvt/resume/103226cd7af34696/681257359318561b/` (sha256 checked) and restored, with no stats pass. Its digest is
  238e90980ecc054f (= the improve s1 map 8c0caac26d6ecfb6), not the canonical record's 1c70fe46159b3601. It is the same
  solve up to float noise: same bands, intercepts none, train NRMSE equal to 4-5 digits (k .48688 vs .48690, v .43917
  vs .43920). Step-0 held-out KL .31855 vs canonical .31870.
* CPU tests: `tests/stage2 tests/contract -k "per_layer or loss_term or attn_out or capability"` 7 passed;
  `tests/models_qwen35/test_qwen35_per_layer_capture.py` on GPU: 2 passed. `test_capture_keeps_autograd` FAILS on B300 with a Triton
  compile error (`PassManager::run failed` in fla `chunk_gated_delta_rule_bwd_dhu`, sm_103, tiny-model shapes, plain
  HF forward). It is environmental, not a capture bug: the real stage 2 back-propagated through the same hooks for 201 steps.
* Eval rows: 60 / 60 items, equal to screen20_ids.txt (the analysis refuses a missing / unscored item).

**Stage 2.** 19.6 s/step on TP2 (canonical: 3678 s to step 180, about 20.4 s/step, so the attn_out term costs no
wall time). The peak was 175 GB per GPU (nvidia-smi). It stopped at step 201 via a `--finalize` stop signal. I did not send that signal: the Gemma track's fit was
finalized at the same moment, so a `kvt stop` glob there likely caught this fit too. The early-stop counter was at 2 of 4.
Best held-out KL **.0807 @ 190** vs canonical .0811 @ 160 (the curve sits within ±.004 of canonical throughout;
e.g. step 60 .0980 vs .1008, step 125 .0844 vs .0833). 4065 s.

| step | 0 | 25 | 50 | 100 | 150 | 160 | 190 | 200 |
|---|---|---|---|---|---|---|---|---|
| aout16 held-out KL | .3186 | .1568 | .1064 | .0879 | .0816 | .0825 | **.0807** | .0809 |
| canonical held-out KL | .3187 | .1620 | .1090 | .0900 | .0818 | **.0811** | - | - |

attn_out term in training (estimated from logged train loss minus held-out KL; only the total train loss is logged):
about .25 at steps 5-15 and about .17 at steps 175-200, a roughly 35% cut.

**Eval-time attention-output probe** (`scripts/fixq_aout_probe.py`; 6 gsminf screen items, the 2 shortest per bucket, ctx
8-51k; 64-token continuation = prompt tail + receiver-native answer; mapped vs native receiver prefill; one GPU per map):

| map | attn_out rel-MSE (mean of 16 layers) | KL(native \|\| map) | top-1 agree |
|---|---|---|---|
| canonical s2 (bde6c40991a72115) | .370 | .663 | .70 |
| aout16 (b55ef7cc8cb0a58b) | **.273** (-26%) | **.349** (-47%) | .78 |

Lower on every one of the 6 items for both measures. By layer (s2 -> aout16): L3 .01 -> .01, L15 .25 -> .21, L31 .55
-> .40, L39 .62 -> .43, L47 .67 -> .50, L63 .18 -> .13. The worst layers stay the middle-to-deep ones (31-55).

**Results: gsminf@on, 60 items (20 per bucket).**

| arm | all | 0-16k | 16k-64k | 64k+ | at 16,384 % | loop % | cut % | think closed % | median gen tok | acc of finished rows |
|---|---|---|---|---|---|---|---|---|---|---|
| **aout16 (sup1k_s2_tok_aout16)** | **.067 (4/60)** | .15 | .00 | .05 | 47 | 47 | 93 | 7 | 11,904 | 1.00 (4) |
| canonical s2 (cf78246b4417fa90) | .167 (10/60) | .15 | .20 | .15 | 55 | 28 | 83 | 17 | 16,384 | 1.00 (10) |
| source qwen3.5-4b | .600 | .85 | .45 | .50 | 37 | 2 | 38 | 63 | 13,941 | .97 (37) |
| receiver qwen3.8-27b | .900 | .95 | .80 | .95 | 7 | 0 | 7 | 93 | 8,054 | .96 (56) |

At 16,384 by bucket: aout16 25 / 50 / 65, s2 55 / 60 / 50. Loop % by bucket: aout16 60 / 50 / 30, s2 30 / 20 / 35.

| paired diff (95% CI) | all (n=60) | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| aout16 - canonical s2 | **-.100 [-.217, +.017]** | .000 [-.250, +.250] | -.200 [-.400, -.050]* | -.100 [-.250, .000] |
| aout16 - source | -.533 [-.650, -.400]* | -.700* | -.450* | -.450* |
| aout16 - receiver | -.833 [-.917, -.733]* | -.800* | -.800* | -.900* |

Correct items overlap: aout16 gets 4 (3 of them in 0-16k); only hard-64k-op05-20cb is correct in both arms.

**Excerpts.** Typical failure is the same recitation loop as s1 / s2, now earlier. hard-16k-op07-4e4c: after a
sensible plan ("Need compute average number newborn children per adult deer in Bundle Ranch ...") it loops on
"Jefferson Circus, Jefferson Circus, ..." and is loop-stopped at 256 tokens. medium-64k-op09-a15c and
hard-64k-op05-ef3f: loop-stopped at 1,024 tokens, re-reciting problem sentences ("The number of adult humpback whale
in Hamilton Farm equals ...").

**Verdict (per the criterion): TIE, leaning worse. Not a win.**
* aout16 - s2 = -.100 [-.217, +.017]: n.s., so a tie. It is far from the +.10 win bar, and the point estimate is negative.
  16k-64k alone is a significant loss (-.20*), but that is one of three buckets, so not a clear loss overall.
* The informative outcome: the term did what it targets. Eval-time attention-output error fell 26%, and 64-token KL vs
  the native prefill nearly halved (.66 -> .35) on long gsminf contexts. Held-out KL is unchanged (.0807 vs .0811),
  yet gsminf did not rise. Loop stops went UP (28% -> 47%) while rows at the cap went down (55% -> 47%), and
  think-closed fell (17% -> 7%).
* So lowering the average attention-output / next-token error on short continuations does not buy retrieval on
  gsminf. The oracle's native k+v gives .617, but that removes the error entirely: even aout16 is still at .27 relative
  MSE, about .4-.5 in layers 31-55. A per-row-mean objective seems to trade toward generic fit; exact retrieval looks
  more all-or-nothing than the MSE measures.
* Caveat: one seed, n = 60; GPU fits are not reproducible bitwise. The fit was finalized at step 201 by an external
  stop signal, with patience at 2 of 4 and the curve flat, so it is likely immaterial. Sampling is unchanged from the
  canonical mapped arm (no presence penalty).

**Deviations.** (1) No runner: the Gemma track's direct `kvt step` fit was up on GPUs 2, 3, so the fit / eval / score ran as
direct steps pinned to GPUs 0, 1, with `KVT_DURABLE=/root/kvt-fixq-durable` (a local scratch root, so no geesefs push).
(2) Stage-1 base digest 238e90980ecc054f, not 1c70fe46159b3601 (same solve, above). (3) The external finalize at step 201.
(4) Eval sharded by hand (`fixq_eval_shard.py`), first launch failed on a frozen-args bug, fixed in c862bc08. (5) The
optional r1 smoke was replaced by the 6-item attention-output probe, which measures the knob's own quantity at eval time.

**GPU hours.** Fit 17:24-18:37 UTC on 2 GPUs (2.4 GPU-h); eval 18:41-18:53 on 2 GPUs (0.4); probe 0.1; GPU test 0.02.
Total ~2.9 GPU-h, ~1.9 h wall incl. the 9-min base copy.

**Artifacts (b300, hot only).**
* Map `/root/kvt/maps/qwen3.5-4b__qwen3.8-27b/b55ef7cc8cb0a58b/` (41.6 GB, record with the curve); a duplicate copy is
  in `/root/kvt-fixq-durable/maps/...` (scratch durable root), plus a duplicate of the stage-1 base there.
* Stage-1 base restored at `/root/kvt/resume/103226cd7af34696/681257359318561b/`.
* Rows `/root/kvt/results/gsminf@on/mapped/qwen3.5-4b__qwen3.8-27b/7ac2f48227b05f5a.shard{0,1}.jsonl` +
  `7ac2f48227b05f5a.scores/gsminf@v1.jsonl`.
* Probe `/root/kvt/fixq/r1/probe_{s2,aout16}.json`; logs `/root/kvt/logs/fixq_r1*.log`; reference rows copied to
  `/root/kvt/fixq/ref/`.
* Not pushed to /workspace (one-writer rule; the Gemma track is active). Push the rows / map when wanted.

## Round 2: dose-response oracle on the attention-slot error (eval time only, no fit)

**Hypothesis.** Nobody had measured how much the map's k / v error in the 16 attention layers must shrink before
retrieval comes back. H1: halving it (e = .5) recovers most of natkv's gain (gsminf >= .40), so a better-fitted
attention-slot map can reach it and later rounds should add capacity there. H0: e = .5 stays near s2 (<= .25), so
retrieval needs near-native k / v and no mean-error stage-2 knob can get there.

**Knob.** Eval-time blend factor e on the native k / v slots: `JobConfig.oracle_blend = 0.5` with the existing
`oracle_native = ["k", "v"]`. The 16 full-attention layers' k and v slots (RoPE-free, as the map writes them) become
`native + e * (mapped - native)`, computed in float32 and cast back. Every DeltaNet slot (q_pre / k_pre / v_pre / a / b)
stays mapped. e = 1 is the plain s2 arm; e = 0 is natkv. Second level (the plan's rule: e = .5 >= .45) e = .75.

**Held fixed.** Map sup1k_s2_tok (run key bde6c40991a72115, unchanged on b300 hot); reason4 gsminf@on (thinking on,
budget_first 16384, no retry, seed 0, loop stop, no presence penalty); HF continuous engine; the same 60 screen-20
items; the same source_chunk streamed build that the R1 / R3 improve oracle arms used; native head; bf16 map.

**Code (branch fixmaps-qwen, ea13ee7e, ada64a37, bde0bc73).**
* `JobConfig.oracle_blend: float | None` (needs `oracle_native`, 0 < e < 1); `ArmId.native_blend` (needs native_slots,
  0 < e < 1), keyed only when set (`arm_fields` adds `native_blend`); label `oracle_label(..., blend)` ->
  `map:sup1k_s2_tok+natkv@e0.5`. Threaded through `kvt/evals/arms.py` (job -> arm, `MappedPrefix.blend`),
  `kvt/pipeline/dag.py` (planned arm + args) and `kvt/pipeline/steps.py` (args -> ArmId).
* `kvt/maps/bridge.py`: `mapped_prefix(..., blend=)` -> `_put_native(mapped, native, blend)`.
* `configs/pipelines/fixq-r2-qwen.toml` (e = .5), `fixq-r2-qwen-e075.toml` (e = .75); `scripts/fixq_blend_smoke.py`.

**Validity checks (all hold).**
* Keys: `tests/evals/test_oracle_native_keys.py` 6 / 6 pass on the pod. New case: blend=None keeps the natkv key
  5466acbe3e36d7f6; blend=.5 gets a new key and the label `map:sup1k_s1_tok+natkv@e0.5`; a blend without native slots
  and e = 1.0 are refused. Plan: fit bde6c40991a72115 and eval / score cf78246b4417fa90 resolve **done**; only the
  new oracle arm is pending (e = .5: **5a6bf6ecf485f40c**; e = .75: **986a553dc199c315**).
* GPU smoke (GPU 0, the 2 shortest screen items, ctx 8.2k, 64-token continuation = prompt tail + receiver-native
  answer). The spliced rows equal `native + .5 * (mapped - native)` to bf16 rounding: max |err| .25 at |value| up to 83
  (half a bf16 ULP there), on all 64 / 96 spliced (slot, layer, range) blocks. KL vs the native prefill sits between
  the two ends on both items:

  | item (ctx) | KL e = 1 (s2) | KL e = .5 | KL e = 0 (natkv on s2) | top-1 e = 1 / .5 / 0 |
  |---|---|---|---|---|
  | hard-16k-op06-ecb9 (8,166) | .374 | .358 | .244 | .80 / .80 / .78 |
  | hard-16k-op07-8353 (8,208) | .644 | .521 | .205 | .70 / .75 / .75 |

  Next-token KL moves little from e = 1 to e = .5 (-4% / -19%) even though gsminf then nearly triples (below), so KL
  is again a poor proxy for retrieval.
* All 60 / 60 items scored for both levels.

**Results: gsminf@on, 60 items (20 per bucket).**

| arm | e | all | 0-16k | 16k-64k | 64k+ | at 16,384 % | loop % | cut % | think closed % | median gen tok | acc of finished rows |
|---|---|---|---|---|---|---|---|---|---|---|---|
| canonical s2 (cf78246b4417fa90) | 1 | .167 (10/60) | .15 | .20 | .15 | 55 | 28 | 83 | 17 | 16,384 | 1.00 (10) |
| **s2 + natkv@e0.75 (986a553dc199c315)** | .75 | **.217 (13/60)** | .40 | .05 | .20 | 62 | 17 | 78 | 22 | 16,384 | 1.00 (13) |
| **s2 + natkv@e0.5 (5a6bf6ecf485f40c)** | .5 | **.467 (28/60)** | .70 | .30 | .40 | 52 | 2 | 53 | 48 | 16,384 | 1.00 (28) |
| s1 + natkv (5466acbe3e36d7f6; s1 base) | 0 | .617 (37/60) | .90 | .55 | .40 | 38 | 0 | 38 | 62 | 13,998 | 1.00 (37) |
| source qwen3.5-4b (de7445c717bb118f) | - | .600 (36/60) | .85 | .45 | .50 | 37 | 2 | 38 | 63 | 13,941 | .97 (37) |

At 16,384 by bucket: e.75 50 / 65 / 70, e.5 30 / 70 / 55, s2 55 / 60 / 50. Loop % by bucket: e.75 10 / 30 / 10,
e.5 0 / 0 / 5, s2 30 / 20 / 35.

| paired diff (95% CI) | all (n=60) | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| **e.5 - s2** | **+.300 [+.167, +.433]*** | +.550 [+.30, +.80]* | +.100 [-.15, +.35] | +.250 [+.10, +.45]* |
| e.5 - natkv (s1 base) | -.150 [-.283, -.017]* | -.200 [-.45, .00] | -.250 [-.45, -.10]* | .000 [-.25, +.25] |
| e.5 - source | -.133 [-.283, +.017] n.s. | -.150 [-.40, +.10] | -.150 [-.45, +.15] | -.100 [-.35, +.15] |
| e.75 - s2 | +.050 [-.083, +.183] n.s. | +.250 [.00, +.50] | -.150 [-.35, +.05] | +.050 [-.15, +.25] |
| e.75 - e.5 | -.250 [-.400, -.100]* | -.300 [-.55, .00] | -.250 [-.50, .00] | -.200 [-.45, +.05] |
| natkv (s1 base) - s2 | +.450 [+.300, +.583]* | +.750* | +.350* | +.250* |

**Dose-response (gsminf vs the fraction e of the map's k / v error kept on the 16 attention layers):**
e = 1 .167 -> e = .75 .217 (n.s. vs s2) -> e = .5 .467 -> e = 0 .617 (s1 base). The curve is a knee, not a line: the
first quarter of the error removed buys nothing; the second quarter buys most of the gain (+.25 between .75 and .5).
With the improve-measured k NRMSE of the linear maps at about .43-.46, the knee sits between roughly .33 (e = .75) and
.22 (e = .5) k NRMSE, i.e. a map at ~.2 NRMSE on these slots (GLM-level fit precision) would be on the good side.

Item overlap at e = .5: 24 of its 28 correct items are natkv-correct; 4 are its own. Of the 13 items natkv solves and
e = .5 misses, 12 are rows at the 16,384 cap (not loops, think not closed) and 1 is a loop stop. So at e = .5 loops
are essentially gone (28% -> 2%) and every finished row is right; the remaining gap to natkv is in rows that think too
long, mostly 16k-64k.

**Verdict (per the criterion): informative WIN for H1.** e = .5 - s2 = +.300 [+.167, +.433], CI above 0, above the +.25
bar, and e = .5 reaches .467 >= .40. It ties the source (-.133 [-.283, +.017], n.s.) and stays below natkv (-.150*,
whose base is the s1 map, not s2). The e = .75 bracket ties s2 (+.050, n.s.) and is clearly below e = .5 (-.250*), so
the tolerance is steep: about half the current k / v error must go before retrieval returns, and one quarter is not
enough. Halving the error is reachable in principle by a better fit, so the next rounds should put capacity / precision
into the attention-slot map (k and v of the 16 attention layers, layers 31-55 first), judged by attention-slot NRMSE
reaching ~.2 before any eval. Caveats: n = 60, one seed; a blend scales the existing error uniformly, whereas a better
fitted map will have a differently shaped residual; natkv's e = 0 point is on the s1 base (no s2-base e = 0 row run,
per the no-baseline rule). The deployable gap is unchanged: no map changed in this round.

**Deviations.** (1) The smoke ran on GPU 0 while shard 1 of e = .5 already ran on GPU 1 (shard 0 waited for the smoke);
the smoke passed, so no rows were discarded. (2) The pod has no GitHub key: commits reached /root/kvc-fixq by git
bundle (scp), not fetch. (3) natkv rows 5466acbe3e36d7f6 copied from /workspace (read only) to /root/kvt/fixq/ref/.

**GPU hours.** e = .5: smoke + eval 19:07-19:27 UTC on 2 GPUs (~0.65 GPU-h); e = .75: 19:28-19:45 on 2 GPUs (~0.55).
Total ~1.2 GPU-h, ~0.9 h wall. GPUs 0, 1 free at the end; no fixq process left.

**Artifacts (b300, hot only).**
* Rows `/root/kvt/results/gsminf@on/mapped/qwen3.5-4b__qwen3.8-27b/5a6bf6ecf485f40c.shard{0,1}.jsonl` (+ `.scores/`),
  `986a553dc199c315.shard{0,1}.jsonl` (+ `.scores/`); the scores (not the rows) also under `/root/kvt-fixq-durable/results/...`.
* Smoke `/root/kvt/fixq/r2/smoke.json`; launch scripts `/root/kvt/fixq/r2/run*.sh`; logs `/root/kvt/logs/fixq_r2*.log`.
* Not pushed to /workspace (one-writer rule; the Gemma track is active).
