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

## Round 3: norm vs direction decomposition of the attention-slot error (eval time only, no fit)

**Question (user steer, 19:40 UTC).** Round 2 showed that halving the s2 map's k / v error on the 16 attention layers
brings retrieval back (.467). Is the harmful part of that error the SIZE of each row (scale / sharpness; a free renorm or
gain would fix it) or its DIRECTION (needs capacity)? H_norm: regression to the mean shrinks the token-specific
(centered) part; prediction: centered K RMS ratio median < .9, mapped entropy higher, norm_c(K+V) gsminf >= .40.
H_dir: norm ratios ~.9-1.1; dir_c recovers about as much as e = .5, norm_c ties s2.

**Knob.** Eval-time oracle swap type on the k / v slots of the 16 attention layers, s2 base:
`JobConfig.oracle_swap` (with `oracle_native = ["k", "v"]`) -> `ArmId.native_swap`, keyed only when set. Per token and
KV head ([.., T, 4, 256]), float32, RoPE-free slots, `kvt.maps.bridge.swap_rows`:
* `norm`: x' = x_map * |x_nat| / |x_map| (mapped direction, native norm);
* `dir`: x' = x_nat * |x_map| / |x_nat| (native direction, mapped norm);
* `norm_c` / `dir_c`: the same on x - mu, nat - mu, mu added back; mu = the per-head mean of the NATIVE rows of the
  streamed piece (the eval's build ranges are 4096 rows, so mu is per 4096-row piece, not per prompt).

**Held fixed.** Map sup1k_s2_tok (bde6c40991a72115, hot on b300); reason4 gsminf@on (thinking on, budget_first 16384,
no retry, seed 0, loop stop, no presence penalty); HF continuous engine; the source_chunk streamed build of R2; native
head rows; bf16 map; the same 60 screen-20 items.

**Code (branch fixmaps-qwen, f08d4a2b .. ).** `ORACLE_SWAPS`, `JobConfig.oracle_swap` (needs `oracle_native`, refuses
`oracle_blend`), `ArmId.native_swap` (validated; label `map:sup1k_s2_tok+natkv@norm_c`), threaded through
`arms.py` (`MappedPrefix.swap`), `dag.py`, `steps.py`; `bridge.swap_rows` + `_put_native(..., swap, heads)`.
Tests `tests/evals/test_oracle_native_keys.py` 9 / 9 pass on the pod: an unset swap keeps natkv 5466acbe3e36d7f6; the
four swaps get four new keys and labels; swap without native slots, an unknown kind, or swap + blend are refused;
`swap_rows` math (dir of x = nat is nat, norm∘dir = nat, every swap idempotent on native rows, norm keeps the mapped
direction at the native norm). Scripts: `scripts/fixq_attn_decomp.py` (STEP A), `scripts/fixq_decomp_analyze.py`,
`scripts/fixq_swap_smoke.py`; pipelines `configs/pipelines/fixq-r3-qwen-{normc,dirc,norm,dir}.toml`.

**Deviation: mu is per 4096-row piece.** The plan said 8192; the eval's streamed build ranges are
`min(BUILD_RANGE = 4096, source prefill_chunk)`, so `_put_native` sees 4096-row pieces and the `_c` swaps center by
the per-head native mean of each 4096-row piece (the first piece includes the 45 native head rows, which are then
overwritten by `_put_head` anyway). STEP A builds its arms piece by piece the same way.

### STEP A (no generation): attention at the native continuation queries, 60 items

`scripts/fixq_attn_decomp.py`, 30 / 30 items on GPUs 0 / 1, ~5 s per item. Per item: receiver native prefill, then a
128-token continuation (prompt tail + receiver-native answer from `828c79332a5b425d`) recording the post-RoPE queries
(24 heads), keys and values of the 16 attention layers; the s2 map's RoPE-free k / v rows and the native rows of the
same pieces from the eval's own streamed build (spy on `_put_native`); every arm built per piece with
`bridge.swap_rows` / the blend formula, head rows native, rounded to bf16, RoPE re-applied at 0..n-1; attention of the
NATIVE queries over [arm context keys + native continuation keys] (causal, GQA, scale 1/16), o = p @ V_arm.
Context metrics are over the mapped rows [45, n) (the head is native in every arm); entropy and o over all keys.
`ctx_mass` = attention mass on the mapped context; `mass8` = mass on native's top-8 context positions;
G = (arm - s2) / (e.5 - s2).

**Native-prefill caveat found and fixed (affects tooling, possibly engines).** The first STEP A pass used
`rec.prefill(chunk=8192)` for the native reference; on 15 of 60 items the native cache keys disagreed grossly with the
oracle's own capture (`capture_chunks`, 4096-token forwards) in the context's last rows (max |k| diff up to 12.6, rel
.5-1.1). A debug on rank 22 (ctx 21,367, `/root/kvt/fixq/r3/ropedbg.py`) shows prefill chunks 2048 / 4096 and the
capture agree everywhere (max |diff| .03 = bf16), while chunks 8192 / 16384 / 32768 all agree with EACH OTHER and
differ only on rows after the last 4096-multiple (20,481+) when a forward's length mod 4096 is small and the forward is
longer than 4096; it happened on every item whose ctx mod 8192 was in (4096, ~5450]. Which path is right was not
established (2048 / 4096 agree with each other exactly). STEP A was rerun with `--native-chunk 4096` (= the capture's
pieces; max RoPE re-application error then 3.2e-3 on every item); all aggregates below are from the rerun and agree with
the first pass to 3 decimals (the affected rows are <= 1.4k tail rows per item). **Worth a check by the Evals session:
any HF prefill whose single forward is > 4096 tokens could carry this tail discrepancy (native-arm prompts, R1 / R2
probes used chunk 8192).**

**Attention metrics, layers 31-55 (7 layers), mean over 60 items** (all 16 layers in `/root/kvt/fixq/r3/stepa_4096.txt`;
same ordering of arms). `k_*` arms swap K only (V mapped); they have the same K-side metrics as `kv_*`, only aout differs.

| arm | top-32 overlap | top-8 | native-top-8 mass | ctx mass | logit Pearson | entropy | logit std ratio | attn-out rel MSE | G top-32 | G mass8 |
|---|---|---|---|---|---|---|---|---|---|---|
| native | 1 | 1 | .102 | .495 | 1 | 4.92 | 1 | 0 | | |
| s2 (e = 1) | .211 | .198 | .028 | .271 | .526 | 4.10 | .686 | .136 | 0 | 0 |
| e = .75 | .291 | .271 | .036 | .257 | .768 | 4.01 | .681 | .122 | +.41 | +.42 |
| e = .5 | .406 | .372 | .047 | .278 | .921 | 4.09 | .741 | .092 | +1 | +1 |
| kv norm | .207 | .197 | .036 | .408 | .518 | 4.70 | .827 | .140 | -.02 | +.38 |
| kv dir | .693 | .608 | .063 | .311 | .997 | 4.23 | .819 | .075 | +2.47 | +1.81 |
| **kv norm_c** | .208 | .194 | .055 | .476 | .504 | 4.77 | .876 | .174 | -.02 | +1.40 |
| **kv dir_c** | .599 | .523 | .042 | .258 | .990 | 4.06 | .770 | .092 | +1.99 | +.72 |
| k norm / k dir | = kv | | | | | | | .120 / .119 | | |
| k norm_c / k dir_c | = kv | | | | | | | .130 / .135 | | |
| tau 1.1 (K) | .211 | .198 | .053 | .381 | .526 | 4.38 | .755 | .129 | 0 | +1.30 |
| tau 1.25 (K) | .211 | .198 | .104 | .568 | .526 | 4.58 | .858 | .199 | 0 | +3.99 |
| tau 1.5 (K) | .211 | .198 | .189 | .817 | .526 | 4.28 | 1.029 | .442 | 0 | +8.49 |

All 16 layers: s2 / e.5 / norm_c / dir_c top-32 .320 / .531 / .335 / .671, mass8 .035 / .052 / .061 / .047,
aout .102 / .057 / .131 / .056. Per layer, top-32 of s2 falls from .49 (L3) to .16-.21 (L39-59); dir_c lifts every layer
to .51-.80, norm_c none (per-layer table in the txt).

Reading:
* The s2 map does NOT flatten attention over its own rows; it moves mass OFF them. Mapped entropy is LOWER than native
  (4.10 vs 4.92) because the context's share of attention drops from .50 to .27; the rest goes to the full-scale native
  head / sink and continuation rows. Within the context, the ranking is badly wrong (top-32 overlap .21, logit Pearson
  .53).
* Scale (norm, norm_c, tau) restores mass and changes nothing about WHICH rows are attended (tau leaves the ranking
  exactly unchanged; norm swaps move top-32 by -.02). tau = 1.25 matches native's top-8 mass (.104 vs .102).
* Direction (dir, dir_c) restores the ranking far beyond e = .5 (top-32 .60-.69 vs .41, Pearson .99) but keeps the
  shrunk scale (ctx mass .26-.31).
* Pre-registered STEP-B choice: tau-best has G top-32 = 0 (not >= 1 on both) -> not swapped in. Uncentered vs centered:
  dir beats dir_c by +.48 G (top-32) but norm does not beat norm_c (-.02 vs -.02 top-32; .38 vs 1.40 mass8), so the
  "uncentered pair higher by > .3" condition fails at the pair level -> the default pair **norm_c + dir_c**.

**Norm audit, s2 vs native, mapped rows of the 60 items** (RoPE-free; per (item, KV head) aggregate, p10 / p50 / p90 over
items x 4 heads; "tok" = median over items x heads of per-token quantiles; centered = minus the per-head native mean
over the prompt; NRMSE = realized ||map - nat|| / ||nat|| per item, median):


K:

| layer | NRMSE | NRMSE centered | RMS ratio | centered RMS ratio | cos | centered cos | tok ratio p50 | tok centered ratio p10/p50/p90 | mean share |mu|^2/E|x|^2 |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.422 | 0.703 | 0.93/0.95/0.96 | 0.88/0.93/0.96 | 0.86/0.92/0.94 | 0.68/0.73/0.80 | 0.95 | 0.81/0.95/1.06 | 0.68 |
| 7 | 0.449 | 0.737 | 0.91/0.94/0.99 | 0.92/0.99/1.03 | 0.87/0.90/0.91 | 0.67/0.69/0.78 | 0.95 | 0.86/1.00/1.13 | 0.61 |
| 11 | 0.480 | 0.729 | 0.89/0.91/0.94 | 0.85/0.90/0.92 | 0.86/0.87/0.91 | 0.63/0.70/0.75 | 0.91 | 0.79/0.90/1.01 | 0.57 |
| 15 | 0.614 | 0.825 | 0.88/0.90/0.91 | 0.82/0.86/0.87 | 0.76/0.80/0.83 | 0.54/0.60/0.63 | 0.90 | 0.74/0.86/0.97 | 0.46 |
| 19 | 0.634 | 0.849 | 0.89/0.91/0.95 | 0.84/0.86/0.97 | 0.74/0.79/0.82 | 0.54/0.56/0.67 | 0.91 | 0.75/0.86/0.98 | 0.45 |
| 23 | 0.654 | 0.855 | 0.85/0.88/0.91 | 0.80/0.83/0.89 | 0.72/0.77/0.80 | 0.52/0.56/0.61 | 0.88 | 0.74/0.83/0.94 | 0.41 |
| 27 | 0.673 | 0.845 | 0.85/0.86/0.87 | 0.79/0.81/0.83 | 0.72/0.75/0.77 | 0.52/0.56/0.64 | 0.87 | 0.73/0.81/0.89 | 0.38 |
| 31 | 0.735 | 0.893 | 0.81/0.83/0.85 | 0.75/0.78/0.82 | 0.65/0.68/0.74 | 0.48/0.52/0.54 | 0.83 | 0.71/0.78/0.87 | 0.31 |
| 35 | 0.771 | 0.916 | 0.78/0.81/0.84 | 0.74/0.77/0.79 | 0.62/0.65/0.68 | 0.44/0.47/0.52 | 0.81 | 0.68/0.77/0.85 | 0.29 |
| 39 | 0.807 | 0.944 | 0.78/0.80/0.83 | 0.72/0.75/0.78 | 0.58/0.62/0.66 | 0.40/0.44/0.48 | 0.80 | 0.66/0.75/0.83 | 0.27 |
| 43 | 0.800 | 0.930 | 0.74/0.79/0.83 | 0.69/0.72/0.78 | 0.57/0.62/0.67 | 0.38/0.43/0.53 | 0.78 | 0.62/0.72/0.81 | 0.26 |
| 47 | 0.812 | 0.952 | 0.75/0.79/0.83 | 0.70/0.72/0.78 | 0.56/0.61/0.65 | 0.37/0.42/0.49 | 0.79 | 0.63/0.73/0.82 | 0.27 |
| 51 | 0.818 | 0.939 | 0.75/0.80/0.84 | 0.69/0.73/0.77 | 0.55/0.60/0.66 | 0.40/0.44/0.48 | 0.80 | 0.64/0.73/0.82 | 0.25 |
| 55 | 0.815 | 0.943 | 0.80/0.82/0.84 | 0.72/0.74/0.77 | 0.57/0.61/0.66 | 0.41/0.44/0.48 | 0.82 | 0.65/0.74/0.84 | 0.26 |
| 59 | 0.810 | 0.928 | 0.81/0.83/0.85 | 0.76/0.77/0.79 | 0.58/0.62/0.66 | 0.44/0.47/0.50 | 0.83 | 0.66/0.78/0.88 | 0.25 |
| 63 | 0.812 | 0.927 | 0.80/0.82/0.85 | 0.76/0.77/0.80 | 0.58/0.61/0.65 | 0.44/0.47/0.50 | 0.82 | 0.68/0.78/0.86 | 0.22 |
| all | 0.746 | 0.900 | 0.79/0.84/0.94 | 0.72/0.79/0.93 | 0.59/0.68/0.90 | 0.42/0.51/0.70 | 0.84 | 0.70/0.79/0.88 | 0.31 |

V:

| layer | NRMSE | NRMSE centered | RMS ratio | centered RMS ratio | cos | centered cos | tok ratio p50 | tok centered ratio p10/p50/p90 | mean share |mu|^2/E|x|^2 |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.653 | 0.777 | 0.79/0.84/0.92 | 0.74/0.82/0.89 | 0.73/0.76/0.88 | 0.57/0.67/0.78 | 0.93 | 0.67/0.93/1.08 | 0.26 |
| 7 | 0.621 | 0.737 | 0.84/0.89/0.94 | 0.86/0.92/0.97 | 0.65/0.81/0.84 | 0.57/0.71/0.76 | 0.94 | 0.81/0.99/1.14 | 0.23 |
| 11 | 0.671 | 0.774 | 0.84/0.88/0.93 | 0.86/0.89/0.95 | 0.68/0.75/0.79 | 0.56/0.65/0.73 | 0.93 | 0.75/0.95/1.13 | 0.23 |
| 15 | 0.801 | 0.907 | 0.84/0.87/0.90 | 0.88/0.91/0.94 | 0.58/0.62/0.70 | 0.48/0.52/0.60 | 0.89 | 0.75/0.94/1.14 | 0.22 |
| 19 | 0.743 | 0.819 | 0.81/0.83/0.88 | 0.82/0.85/0.89 | 0.57/0.62/0.76 | 0.48/0.54/0.70 | 0.86 | 0.73/0.88/1.02 | 0.18 |
| 23 | 0.820 | 0.906 | 0.73/0.78/0.80 | 0.75/0.81/0.85 | 0.43/0.57/0.66 | 0.34/0.45/0.58 | 0.80 | 0.69/0.84/1.04 | 0.18 |
| 27 | 0.741 | 0.858 | 0.77/0.78/0.82 | 0.76/0.78/0.80 | 0.58/0.63/0.72 | 0.43/0.51/0.59 | 0.79 | 0.68/0.79/0.92 | 0.23 |
| 31 | 0.806 | 0.905 | 0.69/0.71/0.76 | 0.69/0.71/0.73 | 0.55/0.59/0.65 | 0.45/0.47/0.50 | 0.72 | 0.61/0.72/0.84 | 0.20 |
| 35 | 0.826 | 0.909 | 0.61/0.70/0.74 | 0.61/0.67/0.71 | 0.46/0.53/0.65 | 0.38/0.42/0.52 | 0.70 | 0.56/0.68/0.79 | 0.17 |
| 39 | 0.872 | 0.971 | 0.57/0.69/0.74 | 0.60/0.68/0.73 | 0.40/0.50/0.59 | 0.29/0.36/0.45 | 0.70 | 0.56/0.70/0.82 | 0.18 |
| 43 | 0.835 | 0.942 | 0.63/0.68/0.80 | 0.60/0.66/0.78 | 0.46/0.54/0.64 | 0.29/0.39/0.51 | 0.71 | 0.56/0.69/0.81 | 0.22 |
| 47 | 0.908 | 0.987 | 0.57/0.63/0.83 | 0.54/0.62/0.79 | 0.40/0.44/0.58 | 0.28/0.32/0.43 | 0.65 | 0.49/0.65/0.77 | 0.15 |
| 51 | 0.860 | 0.926 | 0.58/0.76/0.86 | 0.58/0.74/0.83 | 0.41/0.52/0.61 | 0.34/0.42/0.51 | 0.76 | 0.59/0.75/0.92 | 0.14 |
| 55 | 0.836 | 0.887 | 0.73/0.78/0.81 | 0.72/0.75/0.78 | 0.46/0.53/0.67 | 0.44/0.47/0.49 | 0.81 | 0.46/0.80/1.15 | 0.08 |
| 59 | 0.743 | 0.848 | 0.77/0.81/0.85 | 0.68/0.74/0.78 | 0.60/0.68/0.73 | 0.47/0.50/0.53 | 0.87 | 0.48/0.80/1.16 | 0.24 |
| 63 | 0.436 | 0.943 | 0.92/0.93/0.98 | 0.60/0.74/0.85 | 0.87/0.89/0.95 | 0.33/0.41/0.49 | 0.94 | 0.53/0.76/0.98 | 0.76 |
| all | 0.802 | 0.900 | 0.65/0.80/0.91 | 0.61/0.77/0.90 | 0.45/0.61/0.83 | 0.34/0.48/0.69 | 0.83 | 0.63/0.80/1.00 | 0.20 |


* The shrink is real: centered K RMS ratio median .79 over all layers (.72-.78 in layers 31-55, p90 <= .82 there); V
  shrinks more (.62-.75 in 31-55). Per-token centered ratios are tight (p10-p90 ~.65-.85), so it is a fairly uniform
  per-head shrink, not a few bad tokens. Centered cosines are low (.42-.52 in 31-55 for K, .32-.47 for V).
* **The realized eval-time error is far larger than the fit's held-out numbers.** K NRMSE on these eval prompts is
  .74-.82 in layers 31-63 (all 16: median .75; centered .90), against the ~.43-.46 held-out stage-1 k NRMSE quoted in
  the improve log; it rises mildly with context (.77 at 8-16k, .80 at 16-59k; corr .82 over this narrow range). So R2's
  knee, restated in realized terms: e = .75 ~ .59 and e = .5 ~ .40 realized K NRMSE in layers 31-55 (the blend scales
  the error linearly). R2's "~.2-.33" translation used the held-out scale and should read "~.40-.59 realized on
  eval-like prompts". Any NRMSE gate for round 4 should be measured on long eval-like prompts, not on held-out docs.
* No code-level norm bug (agrees with the 19:35 code audit): K's mean share |mu|^2 / E|k|^2 is .68 at L3 falling to
  .22-.31 in layers 27-63; nothing is double-normalized (the arms rebuilt from the RoPE-free native rows re-apply
  RoPE onto the native cache keys to 3.2e-3 relative, bf16 level).

**Proxy check (pre-registered: calibration arms s2 / e.75 / e.5 x 60 items, gsminf correctness).** Point-biserial r of
the per-item metric (layers 31-55 / all 16; "within" = centered per item, i.e. the arm effect only):

| metric | pooled r (31-55) | pooled r (all) | within-item r (31-55) | within-item r (all) |
|---|---|---|---|---|
| top-32 overlap | +.322 | +.318 | +.371 | +.360 |
| top-8 overlap | +.307 | +.304 | +.364 | +.356 |
| native-top-8 mass | +.365 | +.357 | +.383 | +.379 |
| logit Pearson | +.252 | +.256 | +.322 | +.325 |
| entropy | +.138 | -.004 | +.086 | -.080 |
| attn-out rel MSE | -.243 | -.254 | -.391 | -.374 |

Across the blend family, top-k overlap / mass track correctness moderately (r ~.32-.38), about like attention-output
error (within-item -.39). (Next-token KL was not computed in STEP A; R2's KL moved 4-19% from e = 1 to .5.) But the
proxy does NOT transfer out of the family: adding the two STEP-B arms (5 arms x 60) drops top-32 to +.13 / +.14 and
mass8 to +.06 / -.00, because dir_c has top-32 G = 2.0 and gsminf .183. Attention-output error holds best (-.24 / -.31)
but also misses dir_c (aout = e.5's .092, gsminf .183 vs .467). **No 128-query attention metric here predicts gsminf
across swap types.**

### STEP B: gsminf@on, norm_c and dir_c (K and V jointly), 60 items, HF engine

Smokes first (`scripts/fixq_swap_smoke.py`, GPU 0, the 2 shortest items, 8.2k ctx): the spliced rows equal an
independent float64 per-head reimplementation of the swap to bf16 rounding (norm_c max |err| .249 at |value| up to 98;
dir_c .232 at 91; half a bf16 ULP there; 64 / 96 blocks); next-token KL vs native on a 64-token continuation:

| item | KL map (s2) | KL norm_c | KL dir_c | KL natkv |
|---|---|---|---|---|
| hard-16k-op06 (8,166) | .374 | .481 | .284 | .244 |
| hard-16k-op07 (8,208) | .644 | .497 | .452 | .205 |

Plan check (`scripts/improve_r3_plan.py`): fit bde6c40991a72115 and eval cf78246b4417fa90 done; only the new arm (and
its score) pending: **norm_c 0b668895ad5d8048**, **dir_c 4c0be5839b736b5e** (norm 5fcafbc62dfd4f04 and dir
9e0f09b056ba3e60 keyed, not run). 2 shards per arm on GPUs 0 / 1 (`scripts/fixq_eval_shard.py`), 60 / 60 scored.

| arm | all | 0-16k | 16k-64k | 64k+ | at 16,384 % | loop % | cut % | think closed % | median gen tok | acc of finished rows |
|---|---|---|---|---|---|---|---|---|---|---|
| s2, e = 1 (cf78246b4417fa90) | .167 (10/60) | .15 | .20 | .15 | 55 | 28 | 83 | 17 | 16,384 | 1.00 (10) |
| e = .75 (986a553dc199c315) | .217 (13/60) | .40 | .05 | .20 | 62 | 17 | 78 | 22 | 16,384 | 1.00 (13) |
| e = .5 (5a6bf6ecf485f40c) | .467 (28/60) | .70 | .30 | .40 | 52 | 2 | 53 | 48 | 16,384 | 1.00 (28) |
| **s2 + natkv@norm_c (0b668895ad5d8048)** | **.050 (3/60)** | .00 | .15 | .00 | 58 | 33 | 92 | 7 | 16,384 | .60 (5) |
| **s2 + natkv@dir_c (4c0be5839b736b5e)** | **.183 (11/60)** | .20 | .05 | .30 | 80 | 2 | 82 | 18 | 16,384 | 1.00 (11) |
| natkv on s1 (5466acbe3e36d7f6) | .617 (37/60) | .90 | .55 | .40 | 38 | 0 | 38 | 62 | 13,998 | 1.00 (37) |
| source (de7445c717bb118f) | .600 (36/60) | .85 | .45 | .50 | 37 | 2 | 38 | 63 | 13,941 | .97 (37) |

At 16,384 by bucket: norm_c 80 / 45 / 50, dir_c 80 / 90 / 70 (s2 55 / 60 / 50). Loop % by bucket: norm_c 20 / 40 / 40,
dir_c 0 / 5 / 0 (s2 30 / 20 / 35).

| paired diff (95% CI, 10k) | all (n = 60) | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| **dir_c - s2** | **+.017 [-.100, +.133] n.s.** | +.050 [-.15, +.25] | -.150 [-.30, .00] | +.150 [-.05, +.35] |
| **norm_c - s2** | **-.117 [-.233, .000] n.s.** | -.150 [-.30, .00] | -.050 [-.30, +.20] | -.150 [-.35, .00] |
| dir_c - e.5 | -.283 [-.417, -.150]* | -.500* | -.250 [-.50, .00] | -.100 [-.35, +.15] |
| norm_c - e.5 | -.417 [-.550, -.283]* | -.700* | -.150 [-.40, +.10] | -.400* |
| dir_c - source | -.417 [-.567, -.267]* | -.650* | -.400* | -.200 [-.45, +.05] |
| norm_c - source | -.550 [-.683, -.417]* | -.850* | -.300* | -.500* |
| dir_c - natkv (s1 base) | -.433 [-.583, -.283]* | -.700* | -.500* | -.100 [-.30, +.10] |
| dir_c - norm_c | +.133 [+.017, +.250]* | +.200* | -.100 [-.30, +.10] | +.300* |

**Verdict (pre-registered rules): JOINT. Neither part alone is enough; both swaps tie s2 and neither is a WIN.**
* norm_c (native token-specific scale, mapped direction) .050: ties s2 (-.117 [-.233, .000], at the edge of a loss),
  loops stay (33%), and it is the only arm whose finished rows are wrong (3 / 5). Restoring the size of the shrunk keys
  and values while their direction is wrong pulls the full-scale attention back onto wrongly ranked rows. **The free
  fix is ruled out:** H_norm's prediction (norm_c >= .40) fails clearly although its audit premise holds (centered K RMS
  ratio median .79 < .9). By extension the renorm (a) / centered gain (b) / tau sharpening on the plain s2 map should
  not be expected to help (tau was not generated; it changes exactly what norm_c changes, mass not ranking).
* dir_c (native direction, mapped token-specific norm) .183: ties s2 (+.017 [-.100, +.133]) and is clearly below e = .5
  (-.283*). It does remove the loops (28% -> 2%, like e = .5), and every finished row is right, but 80% of its rows run
  to the 16,384 cap (s2 55%, e.5 52%) and only 18% close thinking. So exact direction fixes the degenerate looping but
  not the answer: something in the per-token / per-head scale that dir_c keeps from the map (a uniform ~.75 shrink of
  the token part of K and V, plus V's mean) still costs as much as the whole s2 error does. dir_c beats norm_c
  (+.133 [+.017, +.250]*).
* Round-4 lever per the decision rules: **full-vector precision on the 16 attention layers' k AND v** (a stage-2
  slot-MSE term on those slots, or attention-slot capacity), judged first by realized NRMSE on long eval-like prompts,
  needing roughly e = .5's level (K ~.40 realized in 31-55, from ~.79 now) before any gsminf run.
* STEP A's second verdict: top-k overlap / mass correlate with correctness within the blend family (r ~.32-.38) but do
  not predict across swap types (dir_c: top-32 G 2.0, gsminf .183). They are not a better proxy than attention-output
  error, and none of these 128-query attention metrics is good enough to replace the eval for choosing a fix.

Caveats: n = 60, one seed; the swaps are oracles (they need the native row); mu per 4096-row piece; STEP A uses 128
continuation queries from the receiver-native answer, not the mapped arm's own generation; dir and norm (uncentered)
were measured in STEP A only.

**GPU / wall.** STEP A 2 passes x 2 GPUs x ~8 min, RoPE debug ~10 min on GPU 0, smokes 2 x 2.5 min, STEP B norm_c
20:08-20:29 and dir_c 20:29-20:45 on 2 GPUs: ~1.6 GPU-h, ~1.1 h wall (19:51-21:00 UTC). GPUs 0, 1 free at the end; no
fixq process left.

**Artifacts (b300, hot only; not pushed to /workspace).**
* Rows + scores `/root/kvt/results/gsminf@on/mapped/qwen3.5-4b__qwen3.8-27b/{0b668895ad5d8048,4c0be5839b736b5e}.shard{0,1}.jsonl`
  and `.scores/gsminf@v1.jsonl`; score copies under `/root/kvt-fixq-durable/results/...` (scratch durable root).
* STEP A `/root/kvt/fixq/r3/decomp4096_shard{0,1}.jsonl` (the reported pass), `decomp_shard{0,1}.jsonl` (first pass,
  chunk-8192 native reference), `stepa_4096.txt`, `stepa_4096_proxy5.txt`, `stepa_all.txt`; STEP B
  `/root/kvt/fixq/r3/stepb_analysis.txt`; smokes `smoke_{norm_c,dir_c}.json`; RoPE / prefill-chunk debug
  `ropedbg.py` + `/root/kvt/logs/fixq_r3_ropedbg{,2}.log`; launch scripts `stepa.sh`, `stepa4096.sh`, `stepb.sh`;
  logs `/root/kvt/logs/fixq_r3_*.log`.

## Round 4: a free scalar key gain tau on the s2 map's attention-layer keys (eval time only, no fit)

**Hypothesis (P10 on Qwen).** The canonical s2 map's attention-layer keys are too flat (R3 STEP A: logit std ratio
~.77, context mass .27 vs native .50). A uniform key gain sharpens retrieval enough to lift gsminf clearly above s2, as
k_g x1.5 did on Gemma (HF .233 vs .133, +.100 [+.033, +.183]). Pre-registered values tau = 1.25 and 1.5 (tau = 1 is
the existing s2 arm). STEP A had predicted mass changes only (tau 1.25 matches native top-8 mass, top-32 overlap
unchanged; 1.5 overshoots, ctx_mass .817).

**Knob.** `JobConfig.oracle_swap = "scale"` + `oracle_tau` (new; required iff scale, > 0), `ArmId.native_tau` keyed
only when set; `bridge.swap_rows(..., "scale", tau)` = `(tau * mapped.float()).to(dtype)`, the native row unused.
`oracle_native = ["k"]`: K only, on the 16 Qwen3.8-27B full-attention layers (3, 7, ..., 63). `_put_native` runs before
the head swap, so the 45 native head rows stay unscaled. V and every DeltaNet slot stay the plain map's. Equal to
folding tau into the k-slot map's output (zero inference cost). Pipelines `configs/pipelines/fixq-r4-qwen-tau125.toml`
(arm `map:sup1k_s2_tok+natk@x1.25`, key e8335e08182f327d) and `fixq-r4-qwen-tau150.toml` (`...@x1.5`,
fd9b7fa38c100729).

**Held fixed.** Map sup1k_s2_tok (bde6c40991a72115, digest fedaf565543273da); reason4 gsminf@on protocol (thinking on,
budget_first 16384, no retry, seed 0, loop stop, no presence penalty); HF continuous engine; the source_chunk streamed
build of R2 / R3 (it still runs the receiver's native prefill, unused by scale); [speed] as R3; the 60 screen-20 items.

**Validity.**
* Tests `tests/evals/test_oracle_native_keys.py` 12/12 on the pod. Unchanged keys asserted: plain s1 f736244ba34240e3,
  natkv 5466acbe3e36d7f6, s2 cf78246b4417fa90, e.5 5a6bf6ecf485f40c, e.75 986a553dc199c315, norm_c 0b668895ad5d8048,
  dir_c 4c0be5839b736b5e. Each tau gets its own key; tau without scale / scale without tau / tau <= 0 refused.
* GPU smoke (`scripts/fixq_tau_smoke.py`, 2 items, ctx 8166 / 8208, GPU 0): the spliced k rows equal
  `(tau * mapped).to(dtype)` exactly (max |err| 0.0, all 16 layers, k only). In the built caches: head keys
  bit-identical to the plain map's; the other keys equal tau x the plain keys to max |err| .10-.16 at |value| 17-21
  (<= ~1 bf16 ULP there, from rounding before vs after RoPE on both paths); all 16 other cache tensors (V, DeltaNet
  conv / recurrent state) bit-identical to the plain map.
* 64-token KL vs native (side column only): tau 1 / 1.25 / 1.5 = .374 / .278 / .452 and .644 / .578 / .796.
* 60 / 60 items generated and scored per arm (2 shards on GPUs 0, 1; tau 1.25 21:05-21:21, tau 1.5 21:18-21:33 UTC).

**Results (gsminf@on, HF engine, n = 60, 20 per bucket).**

| arm (HF) | all | 0-16k | 16k-64k | 64k+ | at 16,384 | loop | cut | think-closed | median gen tok | finished-row acc |
|---|---|---|---|---|---|---|---|---|---|---|
| tau 1.25 (e8335e08182f327d) | .033 (2/60) | .00 | .00 | .10 | 67% | 30% | 97% | 5% | 16,384 | 1.00 (2) |
| tau 1.5 (fd9b7fa38c100729) | .000 (0/60) | .00 | .00 | .00 | 2% | 98% | 100% | 0% | 3,456 | - (0) |
| s2 = tau 1 (cf78246b4417fa90) | .167 (10/60) | .15 | .20 | .15 | 55% | 28% | 83% | 17% | 16,384 | 1.00 (10) |
| norm_c (0b668895ad5d8048) | .050 (3/60) | .00 | .15 | .00 | 58% | 33% | 92% | 7% | 16,384 | .60 (5) |
| e.5 (5a6bf6ecf485f40c) | .467 (28/60) | .70 | .30 | .40 | 52% | 2% | 53% | 48% | 16,384 | 1.00 (28) |
| source (de7445c717bb118f) | .600 (36/60) | .85 | .45 | .50 | 37% | 2% | 38% | 63% | 13,941 | .97 (37) |

At 16,384 by bucket: tau 1.25 60 / 75 / 65, tau 1.5 0 / 0 / 5 (s2 55 / 60 / 50). Loop % by bucket: tau 1.25
40 / 25 / 25, tau 1.5 100 / 100 / 95 (s2 30 / 20 / 35). Items vs s2: tau 1.25 won 1 / lost 9; tau 1.5 won 0 / lost 10.

| paired diff (95% CI, 10k) | all (n = 60) | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| **tau 1.25 - s2** | **-.133 [-.233, -.033]*** | -.150 [-.30, .00] | -.200 [-.40, -.05]* | -.050 [-.20, +.10] |
| **tau 1.5 - s2** | **-.167 [-.267, -.083]*** | -.150 [-.30, .00] | -.200 [-.40, -.05]* | -.150 [-.35, .00] |
| tau 1.5 - tau 1.25 | -.033 [-.083, .000] n.s. | .000 | .000 | -.100 [-.25, .00] |
| tau 1.25 - e.5 | -.433 [-.567, -.317]* | -.700* | -.300* | -.300* |
| tau 1.5 - e.5 | -.467 [-.600, -.350]* | -.700* | -.300* | -.400* |
| tau 1.25 - source | -.567 [-.700, -.450]* | -.850* | -.450* | -.400* |
| tau 1.5 - source | -.600 [-.717, -.483]* | -.850* | -.450* | -.500* |
| tau 1.25 - norm_c | -.017 [-.084, +.050] n.s. | .000 | -.150 [-.30, .00] | +.100 [.00, +.25] |
| tau 1.5 - norm_c | -.050 [-.117, .000] n.s. | .000 | -.150 [-.30, .00] | .000 |

**Verdict: LOSS at both values; no WIN; the Gemma P10 effect does NOT replicate on Qwen.** Both tau arms are
significantly below s2 (-.133* and -.167*), and the response is monotone in tau (1 .167 > 1.25 .033 > 1.5 .000), so
this is a dose-response, not best-of-2 noise. tau 1.5 turns almost every row into an early loop (98%, median 3,456
gen tokens): the receiver copies a context sentence over and over (e.g. "The average number of newborn children per
adult bumblebee poison dart frog in Maple Creek equals ..." repeated), which is what STEP A's ctx_mass .817 predicts
when the extra mass lands on wrongly ranked context rows. tau 1.25 keeps s2's cap / loop mix (67% at cap, 30% loop)
but solves 2 items instead of 10. Under the pre-registered rules, scale fixes are closed for Qwen: the error is
direction-dominated, and sharpening wrongly ranked keys hurts.

**Proxy / eval agreement.**
* STEP A (tau changes mass, not ranking) is consistent with the eval: no gain, and overshoot to context copying at 1.5.
  It did not predict the sign at 1.25, where it only said "native-level top-8 mass".
* 64-token KL disagrees again: tau 1.25 LOWERS KL on both smoke items (.374 -> .278, .644 -> .578) while gsminf falls
  .167 -> .033. That is the third time short-continuation KL moves the wrong way (R1 aout16, R2 e.5 vs e.75).
* Gemma vs Qwen: on Gemma's global layers k_g x1.5 helped (HF), on Qwen's attention layers any tau > 1 hurts. Gemma's
  value is v_norm(k_g/w), so its key scale is decoupled from V; on Qwen the K-only gain sits next to a V that R3
  measured as shrunk (.62-.75 centered RMS) and wrongly directed. Never compare these across pairs beyond the sign.

**Link to the central GLM question.** A uniform gain is the cheapest stand-in for DSA top-k's "infinite gain on the
selected set". On Qwen it makes things worse because the selected set is wrong (top-32 overlap .21). So GLM's
advantage is not sharper logits per se; it is that its keys point the right way (fit NRMSE ~.16), so whatever
sharpening its selection adds lands on the right rows. The Qwen lever stays full-vector precision on k AND v of the 16
attention layers (round 5: stage-2 slot-MSE on those slots).

Caveats: n = 60, one seed; tau applied to K only (per plan); the R3 caveats on oracles do not apply (scale needs no
native row), so the arms are deployable.

**GPU / wall.** Smoke ~2.5 min (GPU 0); evals 2 x 2 shards, ~16 min each: ~1.0 GPU-h, ~0.7 h wall
(20:58-21:40 UTC). GPUs 0, 1 free at the end; no fixq process left.

**Artifacts (b300, hot only; not pushed to /workspace).**
* Rows + scores `/root/kvt/results/gsminf@on/mapped/qwen3.5-4b__qwen3.8-27b/{e8335e08182f327d,fd9b7fa38c100729}.shard{0,1}.jsonl`
  and `.scores/gsminf@v1.jsonl`; score copies under `/root/kvt-fixq-durable/results/...` (scratch durable root).
* Smoke `/root/kvt/fixq/r4/smoke_tau.json`; analysis `/root/kvt/fixq/r4/analysis.txt`; launch script
  `/root/kvt/fixq/r4/run.sh`; logs `/root/kvt/logs/fixq_r4_*.log`.

## Round 5 (R5g): the GENERIC nonlinear reconstruction ceiling on the 32 attention slots

**Why GENERIC.** The first R5 (recon MLP trained on long gsminf@on eval-split prompts) was killed at 22:20 UTC under the
hard rule: the map is always generic; no benchmark item or doc may enter a fitted parameter. Its numbers survive only
as a diagnostic footnote below. This round re-runs the same MLP on the canonical stage-1 pool.

**Hypothesis (user, 21:45).** The linear per-token map is the bottleneck in the retrieval slots. A universal nonlinear
readout of the SAME per-token source features, trained on generic long docs, cuts the attention-slot k / v error enough
to cross R2's knee (realized K NRMSE in L31-55 from ~.79 toward e.5's ~.40, which scored .467), and so lifts gsminf@on
clearly above s2. Pre-registered readings: (a) gsminf jumps -> nonlinearity was missing; (b) NRMSE drops a lot but gsminf
ties -> reconstruction is not sufficient; (c) realized L31-55 NRMSE stays far from ~.40 -> per-token inputs lack the
information (next: R6, linear x conv taps, generic).

**Knob (one).** The training-document source of the committed R5 recon MLP: in-domain gsminf prompts -> the canonical
stage-1 DocSet that sup1k_s2_tok was fit on. Against the canonical map, the arm adds one thing: a residual MLP on the 32
attention slots trained on generic stage-1 docs. Map `sup1k_s2_tok_rmlp16g` (run key 94d79659e7b4bb9b).
* Each of the 32 slot maps (k, v of Qwen3.8-27B full-attention layers 3, 7, ..., 63) becomes `y = x W0 + MLP(x)`:
  W0 = s2's own W, frozen; x = the slot's unchanged canonical input (2 source attention layers + tok block, d_in 7168,
  no conv taps); MLP 7168 -> 4096 -> GELU -> 4096 -> GELU -> 1024, last layer zero-init (step 0 = s2).
* Loss: pure slot-reconstruction MSE vs the receiver's native slot rows (relative to the per-slot centered variance),
  no KL. Every other slot map bit-identical to s2.
* Data: `fit_inputs(ctx, PAIR, "sup1k_s2_tok").docs` = pool:generic-mix-v4-qwen3.8, DocSet sha 87b9756f8d5244db
  (asserted equal to the s2 record's docs_sha): 200 train docs (fit) and 32 select docs (early stop + held-out NRMSE),
  32,768 tokens each, a seeded quarter of the rows each (train 1.64M rows, select 262k rows), position-0 sink row
  dropped (h0 = 1). No benchmark item or doc enters any fitted parameter.
* Code: `ReconMlpConfig.docs` ("bench" | "stage1") and `es_row_frac`, both KEY_NEUTRAL (old keys unchanged, asserted:
  s2 bde6c40991a72115, aout16 b55ef7cc8cb0a58b, s1 8c0caac26d6ecfb6, rmlp16 5f1feb304075e19b); recipe
  `[maps.sup1k_s2_tok_rmlp16g]`; `scripts/fixq_recon_mlp.py --docs stage1` (stage1_select, ROOT /root/kvt/fixq/r5g/rmlp,
  `--save-linear`, `write --linear`); pipeline `configs/pipelines/fixq-r5g-qwen-rmlp.toml`. Linear control recipe
  `sup1k_s2_tok_rlin16g` (recon_mlp hidden = 0: W = W0 + dW, ridge toward W0 on the same rows; key fa881dc32640683e).
  Tests `tests/maps/test_recon_mlp.py` + `tests/evals/test_oracle_native_keys.py`: 17/17 on the pod.

**Held fixed.** Base map s2 bde6c40991a72115 with frozen W0 and the other 480 slot maps untouched; MLP 2x4096 GELU,
zero-init down; AdamW lr 2e-4, batch 4096, warmup 100, epochs_max 8, eval_every 250, patience 3, max 45 min; capture
chunk 4096; reason4 gsminf@on (thinking on, budget_first 16384, no retry, seed 0, loop stop, no presence penalty), HF
engine, [speed] as R3 / R4; the same 60 screen-20 items; baseline = the existing s2 rows cf78246b4417fa90 (no re-run).

**Validity.**
* Doc set: `stage1_select()` asserts 200 / 32 docs and DocSet sha 87b9756f8d5244db == the s2 record's `docs_sha`; all
  docs 32,768 tokens; h0 = max(1, len(seq_prefix)) = 1. Doc ids saved in `/root/kvt/fixq/r5g/rmlp/items.json` (+ the
  map record's `recon_mlp.train_items` / `es_items`, `docs` = "generic-mix-v4-qwen3.8 stage-1 DocSet 87b9756f8d5244db").
* Capture smoke (`smoke --which 0`, gate prompt medium-16k-op08-03d55ae3aa75e0d8, ctx 9610): the capture path's s2
  NRMSE equals gate_s2.json's to max |d| 5.8e-6 (bar 2e-3): PASS.
* Write: digest reload OK; the 240 other slot maps (the map has 272: 32 attention + 240 DeltaNet / other) bit-identical
  to s2; the 32 W0 identical (MLP) / W0 + dW exact (linear).
* Eval build uses the MLP: the realized gate (`fixq_slot_gate.py --ref-check 1`, the eval's MappedPrefix path) shows
  the spliced attention-slot rows = an independent fp64 `x W0 + MLP(x)` of the map to max rel 6.4e-3 of max |ref|
  (max abs .32, bf16 apply of a 2-layer MLP); and realized NRMSE moves off s2's on every one of the 32 slots (table).
* 60 / 60 items generated and scored (2 shards on GPUs 0, 1, 22:56-23:16 UTC).

**Sink note.** Position-0 native rows (2 train docs per rank): |k_0| / mean |k_t| = .90-1.00 in every layer (no
outsized sink key); |v_0| / mean |v_t| = .63-2.47 (largest in L27-51, ~1.9-2.5x). Row 0 is dropped from fit and
select rows (h0 = 1), as planned.

**Fit (b300, GPU 0 = layers 3-31, GPU 1 = 35-63).** Capture: 7.6M tokens through both models, 13 min (4.5 s / doc),
train 1,638,400 rows, select 262,144 rows (caps 206 GB hot). MLP: 3,200 steps (the 8-epoch cap, ~114 s per group);
group 0 still improving at the cap in layers 3-23 (best step = 3200), group 1 best at steps 1250-3200. Linear
ridge refit (same rows, lambda on the select docs): ~80 s per group. MLP: 1.61 B params, 1.61 G MACs / token vs the
whole base map's 10.40 G (+15%).

**Per-layer NRMSE (uncentered / centered).** "select" = held-out on the 32 generic SELECT docs (a quarter of their
rows); "gate" = realized on the 6 long gsminf gate prompts (8-49k, non-screen) through the eval build path. e.5 level =
.5 x s2's realized NRMSE (R2's blend), the knee target.

| layer | slot | select s2 | select lin | select MLP | gate s2 | gate s1 | gate e.5 level (u) | gate rmlp16g |
|---|---|---|---|---|---|---|---|---|
| 3 | k | 0.375/0.523 | 0.370/0.516 | 0.312/0.435 | 0.432/0.705 | 0.430/0.702 | 0.216 | 0.403/0.658 |
| 3 | v | 0.556/0.625 | 0.534/0.600 | 0.470/0.527 | 0.657/0.779 | 0.645/0.764 | 0.329 | 0.621/0.735 |
| 7 | k | 0.397/0.552 | 0.355/0.494 | 0.310/0.430 | 0.457/0.740 | 0.422/0.683 | 0.229 | 0.398/0.643 |
| 7 | v | 0.533/0.567 | 0.505/0.538 | 0.451/0.480 | 0.624/0.738 | 0.600/0.710 | 0.312 | 0.581/0.688 |
| 11 | k | 0.425/0.554 | 0.410/0.534 | 0.367/0.479 | 0.485/0.731 | 0.475/0.716 | 0.243 | 0.460/0.694 |
| 11 | v | 0.558/0.588 | 0.543/0.572 | 0.498/0.524 | 0.675/0.774 | 0.667/0.765 | 0.338 | 0.652/0.748 |
| 15 | k | 0.539/0.639 | 0.505/0.599 | 0.462/0.547 | 0.617/0.823 | 0.595/0.793 | 0.309 | 0.583/0.777 |
| 15 | v | 0.653/0.677 | 0.615/0.637 | 0.566/0.586 | 0.799/0.902 | 0.760/0.858 | 0.399 | 0.736/0.832 |
| 19 | k | 0.553/0.668 | 0.466/0.562 | 0.433/0.523 | 0.635/0.844 | 0.574/0.763 | 0.318 | 0.567/0.754 |
| 19 | v | 0.628/0.650 | 0.599/0.620 | 0.560/0.580 | 0.744/0.818 | 0.711/0.782 | 0.372 | 0.703/0.772 |
| 23 | k | 0.557/0.652 | 0.510/0.597 | 0.478/0.559 | 0.655/0.851 | 0.627/0.815 | 0.328 | 0.626/0.813 |
| 23 | v | 0.692/0.713 | 0.677/0.697 | 0.641/0.660 | 0.820/0.904 | 0.807/0.890 | 0.410 | 0.802/0.884 |
| 27 | k | 0.522/0.605 | 0.485/0.563 | 0.467/0.541 | 0.669/0.837 | 0.652/0.816 | 0.335 | 0.652/0.816 |
| 27 | v | 0.603/0.647 | 0.582/0.625 | 0.562/0.603 | 0.739/0.854 | 0.720/0.834 | 0.369 | 0.725/0.839 |
| 31 | k | 0.553/0.627 | 0.515/0.584 | 0.497/0.564 | 0.733/0.888 | 0.714/0.864 | 0.366 | 0.706/0.855 |
| 31 | v | 0.676/0.708 | 0.657/0.688 | 0.635/0.666 | 0.802/0.901 | 0.785/0.881 | 0.401 | 0.781/0.876 |
| 35 | k | 0.562/0.635 | 0.528/0.597 | 0.511/0.578 | 0.764/0.910 | 0.742/0.884 | 0.382 | 0.734/0.874 |
| 35 | v | 0.699/0.726 | 0.681/0.707 | 0.660/0.685 | 0.822/0.904 | 0.810/0.891 | 0.411 | 0.804/0.884 |
| 39 | k | 0.571/0.652 | 0.543/0.621 | 0.526/0.601 | 0.794/0.936 | 0.774/0.912 | 0.397 | 0.767/0.904 |
| 39 | v | 0.727/0.758 | 0.708/0.739 | 0.683/0.713 | 0.868/0.966 | 0.851/0.947 | 0.434 | 0.836/0.931 |
| 43 | k | 0.561/0.644 | 0.537/0.616 | 0.521/0.598 | 0.789/0.922 | 0.774/0.905 | 0.394 | 0.760/0.889 |
| 43 | v | 0.676/0.721 | 0.657/0.700 | 0.637/0.679 | 0.826/0.935 | 0.814/0.921 | 0.413 | 0.799/0.904 |
| 47 | k | 0.571/0.665 | 0.557/0.649 | 0.533/0.621 | 0.802/0.946 | 0.793/0.936 | 0.401 | 0.774/0.913 |
| 47 | v | 0.761/0.793 | 0.738/0.769 | 0.706/0.736 | 0.903/0.983 | 0.888/0.966 | 0.452 | 0.872/0.949 |
| 51 | k | 0.534/0.631 | 0.520/0.615 | 0.497/0.588 | 0.805/0.933 | 0.799/0.925 | 0.402 | 0.777/0.900 |
| 51 | v | 0.628/0.653 | 0.619/0.644 | 0.583/0.606 | 0.853/0.919 | 0.850/0.917 | 0.426 | 0.820/0.884 |
| 55 | k | 0.506/0.612 | 0.498/0.603 | 0.476/0.575 | 0.798/0.935 | 0.795/0.931 | 0.399 | 0.771/0.903 |
| 55 | v | 0.596/0.631 | 0.586/0.621 | 0.541/0.574 | 0.831/0.883 | 0.828/0.880 | 0.416 | 0.787/0.836 |
| 59 | k | 0.484/0.578 | 0.475/0.567 | 0.456/0.545 | 0.795/0.921 | 0.792/0.917 | 0.398 | 0.763/0.884 |
| 59 | v | 0.496/0.605 | 0.489/0.597 | 0.459/0.560 | 0.736/0.843 | 0.734/0.841 | 0.368 | 0.699/0.801 |
| 63 | k | 0.486/0.572 | 0.473/0.556 | 0.455/0.534 | 0.804/0.919 | 0.798/0.912 | 0.402 | 0.776/0.887 |
| 63 | v | 0.300/0.655 | 0.281/0.615 | 0.269/0.589 | 0.435/0.938 | 0.424/0.915 | 0.218 | 0.414/0.892 |

Band means (uncentered / centered), K and V:

| band | select s2 | select lin | select MLP | gate s2 | gate s1 | gate rlin16g | gate rmlp16g | gate e.5 level |
|---|---|---|---|---|---|---|---|---|
| 3-27 K | .481 / .599 | .443 / .552 | .404 / .502 | .565 / .790 | .539 / .755 | .534 / .747 | .527 / .736 | .283 |
| 3-27 V | .603 / .638 | .579 / .613 | .535 / .566 | .723 / .824 | .702 / .800 | .693 / .790 | .689 / .785 | .362 |
| 31-55 K | .551 / .638 | .528 / .612 | .509 / .589 | .784 / .924 | .770 / .908 | .766 / .904 | .755 / .891 | .392 |
| 31-55 V | .681 / .713 | .664 / .695 | .635 / .665 | .844 / .927 | .832 / .915 | .826 / .908 | .814 / .895 | .422 |
| 59-63 K | .485 / .575 | .474 / .561 | .455 / .540 | .800 / .920 | .795 / .915 | .791 / .911 | .769 / .885 | .400 |
| 59-63 V | .398 / .630 | .385 / .606 | .364 / .574 | .586 / .890 | .579 / .878 | .576 / .873 | .557 / .846 | .293 |

* Generic held-out: the MLP cuts s2's error by 3-16% (K L3-27 -16%, K L31-55 -8%, V L31-55 -7%); the linear refit by
  2-8%. Nonlinearity buys about twice the linear refit's cut, but both are small.
* Realized on the long gsminf prompts: K L31-55 .784 -> .755 (-4%) with the MLP, -> .766 (-2%) with the linear refit;
  V .844 -> .814 / .826. The target was ~.40 (e.5);
  the MLP closes 7% of that gap. Realized error stays ~1.4x the generic held-out error (the R3 note: held-out docs
  understate eval-time error).
* s1 (the MSE-optimal linear stage-1 map) has LOWER realized NRMSE than s2 in every band and scored .000 on gsminf vs
  s2's .167; rmlp16g is lower than both. Realized slot NRMSE at this level does not order the arms on gsminf.

**Results (gsminf@on, HF engine, n = 60, 20 per bucket).** The linear control (step 8) ran because wall time after
step 7 was ~0.85 h (< 2.2 h): map `sup1k_s2_tok_rlin16g` (fa881dc32640683e, digest 33a5c906398509e3), result key
a6e50aec5a5af646, 23:11-23:34 UTC.

| arm (HF) | all | 0-16k | 16k-64k | 64k+ | at 16,384 | loop | cut | think-closed | median gen tok | finished-row acc |
|---|---|---|---|---|---|---|---|---|---|---|
| **rmlp16g** (0479b824aea359e0) | **.017 (1/60)** | .00 | .00 | .05 | 63% | 33% | 95% | 5% | 16,384 | .33 (3) |
| rlin16g (a6e50aec5a5af646) | .000 (0/60) | .00 | .00 | .00 | 52% | 43% | 95% | 7% | 16,384 | .00 (3) |
| s2 (cf78246b4417fa90) | .167 (10/60) | .15 | .20 | .15 | 55% | 28% | 83% | 17% | 16,384 | 1.00 (10) |
| e.5 (5a6bf6ecf485f40c) | .467 (28/60) | .70 | .30 | .40 | 52% | 2% | 53% | 48% | 16,384 | 1.00 (28) |
| source (de7445c717bb118f) | .600 (36/60) | .85 | .45 | .50 | 37% | 2% | 38% | 63% | 13,941 | .97 (37) |

At 16,384 by bucket: rmlp16g 70 / 60 / 60, rlin16g 35 / 60 / 60 (s2 55 / 60 / 50). Loop % by bucket: rmlp16g
25 / 40 / 35, rlin16g 60 / 35 / 35 (s2 30 / 20 / 35). Items vs s2: rmlp16g won 0 / lost 9; rlin16g won 0 / lost 10;
rmlp16g vs rlin16g won 1 / lost 0.

| paired diff (95% CI, 10k) | all (n = 60) | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| **rmlp16g - s2** | **-.150 [-.250, -.067]*** | -.150 [-.30, .00] | -.200 [-.40, -.05]* | -.100 [-.25, .00] |
| rlin16g - s2 | -.167 [-.267, -.083]* | -.150 [-.30, .00] | -.200 [-.40, -.05]* | -.150 [-.35, .00] |
| rmlp16g - rlin16g | +.017 [.000, +.050] n.s. | .000 | .000 | +.050 [.00, +.15] |
| rmlp16g - e.5 | -.450 [-.583, -.333]* | -.700* | -.300* | -.350* |
| rmlp16g - source | -.583 [-.717, -.450]* | -.850* | -.450* | -.450* |
| rlin16g - e.5 | -.467 [-.600, -.350]* | -.700* | -.300* | -.400* |
| rlin16g - source | -.600 [-.717, -.483]* | -.850* | -.450* | -.500* |

**Verdict: LOSS, not a WIN.** The generic recon MLP scores .017 vs s2 .167: -.150 [-.250, -.067], significant, won 0
/ lost 9. The generic linear refit loses the same way (.000, -.167*), and MLP vs linear is a tie (+.017 n.s.). In the
failed rows the receiver says it cannot read the context ("I can see it in the conversation UI, not my loop") and
re-reads or invents sentences, as s1 did.

**Steer reading: (c), with a sharper finding attached.**
* (c) holds as pre-registered: realized K NRMSE in L31-55 reaches only .755 (MLP) / .766 (linear) vs ~.79 for s2 and
  the ~.40 target. Generic held-out error falls 8% (MLP) / 4% (linear) there. A per-token readout of the canonical
  inputs, linear or nonlinear, trained on generic docs, does not get near the knee. Nonlinearity roughly doubles the
  linear refit's small cut, but neither is close.
* New: lowering slot MSE on top of s2 removes s2's eval gain. Both pure-MSE refits drop gsminf from .167 to about s1's
  level (.000), although their realized NRMSE is LOWER than s2's and s1's. The KL-trained stage 2 moved the attention
  slots away from the MSE optimum (s2's realized NRMSE is higher than s1's in every band) in a direction that gives
  the .167. A pure-MSE term pulls them back toward that optimum and undoes it. R1 (attn_out term: lower attention
  error, .067) is the same pattern. Consequence for R6 (linear x conv taps, generic): judged on held-out NRMSE alone,
  a pure-MSE refit can win NRMSE and still lose gsminf unless the error cut is large (toward e.5's ~.40) or stage 2
  (KL) runs on top of it.
* Data vs nonlinearity (with the killed in-domain run, footnote): on L35-63, in-domain rows cut s2's centered error
  by ~20% (s2 .84-.98 -> MLP .64-.76 on held-out gsminf prompts), generic rows by ~7% (.58-.79 -> .54-.74 on the select
  docs, and only ~4% realized on gsminf). The eval-domain error is mostly a data/distribution matter, not a capacity
  one; the in-domain route is closed by the generic rule.

**Caveats.** n = 60, one seed. Both MLP groups ran to the 8-epoch cap (held fixed); group 0 was still improving
(layers 3-23, best step = last), group 1 had plateaued. A quarter of the rows per doc. The e.5 level is the uniform
blend's error, not a fitted residual's.

**Footnote: the killed in-domain R5 (diagnostic only; violated the generic rule, never evaluated).** Same MLP and
script on 120 gsminf eval-split prompts (8-60k, non-screen, non-gate), 8 early-stop prompts: centered held-out NRMSE
L3-31 MLP .20-.43 vs in-domain linear refit .23-.49; L35-63 MLP .64-.76 vs linear .67-.79 (s2 on those prompts:
L3-31 .69-.90, L35-63 .84-.98 centered). Its caps (/root/kvt/fixq/r5/rmlp/cap, ~106 GB) were deleted at 22:29 UTC
before this round's capture (our own killed-run files).

**GPU / wall.** Capture 13 min on GPUs 0 + 1; smoke 3 min; train 4 min per GPU (MLP ~2 min + linear ~1.3 min + load);
write 5 min (CPU); gate 4 min x 2; evals 2 arms x 2 shards ~20 min each. ~1.6 GPU-h, ~1.15 h wall (22:29-23:35
UTC). GPUs 0, 1 free at the end; no fixq process left.

**Artifacts (b300, hot only; not pushed to /workspace).**
* Maps `/root/kvt/maps/qwen3.5-4b__qwen3.8-27b/94d79659e7b4bb9b/` (rmlp16g, digest 63f9edbd0bdc0221, 45 GB) and
  `fa881dc32640683e/` (rlin16g, digest 33a5c906398509e3), records carry doc ids, NRMSE curves, MACs.
* Rows + scores `/root/kvt/results/gsminf@on/mapped/qwen3.5-4b__qwen3.8-27b/{0479b824aea359e0,a6e50aec5a5af646}.shard{0,1}.jsonl`
  + `.scores/gsminf@v1.jsonl`; score copies under `/root/kvt-fixq-durable/results/...`.
* `/root/kvt/fixq/r5g/`: `analysis.txt`, `nrmse_table.md`, `gate_rmlp16g.json`, `gate_rlin16g.json`, `rmlp/items.json`
  (the 200 / 32 doc ids + DocSet sha), `rmlp/train_g{0,1}.json` (curves, s2 / MLP / linear held-out NRMSE per slot),
  `rmlp/mlp_g{0,1}.pt`, `rmlp/lin_g{0,1}.pt` (ridge dW), `rmlp/sink_rank{0,1}.json`, launch scripts (run, chain,
  chain2, eval, gate, score, table). Captures `rmlp/cap/` (206 GB, recomputable in 13 min): safe to delete for disk.
* Logs `/root/kvt/logs/fixq_r5g_*.log`.

## Round 6: a GENERIC-calibrated centered per-head key de-shrink on the s2 map (no retraining)

**Hypothesis (steer 23:45, MAP_LESSONS P15).** s2's attention keys are spread-shrunk in their token-specific
(centered) part. Restoring the native centered spread per (layer, kv head), without moving the mean (so mapped-context
logits are not raised against the unscaled native head rows, which is how tau failed in R4), sharpens retrieval among
mapped positions enough to lift gsminf. Competing prediction (R3 / R4: ranking is wrong, top-32 overlap .21; stage 2's
KL already sits at its gain optimum; P14): any post-hoc key de-shrink ties or hurts.

**Knob (one).** On the k slot of the 16 Qwen3.8-27B full-attention layers (3, 7, ..., 63), per (layer l, kv head h):
`y' = m_hat + gamma_lh (y_hat - m_hat)`, `gamma_lh = sqrt(E|k_nat - mu_nat|^2 / E|y_hat - m_hat|^2)` clipped to
[1, 4] (= reldepth_ridge K_GAIN_CLIP). y_hat = s2's mapped k (fp32 apply), m_hat its per-head mean. Folded into the map
(W[:, head h] *= gamma; y_mean[head h] = gamma * y_mean_old + (1 - gamma) m_hat_h, y_mean_old = 0): zero inference
cost, receiver unchanged. V, every DeltaNet slot and the other slot maps are bit-identical to s2. Map
`sup1k_s2_tok_kcg16`.
* GENERIC: gamma, m_hat, mu_nat come only from the R5g captures of the canonical stage-1 DocSet 87b9756f8d5244db
  (200 train docs, a seeded quarter of rows, sink row dropped); the 32 select docs are used only for the report. No
  eval-benchmark data enters any parameter.
* Held fixed: s2's W direction and every other slot map; V; reason4 gsminf@on protocol (thinking on, budget_first
  16384, no retry, seed 0, loop stop, no presence penalty); HF continuous engine with [speed] as in R3-R5; the same 60
  screen-20 items; 2 shards on GPUs 0, 1. Control: the existing s2 rows cf78246b4417fa90 (.167), no re-run.

**Pre-registered readings (written before any number).**
* WIN (kcg16 - s2 >= +.10, CI lower bound > 0): the centered temperature is a real, free lever on Qwen. Next: fold it
  into stage 2 (gain trained jointly, or partial Recolor S^alpha + KL).
* TIE (CI spans 0): de-shrink alone is not the lever; next is partial Recolor + stage-2 KL.
* LOSS (CI upper bound < 0): P15's temperature fix is falsified post hoc for Qwen; any de-shrink must be learned jointly
  with KL.
* If the spread diagnostic shows every gamma in [1, 1.03] after the clip, the arm equals s2: report and do not evaluate.

**Code (branch fixmaps-qwen).** `Stage2Config.slot_gain: SlotGainConfig | None` (KEY_NEUTRAL: keyed only when set;
layers "attn", slot "k", rule "centered_spread", clip (1, 4), docs "stage1", row_frac .25, seed 1); recipe
`[maps.sup1k_s2_tok_kcg16]` (run key e20cd37ce399931a, digest a922c0777510964e); `scripts/fixq_kgain.py` (stats + write);
`scripts/fixq_kcg_smoke.py`; `scripts/fixq_slot_gate.py` now adds y_mean to its fp64 reference and reports the realized
centered spread ratio; pipeline `configs/pipelines/fixq-r6-qwen-kcg16.toml`. Tests 18/18 on the pod
(`tests/maps/test_recon_mlp.py` + `tests/evals/test_oracle_native_keys.py`); old keys unchanged (s2 bde6c40991a72115,
aout16 b55ef7cc8cb0a58b, s1 8c0caac26d6ecfb6, rmlp16 5f1feb304075e19b, rmlp16g 94d79659e7b4bb9b, rlin16g
fa881dc32640683e, eval arm s2 cf78246b4417fa90 and the oracle arms).

### Step 1: spread diagnostic and calibration (GENERIC docs, fp32)

Pooled per-head statistics; "centered" = minus the per-head mean vector over the rows. Centered RMS ratio =
|y - m| / |n - mu| (mapped over native); centered cos = pooled sum <y - m, n - mu> / (|y - m| |n - mu|); NRMSE =
|y - n| / |n|, centered NRMSE = |y - n| / |n - mu|. Train = 200 docs, 1.64M rows; select = 32 docs, 262k rows.
gain_var = sqrt(Syy / (Syy - SSE)) (uncentered) and its centered form, i.e. 1 / sqrt(1 - NRMSE^2), as a side column.


#### gamma table (train, k): per layer min/median/max; raw before clip; variance-formula gains (s2, train)
| layer | gamma min / med / max | clipped at 1 | gain_var (uncentered) med | gain_var_c (centered) med | train rms_c med |
|---|---|---|---|---|---|
| 3 | 1.114 / 1.145 / 1.161 | 0 | 1.066 | 1.158 | 0.873 |
| 7 | 1.118 / 1.134 / 1.137 | 0 | 1.084 | 1.193 | 0.882 |
| 11 | 1.144 / 1.163 / 1.177 | 0 | 1.107 | 1.186 | 0.860 |
| 15 | 1.195 / 1.218 / 1.241 | 0 | 1.164 | 1.281 | 0.821 |
| 19 | 1.144 / 1.182 / 1.218 | 0 | 1.179 | 1.323 | 0.846 |
| 23 | 1.203 / 1.216 / 1.242 | 0 | 1.192 | 1.300 | 0.822 |
| 27 | 1.181 / 1.197 / 1.201 | 0 | 1.170 | 1.260 | 0.835 |
| 31 | 1.193 / 1.214 / 1.241 | 0 | 1.199 | 1.278 | 0.824 |
| 35 | 1.206 / 1.233 / 1.250 | 0 | 1.211 | 1.297 | 0.811 |
| 39 | 1.242 / 1.256 / 1.288 | 0 | 1.218 | 1.319 | 0.796 |
| 43 | 1.183 / 1.271 / 1.312 | 0 | 1.212 | 1.328 | 0.787 |
| 47 | 1.251 / 1.290 / 1.368 | 0 | 1.209 | 1.326 | 0.775 |
| 51 | 1.227 / 1.242 / 1.306 | 0 | 1.171 | 1.277 | 0.805 |
| 55 | 1.220 / 1.247 / 1.261 | 0 | 1.156 | 1.271 | 0.802 |
| 59 | 1.204 / 1.208 / 1.214 | 0 | 1.143 | 1.229 | 0.828 |
| 63 | 1.187 / 1.192 / 1.209 | 0 | 1.143 | 1.214 | 0.839 |
all 64 heads: gamma min 1.114 med 1.210 max 1.368; clipped at 1: 0; at 4: 0
band 3-27: gamma p10/50/90 1.134/1.181/1.220; gain_var 1.067/1.159/1.206; gain_var_c 1.161/1.257/1.322
band 31-55: gamma p10/50/90 1.206/1.246/1.306; gain_var 1.160/1.198/1.235; gain_var_c 1.255/1.297/1.347
band 59-63: gamma p10/50/90 1.189/1.206/1.210; gain_var 1.137/1.143/1.155; gain_var_c 1.208/1.226/1.239

#### select-doc spread diagnostic, slot k (32 generic select docs, 262k rows); per band p10/p50/p90 over heads
| band | map | centered RMS ratio | centered cos | uncentered cos | NRMSE | centered NRMSE |
|---|---|---|---|---|---|---|
| 3-27 | s1 | 0.807/0.839/0.876 | 0.795/0.828/0.862 | 0.853/0.888/0.940 | 0.456 | 0.565 |
| 3-27 | s2 | 0.815/0.845/0.880 | 0.792/0.825/0.861 | 0.827/0.860/0.931 | 0.493 | 0.611 |
| 3-27 | rlin16g | 0.804/0.836/0.874 | 0.798/0.831/0.865 | 0.855/0.890/0.941 | 0.452 | 0.560 |
| 3-27 | rmlp16g | 0.861/0.880/0.925 | 0.832/0.853/0.901 | 0.875/0.909/0.955 | 0.416 | 0.516 |
| 3-27 | kcg | 0.993/0.996/0.999 | 0.792/0.825/0.861 | 0.832/0.860/0.929 | 0.513 | 0.635 |
| 31-55 | s1 | 0.761/0.796/0.822 | 0.755/0.788/0.816 | 0.822/0.847/0.872 | 0.532 | 0.617 |
| 31-55 | s2 | 0.765/0.803/0.829 | 0.753/0.785/0.814 | 0.813/0.837/0.863 | 0.551 | 0.639 |
| 31-55 | rlin16g | 0.757/0.793/0.819 | 0.758/0.792/0.819 | 0.825/0.849/0.874 | 0.529 | 0.613 |
| 31-55 | rmlp16g | 0.809/0.838/0.858 | 0.781/0.809/0.833 | 0.839/0.860/0.885 | 0.509 | 0.590 |
| 31-55 | kcg | 0.997/0.999/1.001 | 0.753/0.785/0.814 | 0.813/0.837/0.860 | 0.582 | 0.674 |
| 59-63 | s1 | 0.820/0.826/0.838 | 0.817/0.824/0.834 | 0.872/0.879/0.885 | 0.477 | 0.565 |
| 59-63 | s2 | 0.825/0.828/0.840 | 0.816/0.823/0.833 | 0.867/0.877/0.881 | 0.485 | 0.575 |
| 59-63 | rlin16g | 0.818/0.823/0.836 | 0.820/0.826/0.836 | 0.874/0.881/0.887 | 0.474 | 0.561 |
| 59-63 | rmlp16g | 0.857/0.860/0.873 | 0.836/0.841/0.850 | 0.884/0.891/0.896 | 0.455 | 0.540 |
| 59-63 | kcg | 0.998/0.999/1.000 | 0.816/0.823/0.833 | 0.866/0.875/0.880 | 0.507 | 0.601 |

#### select-doc spread diagnostic, slot v (32 generic select docs, 262k rows); per band p10/p50/p90 over heads
| band | map | centered RMS ratio | centered cos | uncentered cos | NRMSE | centered NRMSE |
|---|---|---|---|---|---|---|
| 3-27 | s1 | 0.745/0.790/0.866 | 0.721/0.773/0.854 | 0.735/0.796/0.872 | 0.599 | 0.632 |
| 3-27 | s2 | 0.746/0.791/0.866 | 0.720/0.772/0.854 | 0.715/0.784/0.865 | 0.617 | 0.651 |
| 3-27 | rlin16g | 0.741/0.786/0.863 | 0.727/0.777/0.857 | 0.741/0.801/0.874 | 0.594 | 0.627 |
| 3-27 | rmlp16g | 0.800/0.866/0.920 | 0.759/0.816/0.887 | 0.770/0.837/0.903 | 0.556 | 0.586 |
| 31-55 | s1 | 0.623/0.730/0.796 | 0.602/0.719/0.789 | 0.627/0.739/0.818 | 0.652 | 0.684 |
| 31-55 | s2 | 0.625/0.732/0.796 | 0.601/0.718/0.788 | 0.616/0.728/0.814 | 0.662 | 0.695 |
| 31-55 | rlin16g | 0.616/0.726/0.793 | 0.609/0.724/0.792 | 0.634/0.743/0.821 | 0.647 | 0.679 |
| 31-55 | rmlp16g | 0.681/0.786/0.855 | 0.635/0.752/0.822 | 0.662/0.766/0.841 | 0.615 | 0.645 |
| 59-63 | s1 | 0.749/0.812/0.831 | 0.736/0.806/0.824 | 0.852/0.912/0.966 | 0.347 | 0.610 |
| 59-63 | s2 | 0.749/0.812/0.831 | 0.736/0.805/0.824 | 0.850/0.908/0.962 | 0.358 | 0.630 |
| 59-63 | rlin16g | 0.745/0.809/0.828 | 0.741/0.809/0.827 | 0.855/0.914/0.967 | 0.344 | 0.606 |
| 59-63 | rmlp16g | 0.810/0.857/0.875 | 0.771/0.833/0.850 | 0.872/0.925/0.969 | 0.326 | 0.574 |

Readings of the diagnostic:
* Every gamma is in [1.114, 1.368] (median 1.210; L31-55 median 1.246); none clips at 1 or 4, so the arm is not s2 and
  goes to eval. The centered gain is close to the centered variance-formula gain (L31-55 1.297) and above the
  uncentered one (1.198), i.e. in R4's tau 1.25 range, but about the mean instead of the origin.
* The calibration transfers to held-out generic docs: kcg's select-doc centered RMS ratio is .993-1.001 in every band
  (s2 .80-.85 in K). As built, the gain leaves centered cos unchanged and raises NRMSE (K L31-55 .551 -> .582,
  centered .639 -> .674), which is the expected cost of de-shrinking an MSE-shrunk map.
* For every map the centered RMS ratio is close to its centered cos (K L31-55 s2 .803 vs .785; V .732 vs .718). This is
  the signature of least-squares shrinkage (a regression's spread ratio equals its correlation): the spread deficit
  comes with the fit, and stage 2 does not deepen it.
* P15's predictions: s1 < s2 in spread holds only trivially (K L31-55 .796 vs .803; L3-27 .839 vs .845, under 1%).
  rmlp16g < s2 is FALSE: the generic MLP has more spread than s2 (K L31-55 .838, V .786 vs .732) and better centered
  cos (.809 vs .785), yet scored .017. So in R5g, low spread is not what separates s2 (.167) from the refits.

### Steps 3-4: map write and GPU smoke

* Written map `sup1k_s2_tok_kcg16`, run key e20cd37ce399931a, digest a922c0777510964e (39 GB, hot on b300). 256 other
  slot maps are bit-identical to s2; 16 k slots are gained. On select rows the written map reproduces
  m_hat + gamma (y_hat - m_hat) to 8.8e-6 relative (fp32 apply) and 7.4e-3 (bf16 apply, the eval dtype).
* Built-cache smoke (2 screen items, ctx 8166 / 8208, HF one-shot prefix build): head keys bit-identical to s2. On
  mapped rows |k_kcg - gamma k_s2| equals |1 - gamma| |m_hat| (RoPE keeps norms) to .08-.084 at key-row norms up to 34,
  i.e. about one bf16 ULP. V and all 16 DeltaNet tensors are bit-identical. PASS.
* Realized on the 6 long gsminf gate prompts (eval-split, NOT screen items; diagnostic only, never selection):
  K L31-55 NRMSE .823 (centered .970) vs s2 .784; realized centered spread ratio K .864 in L31-55 (.960 in L3-27,
  .887 in L59-63). So the generic-calibrated gain brings generic docs to 1.00 but long gsminf prompts only to about .86.
  The gate's fp64 reference check (now with y_mean) passes at 6.2e-3 relative.

### Step 5-6: gsminf@on, 60 screen-20 items, HF engine (eval key ed9f40c5d1adb581)

| arm | all | 0-16k | 16k-64k | 64k+ | at 16,384 % | loop % | cut % | think closed % | median gen tok | acc finished |
|---|---|---|---|---|---|---|---|---|---|---|
| kcg16 (ed9f40c5d1adb581) | .050 (3/60) | .15 | .00 | .00 | 52 | 40 | 92 | 8 | 16384 | .60 (5) |
| s2 (cf78246b4417fa90) | .167 (10/60) | .15 | .20 | .15 | 55 | 28 | 83 | 17 | 16384 | 1.00 (10) |
| tau1.25 (e8335e08182f327d) | .033 (2/60) | .00 | .00 | .10 | 67 | 30 | 97 | 5 | 16384 | 1.00 (2) |
| e.5 (5a6bf6ecf485f40c) | .467 (28/60) | .70 | .30 | .40 | 52 | 2 | 53 | 48 | 16384 | 1.00 (28) |
| source (de7445c717bb118f) | .600 (36/60) | .85 | .45 | .50 | 37 | 2 | 38 | 63 | 13941 | .97 (37) |

Paired 95% bootstrap over items (10k):

| contrast | all | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| kcg16 - s2 | -.117 [-.233, .000] n.s. | .000 [-.25, +.25] | -.200 [-.40, -.05]* | -.150 [-.35, .00] |
| kcg16 - tau1.25 | +.017 [-.050, +.083] | +.150 [.00, +.30] | .000 | -.100 [-.25, .00] |
| kcg16 - e.5 | -.417 [-.533, -.300]* | -.55* | -.30* | -.40* |
| kcg16 - source | -.550 [-.667, -.433]* | -.70* | -.45* | -.50* |

* Items vs s2: won 3, lost 10. vs tau1.25: won 3, lost 2. vs norm_c (R3, also .050): won 3, lost 3.
* Rows at 16,384 by bucket: kcg16 40 / 40 / 75 vs s2 55 / 60 / 50. Loop stops by bucket: kcg16 45 / 55 / 20 vs s2
  30 / 20 / 35. Loops rise overall (28% -> 40%), and two of the five finished rows are wrong.

**Verdict: TIE by the pre-registered rule, at the edge of a LOSS; not a WIN.** kcg16 .050 vs s2 .167: -.117
[-.233, .000]; the upper bound touches 0, so it is not significant, but the point estimate is negative, 16k-64k alone is
a significant loss, and items run 3 won / 10 lost. The centered gain lands where every other de-shrink landed: norm_c
.050, tau1.25 .033, tau1.5 .000, kcg16 .050. Keeping the mean fixed did not rescue it (kcg16 - tau1.25 +.017 n.s.).
* Reading: per the pre-registered TIE branch, de-shrink alone is not the lever; the next step is the steer's item 2
  (partial Recolor + stage-2 KL). Taken together with R3 / R4, the post-hoc evidence also leans to the LOSS reading:
  sharpening s2's keys, centered or not, does not help retrieval because the ranking is wrong (top-32 overlap .21), and
  any de-shrink would have to be learned jointly with KL.
* Spread is not the discriminating property (step 1): rmlp16g has more spread and better centered cos than s2 on generic
  docs yet scored .017, and kcg16 restores full generic spread yet scores .050.
* Proxy note: realized NRMSE rose (.784 -> .823 K L31-55), so here the proxy and the eval agree in direction; this
  says nothing new about the proxy, since R5g showed NRMSE and gsminf disagree.

Cost: zero inference MACs (folded into W / y_mean). Compute ~0.8 GPU-h (stats 2 x 7 min, write 5 min, smoke 6 min,
eval 14 + 17 min, gate 3 min); wall 23:43-00:19 UTC. Caveats: n = 60, one seed, K only (as planned), gains calibrated
on a quarter of the generic train rows. GPUs 0, 1 are free and no fixq process is left.

## Round 7: band oracle on the s2 base (eval time only, no fit)

**Question.** Which of the 16 full-attention layers' k / v errors cost retrieval? Native k AND v on one half of the
attention layers, the other half and every DeltaNet slot mapped (s2). Arm A = layers 3-31 (shallow: 3, 7, ..., 31),
arm B = layers 35-63 (deep: 35, 39, ..., 63). Diagnostic only: nothing fitted, no eval item used for any choice.

**Held fixed.** Map sup1k_s2_tok (run key bde6c40991a72115, hot on b300); gsminf@on (thinking on, budget_first 16384,
no retry, seed 0, loop stop); HF engine; the same 60 screen-20 items; the source_chunk streamed oracle build (chunk
8192) used by every earlier oracle arm; native head; bf16 map. The only change between A and B is the layer set.

**Code (fixmaps-qwen c3df0b39, d025bee2).** `JobConfig.oracle_layers` (needs `oracle_native`, layers >= 0, no
duplicates) -> `ArmId.native_layers` (sorted, non-empty, keyed only when set: `arm_fields` adds `native_layers`) ->
label `map:sup1k_s2_tok+natkv@L3_7_11_15_19_23_27_31`; threaded through `kvt/evals/arms.py` (`MappedPrefix.layers`),
`kvt/pipeline/dag.py` / `steps.py` (args), `kvt/maps/bridge.py` (`mapped_prefix(layers=)` refuses layers that hold
none of the native slots; `_put_native` skips the other layers). Pipelines `fixq-r7-qwen-natkv-l3_31.toml`,
`fixq-r7-qwen-natkv-l35_63.toml`; smoke `scripts/fixq_band_smoke.py`.

**Validity checks (all hold).**
* Keys: `tests/evals/test_oracle_native_keys.py` 13 / 13 pass on the pod (new test: unset keeps s2 cf78246b4417fa90 and
  e.5 5a6bf6ecf485f40c; the bands get their own keys and labels; unsorted / empty / negative layers, layers without
  native slots and duplicate `oracle_layers` are refused; `_put_native` splices only the listed layer). Plan: fit and
  the s2 eval / score done; only the band arms pending: **A 1fa44d0ace3ec4b8**, **B af2ff4dbe9a5fe26**.
* GPU smoke (GPU 0, the 2 shortest screen items, ctx 8.2k, 64-token continuation as in R2): on every spliced range the
  band layers equal the native rows bit-exactly and the other 8 attention layers equal the mapped rows bit-exactly
  (A: native 3-31, mapped 35-63; B the reverse; all-16 control: native everywhere). Next-token KL vs native prefill:

  | item (ctx) | KL s2 | KL A (3-31) | KL B (35-63) | KL all 16 (natkv on s2) | top-1 s2 / A / B / all |
  |---|---|---|---|---|---|
  | hard-16k-op06-ecb9 (8,166) | .374 | .236 | .376 | .244 | .80 / .86 / .77 / .78 |
  | hard-16k-op07-8353 (8,208) | .644 | .372 | .335 | .205 | .70 / .80 / .72 / .75 |

  The all-16 KLs reproduce R2's e = 0 values (.244 / .205). Short-continuation KL favours A, the opposite of gsminf
  below: KL is again a poor retrieval proxy.
* 60 / 60 items scored for both arms. 2 shards per arm on GPUs 0 / 1 (`scripts/fixq_eval_shard.py`), A first.

**Results: gsminf@on, 60 items (20 per bucket).**

| arm | all | 0-16k | 16k-64k | 64k+ | at 16,384 % | loop % | cut % | think closed % | median gen tok | acc of finished rows |
|---|---|---|---|---|---|---|---|---|---|---|
| canonical s2 (cf78246b4417fa90) | .167 (10/60) | .15 | .20 | .15 | 55 | 28 | 83 | 17 | 16,384 | 1.00 (10) |
| **A: s2 + natkv L3-31 (1fa44d0ace3ec4b8)** | **.233 (14/60)** | .15 | .35 | .20 | 42 | 20 | 62 | 38 | 12,800 | .61 (23) |
| **B: s2 + natkv L35-63 (af2ff4dbe9a5fe26)** | **.633 (38/60)** | .85 | .65 | .40 | 33 | 3 | 37 | 63 | 6,531 | 1.00 (38) |
| s2 + natkv@e0.5, all 16 (5a6bf6ecf485f40c) | .467 (28/60) | .70 | .30 | .40 | 52 | 2 | 53 | 48 | 16,384 | 1.00 (28) |
| s1 + natkv, all 16 (5466acbe3e36d7f6; s1 base, unpaired here) | .617 (37/60) | .90 | .55 | .40 | 38 | 0 | 38 | 62 | 13,998 | 1.00 (37) |
| source qwen3.5-4b (de7445c717bb118f) | .600 (36/60) | .85 | .45 | .50 | 37 | 2 | 38 | 63 | 13,941 | .97 (37) |

At 16,384 by bucket: A 65 / 20 / 40, B 10 / 35 / 55 (s2 55 / 60 / 50). Loop % by bucket: A 15 / 30 / 15, B 5 / 0 / 5
(s2 30 / 20 / 35).

| paired diff (95% CI, 10k) | all (n=60) | 0-16k | 16k-64k | 64k+ | won / lost |
|---|---|---|---|---|---|
| **A - s2** | +.067 [-.083, +.200] n.s. | .000 [-.25, +.25] | +.150 [-.10, +.40] | +.050 [-.20, +.30] | 12 / 8 |
| **B - s2** | **+.467 [+.333, +.600]*** | +.700 [+.50, +.90]* | +.450 [+.25, +.65]* | +.250 [+.10, +.45]* | 28 / 0 |
| e.5 - s2 (R2) | +.300 [+.167, +.433]* | +.550* | +.100 [-.15, +.35] | +.250* | 21 / 3 |
| B - A | +.400 [+.250, +.550]* | +.700* | +.300 [.00, +.60] | +.200 [.00, +.45] | 28 / 4 |
| A - e.5 | -.233 [-.383, -.083]* | -.550* | +.050 [-.25, +.35] | -.200 [-.45, .00] | 6 / 20 |
| B - e.5 | +.167 [+.050, +.283]* | +.150 [-.05, +.35] | +.350 [+.10, +.60]* | .000 [-.15, +.15] | 13 / 3 |
| A - source | -.367 [-.500, -.233]* | -.700* | -.100 [-.30, +.10] | -.300 [-.55, -.05]* | |
| B - source | +.033 [-.100, +.167] n.s. | .000 [-.20, +.20] | +.200 [-.10, +.50] | -.100 [-.30, +.10] | |

**Readings (numbers only; calls are the user's).**
* The deep half carries the gap. Native k / v on layers 35-63 alone (B) lifts s2 from .167 to .633 (+.467*, 28 won /
  0 lost), above the all-16-layer e = .5 blend (+.167*) and level with the source (+.033 n.s.); loops 28% -> 3%,
  every finished row correct, median generation 6,531 tokens (shorter than the source's 13,941).
* The shallow half alone does not (A: +.067 n.s. vs s2, 12 won / 8 lost). It cuts loops (28% -> 20%) and cap rows
  (55% -> 42%) but adds confidently wrong answers: 9 of A's 23 finished rows are wrong (s2 0 of 10), all short
  (1.2k-5.7k tokens), 8 of 9 in the 16k+ buckets. So with native shallow layers and mapped deep layers the model stops
  thinking sooner but retrieves the wrong values.
* B (8 native deep layers on the s2 base) is numerically above all-16 natkv on the s1 base (.633 vs .617, different
  base, not paired). The all-16 natkv arm on the s2 base was not run.
* Short-continuation KL ranked A at or above B on both smoke items, so it does not predict this split either.

**Cost.** Smoke 00:36-00:39 UTC (GPU 0); A 00:39-00:54 and B 00:54-01:09 on GPUs 0 + 1 (~1.05 GPU-h total). Rows
hot only on b300 (`/root/kvt/results/gsminf@on/mapped/qwen3.5-4b__qwen3.8-27b/{1fa44d0ace3ec4b8,af2ff4dbe9a5fe26}.
shard{0,1}.jsonl` + `.scores/`), not pushed to /workspace; analysis `/root/kvt/fixq/r7/analysis.txt`, smoke
`/root/kvt/fixq/r7/smoke.json`. Caveats: n = 60, one seed. Each band is a whole half (8 layers), so this does not
localize further inside 35-63. GPUs 0, 1 left free; no fixq process left.

## Round 8 (R6n analogue): rmlp16g with per-(layer, slot) gains to the native RMS, dev + confirm (evaluation only)

**Arm `rmlp16g-n`.** Map `sup1k_s2_tok_rmlp16g_n` (run key 7b0bdc19a24cf3d2, digest 1816d94a30dd7322, 45 GB, hot on b300).
* Base: rmlp16g (94d79659e7b4bb9b). On the k and v slot maps of the 16 attention layers (3, 7, ..., 63), it adds a gain
  g_ls = RMS(native) / RMS(rmlp16g output), pooled over heads and rows. No constant.
* The gains come only from the 32 generic select docs of the canonical stage-1 DocSet: generic-mix-v4-qwen3.8, sha
  87b9756f8d5244db, 1,048,544 rows (every row except the sink row), recaptured on GPUs 2 and 3. These are the same docs
  rmlp16g used for early stopping. No eval item enters any gain.
* The gain is folded map-side: W *= g and MLP down *= g, so the slot output is exactly g * rmlp16g's (fp32 check max rel
  9.6e-7). The receiver is unchanged. 240 other slot maps are bit-identical to rmlp16g. No inference cost.
* Fold check on 2 select docs (65k rows): the new map's RMS / native RMS is .967-1.011 over all 32 slots.
* One knob vs rmlp16g: the gains. The Gemma analogue is R6n (fixmaps-gemma R9).
* Code: `SlotGainConfig` rule "rms_native", slot "kv", docs "stage1_select". These are key-neutral: the kcg16 key
  e20cd37ce399931a and older keys are unchanged (tests 6/6 on the pod). Also recipe `sup1k_s2_tok_rmlp16g_n`,
  `scripts/fixq_rmlp_gains.py` (stats / gains / write) and pipeline `configs/pipelines/fixq-r8-qwen-rmlp16g-n.toml`
  (screen_n 40, so 120 items = dev + confirm, checked equal to the two id lists).

**Gains (32 generic select docs).** g = RMS(native) / RMS(map). The centered gains (about the per-channel row mean) are
reported only; they were not used. The s2 columns are a diagnostic only.

| layer | g_k rmlp16g | g_v rmlp16g | g_k s2 (diag) | g_v s2 (diag) | centered g_k rmlp16g | centered g_v rmlp16g |
|---|---|---|---|---|---|---|
| 3 | 1.036 | 1.079 | 1.067 | 1.143 | 1.079 | 1.104 |
| 7 | 1.038 | 1.081 | 1.034 | 1.142 | 1.080 | 1.093 |
| 11 | 1.056 | 1.105 | 1.075 | 1.180 | 1.103 | 1.120 |
| 15 | 1.098 | 1.150 | 1.098 | 1.225 | 1.148 | 1.165 |
| 19 | 1.087 | 1.154 | 1.050 | 1.214 | 1.135 | 1.169 |
| 23 | 1.107 | 1.220 | 1.088 | 1.319 | 1.161 | 1.239 |
| 27 | 1.107 | 1.167 | 1.094 | 1.211 | 1.157 | 1.201 |
| 31 | 1.127 | 1.242 | 1.101 | 1.300 | 1.175 | 1.276 |
| 35 | 1.137 | 1.274 | 1.106 | 1.332 | 1.187 | 1.306 |
| 39 | 1.145 | 1.301 | 1.123 | 1.374 | 1.207 | 1.343 |
| 43 | 1.145 | 1.248 | 1.134 | 1.308 | 1.212 | 1.300 |
| 47 | 1.149 | 1.323 | 1.165 | 1.434 | 1.227 | 1.369 |
| 51 | 1.126 | 1.184 | 1.130 | 1.262 | 1.195 | 1.205 |
| 55 | 1.112 | 1.149 | 1.132 | 1.223 | 1.181 | 1.172 |
| 59 | 1.107 | 1.102 | 1.114 | 1.141 | 1.165 | 1.164 |
| 63 | 1.102 | 1.033 | 1.108 | 1.053 | 1.153 | 1.198 |

By band, the plain RMS ratio map / native on the select docs:

| band | k s2 | k rmlp16g | v s2 | v rmlp16g |
|---|---|---|---|---|
| 3-27 | .932 | .928 | .823 | .870 |
| 31-55 | .887 | .882 | .774 | .822 |
| 59-63 | .900 | .906 | .932 | .954 |

* No gain is clipped; all lie in 1.03-1.32.
* In plain RMS, rmlp16g's keys are about as short as s2's (within 1%). Its values are 2-5% longer than s2's.
* The centered ratio is higher for rmlp16g, as in R6. For k in L31-55 it is .835 vs s2's .799.

**Rows.**
* rmlp16g-n: 63cd7f8923d4f79f, 120 items. HF fast path on B300 GPUs 2 and 3, 2 shards, 03:57-04:23 UTC.
* Settings: gsminf@on, thinking on, budget_first 16384, no retry, seed 0, loop stop.
* Baselines (reused, same items):
  * s2 cf78246b4417fa90 (HF, B300, 151 rows covering dev and confirm).
  * rmlp16g 0479b824aea359e0 (HF, B300, dev only).
  * source Qwen3.5-4B de7445c717bb118f (HF, B300).
  * receiver Qwen3.8-27B native 828c79332a5b425d and no-context 382cd5445939c9f0 (both OpenRouter / DeepInfra bf16).
* Paired 95% bootstrap over items, 10k resamples. * = the CI excludes 0. won / lost = items the first arm gets right
  and the second wrong, and vice versa. cap % = hit 16,384 without a loop stop. Analyzer output:
  /root/kvt/fixq/r8/analyze_{dev,confirm}.txt.

| set | rmlp16g-n | s2 | rmlp16g | source (HF) | receiver (OR) | no-context (OR) |
|---|---|---|---|---|---|---|
| dev | .117 (7/60) | .167 (10/60) | .017 (1/60) | .600 | .900 | .000 |
| **confirm** | **.183 (11/60)** | .117 (7/60) | - | .617 | .967 | .000 |
| dev + confirm | .150 (18/120) | .142 (17/120) | - | | | |

| contrast | dev | confirm |
|---|---|---|
| rmlp16g-n - s2 | -.050 [-.183, +.083], 6 / 9 | **+.067 [-.050, +.183], 9 / 5** |
| rmlp16g-n - rmlp16g | +.100 [+.017, +.183]*, 7 / 1 | - |
| rmlp16g-n - source | -.483 [-.617, -.333]*, 2 / 31 | -.433 [-.583, -.283]*, 3 / 29 |
| rmlp16g - s2 (R5g) | -.150 [-.250, -.067]*, 0 / 9 | - |

On dev + confirm pooled, rmlp16g-n - s2 is +.008 [-.083, +.100], 15 / 14.

Results by bucket (0-16k / 16k-64k / 64k+):
* rmlp16g-n - s2 on confirm: -.100 / **+.300 [+.100, +.500]*** (6 / 0) / .000.
* rmlp16g-n - s2 on dev: +.050 / -.150 / -.050.
* Accuracy on confirm: rmlp16g-n .20 / .30 / .05; s2 .30 / .00 / .05.
* Accuracy on dev: rmlp16g-n .20 / .05 / .10; s2 .15 / .20 / .15.

**Generation, loop % / cap %.**

| set | rmlp16g-n | s2 | rmlp16g |
|---|---|---|---|
| dev | 45 / 40 | 28 / 55 | 33 / 62 |
| confirm | 27 / 53 | 25 / 57 | - |

* On dev, rmlp16g-n loops more than s2. Its loop rate by bucket is 40 / 60 / 35, and its median generation is 10,112
  tokens vs s2's 16,384.
* Finished-row accuracy: rmlp16g-n .78 (9 rows) on dev and .92 (12 rows) on confirm; s2 1.00 (10) and .64 (11).

**Readings (no decision).**
* The gains lift rmlp16g on dev: +.100*, 7 / 1, from .017 to .117.
* Against canonical s2, both sets are ties: dev -.050, confirm +.067, pooled +.008.
  * On confirm, the point estimate is above s2. All of that difference is in the 16k-64k bucket (+.300*, 6 / 0, where
    s2 scored .00). The other two buckets tie or fall.
  * Gemma's R6n beat canonical on gsminf confirm by +.233*. Here that does not replicate in size.
* Map bar: rmlp16g-n is far below the source on both sets (-.48* and -.43*). So is s2.
* The gains are small: 1.03-1.15 on k and 1.03-1.32 on v. Gemma's R6n k gains were 1.07-1.34. s2 itself would need
  similar or larger gains (k 1.03-1.17, v 1.05-1.43), which fits R6: a shrink in keys is not specific to the MLP.
* Caveats: n = 60 per set, one seed. The gains come from the overlay's early-stop docs, which are generic but not
  independent of the MLP's checkpoint choice. Only gsminf was run, as briefed (no docmath or longreason).

**GPU / wall.**
* Stats: 2 x ~4.5 min on GPUs 2 and 3, 32 docs at about 3.7 s / doc after a ~3 min map load.
* Write: 5 min, CPU.
* Evals: 2 x ~25 min.
* Fold check: 3 min on GPU 2 after shard 0. The first try OOM'd beside a running eval shard, which was unaffected.
* Total about 1 GPU-h, 03:47-04:24 UTC. GPUs 2 and 3 are free, and no fixq R8 process is left.
* GPUs 0 and 1, /root/kvc-joint and /root/kvt/fixq/j1 were not touched.

**Artifacts (b300, hot).**
* /root/kvt/fixq/r8/: gains.json, stats_rank{0,1}.json, stats_check_rank0.json, analyze_{dev,confirm}.txt and the
  launch scripts (run, eval, score, chain).
* Rows and scores: /root/kvt/results/gsminf@on/mapped/qwen3.5-4b__qwen3.8-27b/63cd7f8923d4f79f.shard{0,1}.jsonl and
  .scores/. The score step pushed to the scratch durable root /root/kvt-fixq-durable.
* Logs: /root/kvt/logs/fixq_r8_*.log.

## Round 9: band-fine oracle on the s2 base, pricing "stitching" (evaluation only, no fit)

**Question.** Suppose the receiver computed only its last few layers ("stitching"). How few of the deepest attention
layers need native K/V? R7 put native k + v on the deep band 35-63 (8 layers) and got .633 on dev. Here the deep band is
split. Each arm puts native k AND v on a subset of Qwen3.8-27B's 16 full-attention layers only. Every other attention
layer and every DeltaNet slot stays mapped (s2).
* L4 = layers 51, 55, 59, 63 (the last 4).
* L2 = layers 59, 63 (the last 2).
* L8b = layers 35, 39, 43, 47 (the first half of the deep band).
* L8 = R7 arm B (35-63), filled in on the confirm items so that every contrast is paired on both sets.

Diagnostic only: nothing was fitted, and no eval item was used for any choice.

**Held fixed (as R7).**
* Map sup1k_s2_tok (run key bde6c40991a72115).
* gsminf@on: thinking on, budget_first 16384, no retry, seed 0, loop stop.
* HF engine, source_chunk streamed oracle build (chunk 8192), native head, bf16 map.
* The only knob is `oracle_layers`.
* Items: the 40-per-bucket walk, i.e. dev (positions 1-20 per bucket) + confirm (21-40), 120 items per arm. The
  headline is confirm. Dev is paired with R7's arm B.

**Code / pipelines (fixmaps-qwen 065d732e, 452c4ffe).** No code change: `oracle_layers` is from R7.
* Pipelines: `configs/pipelines/fixq-r9-qwen-natkv-{l51_63,l59_63,l35_47,l35_63}.toml`.
* The plan gives each new arm its own key: **L4 d7397076942089bf**, **L2 baa4911fbdcbac89**, **L8b 4d69f631b270aa0c**.
  L35-63 keeps R7's key af2ff4dbe9a5fe26, so its 60 dev rows were reused and only the 60 confirm items ran.
* Check that the splice is active (no band smoke was rerun): all 120 L4 generations differ from s2's. The first
  differing character is at 8 / 15 / 23 / 181 (min / q25 / median / max).

**Results: gsminf@on CONFIRM, 60 items (20 per bucket).** Paired 95% bootstrap over items, 10k resamples. * = the CI
excludes 0. won / lost = items the first arm gets right and the second wrong, and vice versa. cap % = hit 16,384 without
a loop stop. Source qwen3.5-4b is de7445c717bb118f (HF).

| arm | all | 0-16k | 16k-64k | 64k+ | loop % | cap % | median gen tok | acc of finished rows |
|---|---|---|---|---|---|---|---|---|
| canonical s2 (cf78246b4417fa90) | .117 (7/60) | .30 | .00 | .05 | 25 | 57 | 16,384 | .64 (11) |
| **L2: natkv 59, 63** | **.083 (5/60)** | .15 | .05 | .05 | 30 | 60 | 16,384 | .83 (6) |
| **L4: natkv 51-63** | **.100 (6/60)** | .10 | .10 | .10 | 22 | 65 | 16,384 | .75 (8) |
| **L8b: natkv 35-47** | **.767 (46/60)** | .85 | .65 | .80 | 2 | 8 | 3,332 | .85 (54) |
| L8: natkv 35-63 (R7 B) | .767 (46/60) | 1.00 | .65 | .65 | 2 | 22 | 3,940 | 1.00 (46) |
| source qwen3.5-4b | .617 (37/60) | .75 | .60 | .50 | 2 | 37 | 12,782 | 1.00 (37) |

| paired diff, confirm (95% CI, 10k) | all (n=60) | won / lost | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|---|
| **L2 - s2** | -.033 [-.117, +.050] | 3 / 5 | -.150 | +.050 | .000 |
| **L4 - s2** | -.017 [-.117, +.083] | 4 / 5 | -.200 [-.40, -.05]* | +.100 | +.050 |
| **L8b - s2** | **+.650 [+.500, +.783]*** | 41 / 2 | +.550* | +.650* | +.750* |
| L8 - s2 | +.650 [+.533, +.767]* | 39 / 0 | +.700* | +.650* | +.600* |
| L2 - L4 | -.017 [-.100, +.067] | 3 / 4 | | | |
| L8b - L4 | +.667 [+.517, +.800]* | 42 / 2 | +.750* | +.550* | +.700* |
| L8b - L8 | .000 [-.133, +.133] | 8 / 8 | -.150 | .000 | +.150 |
| L4 - L8 | -.667 [-.800, -.517]* | 2 / 42 | | | |
| L4 - source | -.517 [-.667, -.367]* | 3 / 34 | | | |
| L8b - source | +.150 [.000, +.300] | 16 / 7 | | | |
| L8 - source | +.150 [.000, +.300] | 15 / 6 | | | |

**Dev (60 items, the R7 set):**

| arm | all | loop % | cap % | median gen tok |
|---|---|---|---|---|
| s2 | .167 | 28 | 55 | 16,384 |
| L2 | .067 | 33 | 60 | 16,384 |
| L4 | .167 | 25 | 55 | 16,384 |
| L8b | .800 | 7 | 10 | 3,546 |
| L8 | .633 | 3 | 33 | 6,531 |
| source | .600 | 2 | 37 | 13,941 |

Paired contrasts on dev:
* L4 - s2: .000 [-.100, +.100], 4 / 4.
* L2 - s2: -.100 [-.217, .000], 3 / 9.
* L8b - s2: +.633 [+.500, +.767]*, 39 / 1.
* L8b - L8: +.167 [+.033, +.300]*, 15 / 5.
* L4 - L8: -.467*, 1 / 29.
* L8b - source: +.200 [+.050, +.350]*, 17 / 5.

Loop % by bucket (0-16k / 16k-64k / 64k+):

| arm | confirm | dev |
|---|---|---|
| L4 | 10 / 25 / 30 | 30 / 25 / 20 |
| L2 | 35 / 25 / 30 | 30 / 25 / 45 |
| L8b | 0 / 5 / 0 | 10 / 0 / 10 |

**Readings (no decision).**
* Native k + v on the last 4 or the last 2 attention layers buys nothing. On both sets L4 and L2 tie s2 (confirm -.017
  and -.033; dev .000 and -.100). Their loop % and cap % are s2's.
* The R7 deep-band gain sits in 35-47. On its own, L8b matches the whole band on confirm (.767 vs .767, 8 / 8) and is
  above it on dev (+.167*, 15 / 5). Adding 51-63 on top of 35-47 adds nothing on either set. L8b - L4 is +.667* on
  confirm.
* L8b, like L8, clears the source on both sets. On confirm the CI touches 0 (+.150 [.000, +.300]). On dev it is +.200*.
* Cost framing for stitching: a native K/V at layer 35-47 means the receiver's own residual stream through that layer.
  The useful band is therefore the middle-deep layers, not the last few. Computing only the last 4 attention layers'
  K/V natively does not recover retrieval here.
* Caveats:
  * n = 60 per set, one seed.
  * The oracle K/V are computed from the receiver's full native prefill. A real stitch would feed those layers
    stitched inputs, so these numbers are an upper bound for each layer set.
  * Only gsminf@on was run.

**GPU / wall.** GPUs 0 and 1 on b300, 2 shards per arm, run in sequence:

| arm | UTC |
|---|---|
| L4 | 06:50-07:23 |
| L2 | 07:23-07:53 |
| L8b | 07:53-08:23 |
| L8 confirm fill | 08:23-08:40 |

* Scoring ran on the CPU.
* Total about 3.7 GPU-h.
* GPUs 0 and 1 are free, and no fixq R9 process is left.
* GPUs 2 and 3 (Gemma) were not touched.

**Artifacts.**
* Pod (b300, hot):
  * /root/kvt/fixq/r9/: run.sh, chain.sh, analyze.sh, analyze_{dev,confirm}.txt and plan_*.log.
  * Rows: /root/kvt/results/gsminf@on/mapped/qwen3.5-4b__qwen3.8-27b/{d7397076942089bf,baa4911fbdcbac89,4d69f631b270aa0c,af2ff4dbe9a5fe26}.shard{0,1}.jsonl
    and .scores/.
  * Logs: /root/kvt/logs/fixq_r9_*.log.
* Copied to /workspace/kvt/fixmaps_20261030/qwen/band_fine/ (analysis, scripts, logs/, rows/ with the shards and
  scores of the 4 keys, 21 MB).
