# Improving the Qwen3.8 / Gemma-4 maps, guided by "why GLM works": round log

One H200 (h200p), about 12 hours. Every round changes one knob. Headline numbers are on reason4 eval items, with
paired 95% bootstrap CIs over items (10,000 resamples; `scripts/improve_r1_analyze.py`). n.s. = tie.

Note (review correction): the "cap %" column in every table below is `finish = length`. Loop stops also end as
`length`, so the column counts rows cut by the 16k cap OR the loop stop. It is not the share of rows that reach
16,384 tokens. Rows actually at 16,384 on the 60 gsminf items:

| arm | s1 | natkv | attnnu8 | natk | natv | attnh | canonical s2 | source | receiver |
|---|---|---|---|---|---|---|---|---|---|
| at 16,384 | 35% | 38% | 83% | 72% | 50% | 50% | 55% | 37% | 7% |

On the 60 docmath items no arm reaches 16,384 tokens.

## Round 1: Qwen3.5-4B -> Qwen3.8-27B, attention-vs-DeltaNet oracle on gsminf (diagnostic)

**Hypothesis.** Qwen's gsminf failure is an exact-retrieval failure. In a 3:1 DeltaNet hybrid, precise lookup can only
happen in the 16 full-attention layers, so the mapped attention k / v (key NRMSE ~.50 vs GLM's .16) should carry the
loss. If native attention k / v bring gsminf up to source level, attention addressing is the bottleneck; if not, the
mapped DeltaNet state is.

**Knob.** Eval-time oracle `native_slots = (k, v)`: the receiver's own k / v of the context (its prefill over the same
ids) are spliced into the `sup1k_s1_tok` mapped cache; DeltaNet q_pre / k_pre / v_pre / a / b stay mapped. Arm
`map:sup1k_s1_tok+natkv`. Diagnostic only: it prefills the receiver over the context, so it is never a deployable map.

**Code (branch improve).**
* `ArmId.native_slots` (mapped only) and `JobConfig.oracle_native` (each map arm also runs as `map:<name>+nat<slots>`).
* `arm_fields` adds `native_slots` only when it is set. Checked: the stored canonical s2 arm payload and key
  `cf78246b4417fa90` are reproduced exactly; the oracle arm gets its own key.
* `bridge.native_ranges` + `mapped_prefix(native=...)`: the receiver's `capture_chunks` runs in lockstep with the source
  ranges, and the named slots' rows are replaced before the native head swap. This is the path the HF engine uses
  (`MappedPrefix.build` -> `from_slot_stream`). The unstreamed build and `pieces()` raise when `native` is set.
* Experiment scripts: `scripts/improve_r1_{check,smoke,analyze}.py`. Pipeline: `configs/pipelines/improve-r1-qwen.toml`.

**Validity checks.**
* Nesting: the 60 screen-20 items (20 per bucket) are a subset of the 150 ids in all four existing row sets (source,
  receiver, no-context, canonical s2). PASS.
* Baseline key unchanged: PASS (above).
* GPU smoke, eval-time objects (`load_arm`), 64-token continuation, KL(native receiver prefill || arm):

| item (ctx tokens) | none | none (rebuild) | +natkv | all slots native | floor: native re-chunked 4096 | floor: swap arm A path |
|---|---|---|---|---|---|---|
| hard-16k-op06 (8,166) | 0.391 | 0.391 (max dlogit 0) | 0.127 | 0.0029 | 0.0017 | 0.0009 |
| hard-64k-op10 (58,965) | 0.448 | 0.448 (max dlogit 0) | 0.058 | 0.0014 | 0.0011 | - |

  The all-native splice is above the planned 1e-3 on the short item (0.0029). It is within 1.3-1.7x of the same
  receiver's own prefill re-chunked (bf16 floor on these single 64-token items), and top-1 agreement is 0.97. I count
  it as at the floor and passed. Deviation: the floor test was added after the strict 1e-3 check failed.
* The "64k+" bucket is 46-59k receiver tokens (no item is above 65,536).

**Held fixed.**
* Map sup1k_s1_tok, run key 8c0caac26d6ecfb6, digest 238e90980ecc054f: preset kvlingo-32k, nu 2, lam .01,
  uncentered, embed_t_tm1, stage-1 docs generic-mix-v4-qwen3.8, map dtype bf16, no stage 2.
* Native head (D27), receiver chat qwen3_8 reasoning_effort xhigh.
* reason4 gsminf@on protocol: thinking on, budget_first 16384, no retry, think sampling, seed 0, loop stop.
* Same 60 items, HF continuous-v1 engine, one H200 for both new arms.
* Reference rows are reused from reason4 (B300 / OpenRouter): source de7445c717bb118f, receiver 828c79332a5b425d,
  no-context 382cd5445939c9f0, canonical s2 cf78246b4417fa90.
* Arm order deviation: the runner ran +natkv first, then the baseline. Both completed.

**Swap probes (lowrank session, teacher-forced, map = canonical s2; `/root/kvt/lowrank/swap*.json` on h200p).**
B mapped, C native DeltaNet + mapped attention, D native attention + mapped DeltaNet, F mapped with native gates a / b.
The rows are the 120 stage-2 held-out rows (mean prefix 3.3k).

| | B | C | D | F |
|---|---|---|---|---|
| rows KL | .081 [.069, .094] | .083 [.071, .098] | **.012** [.010, .015] | .082 [.070, .095] |
| rows CBR | .88 | .88 | **.98** | .88 |
| long docs (8 docs) KL @4k | .171 | .108 | .088 | .173 |
| long docs KL @8k | .301 | .158 | .187 | .298 |
| long docs KL @16k | .333 | .168 | .229 | .320 |

On short rows, native attention removes ~85% of the KL and native DeltaNet removes none. Native gates a / b (F) do
nothing. On long held-out docs both halves matter (C ~ D, n = 8, wide CIs).

**Results: gsminf@on, 60 items (20 per bucket).**

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok | acc of finished rows |
|---|---|---|---|---|---|---|---|---|---|
| map sup1k_s1_tok (s1) | **.000** | .00 | .00 | .00 | 83 | 48 | 17 | 6,668 | .00 (10) |
| map sup1k_s1_tok+natkv | **.617** | .90 | .55 | .40 | 38 | 0 | 62 | 13,998 | 1.00 (37) |
| source native qwen3.5-4b | .600 | .85 | .45 | .50 | 38 | 2 | 63 | 13,941 | .97 (37) |
| receiver native qwen3.8-27b | .900 | .95 | .80 | .95 | 7 | 0 | 93 | 8,054 | .96 (56) |
| no context | .000 | .00 | .00 | .00 | 0 | 0 | 100 | 754 | - |
| canonical s2 (sup1k_s2_tok) | .167 | .15 | .20 | .15 | 83 | 28 | 17 | 16,384 | 1.00 (10) |

Cut % (cap or loop stop) by bucket: s1 85 / 90 / 75, natkv 10 / 45 / 60, source 15 / 50 / 50, receiver 0 / 15 / 5.
At the 16k cap by bucket: s1 40 / 35 / 30, natkv 10 / 45 / 60, source 10 / 50 / 50, receiver 0 / 15 / 5.
Loop % by bucket: s1 45 / 55 / 45, natkv 0 / 0 / 0.

| paired diff (95% CI) | all (n=60) | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| natkv - s1 (D) | **+.617 [+.483, +.733]*** | +.90 [+.75, +1.00]* | +.55 [+.35, +.75]* | +.40 [+.20, +.60]* |
| natkv - source | +.017 [-.117, +.150] | +.05 [-.10, +.20] | +.10 [-.20, +.35] | -.10 [-.35, +.15] |
| s1 - source | -.600 [-.717, -.483]* | -.85* | -.45* | -.50* |
| s1 - s2 canonical | -.167 [-.267, -.083]* | -.15 [-.30, .00] | -.20 [-.40, -.05]* | -.15 [-.35, .00] |
| natkv - receiver | -.283 [-.417, -.150]* | -.05 [-.20, +.10] | -.25 [-.50, .00] | -.55 [-.75, -.35]* |

**Excerpts (same item, s1 vs natkv).**
* hard-16k-op06-cf22 (gold 18). s1 re-reads the question ("Cedar Valley? But given story mentions 'Cedar Valley'?
  ... 'Cedar Valley' not 'Cedar Valley'?"), then recites the problem text until the loop stop at 2,816 tokens.
  natkv: "Which adult animal types are mentioned in Cedar Valley? ... 2 + 16 = 18. Answer: 18".
* hard-16k-op06-ecb9 (gold 12). s1 hits the 16k cap while re-copying the problem: "copy it from the top, this time
  using the actual text I can see in the chat". natkv: "... 4 + 8 = 12. Answer: 12".
* hard-16k-op07-4e4c (gold 15). s1 cannot find the facts: "Maybe ... the answer is always 0 if the target average is
  not directly constrained?" (capped). natkv lists the facts ("number of adult wolf in Bundle Ranch = 4, adult deer
  = 2 ...") and answers 15 in 3,348 tokens.

**Verdict (per the criterion): ATTENTION carries the loss.**
* D = +.617 [+.483, +.733], which clears the +.25 bar with the CI far from 0.
* natkv ties the source (+.017 [-.117, +.150]).
* Looping goes 48% -> 0%. Rows cut by the cap or the loop stop go 83% -> 38%.
* Rows at the 16k cap itself do not fall: 35% -> 38%, which matches the source's 37%.
* Finished-row accuracy goes .00 -> 1.00.
* With receiver-native attention k / v, the mapped DeltaNet state is already good enough to reach source level on
  gsminf.

Next rounds by the criterion: attention-slot fidelity only (16 layers, 6% of values), e.g. a key-side /
attention-output objective, more source information for the k / v ridge, or a larger fit for the attention layers.

Caveats.
* The native k / v are a function of the receiver's own residual stream, which includes its native DeltaNet layers.
  The oracle therefore shows WHERE a fix pays (the attention slots), not that the loss originates in the attention
  mapping alone.
* What remains (natkv - receiver -.55* in the 64k+ bucket; 60% capped there) still sits with the mapped DeltaNet
  state / the source-level ceiling. The long-doc swap bins agree (native DeltaNet halves the KL at 8-16k).
* Secondary reading: stage 1 alone (s1) is worse than the canonical s2 on these items (-.167*; .000 vs .167), so
  stage 2 helps gsminf a little. A stage-1 variant is judged against s1 at stage 1; a stage-1 win need not be
  promoted to stage 2 before a gsminf reading, but the s2 gain (+.17) should be expected on top.
* The stretch (longreason) was not run: the two gsminf arms took 1.67 GPU h, above the 1.8 h stretch gate once the
  smokes are included.

**GPU hours.** Smoke ~0.25 h (three launches, ~2 min load each); evals 1.67 h (natkv 04:33-05:31, s1 05:31-06:13
UTC). Total ~1.9 GPU h on h200p.

**Artifacts on h200p.**
* Rows: `/root/kvt/results/gsminf@on/mapped/qwen3.5-4b__qwen3.8-27b/f736244ba34240e3` (s1) and `5466acbe3e36d7f6`
  (+natkv), also pushed to /workspace/kvt.
* Map `/root/kvt/maps/qwen3.5-4b__qwen3.8-27b/8c0caac26d6ecfb6` (sup1k_s1_tok), stats c2192dbc41db1a5c (lowrank session's; record `stats_key`).
* Reference copies and screen ids: `/root/kvt/improve/ref`, `/root/kvt/improve/screen20_ids.txt`.
* Logs: `/root/kvt/logs/improve_r1{,_smoke,_smoke2}.log`.

## Round 2: Qwen3.5-4B -> Qwen3.8-27B, attention k / v read all 8 source attention layers (stage 1 only)

**Hypothesis.** Round 1 put the gsminf loss on the 16 receiver attention layers. Under the Qwen3.5 routes each receiver
attention slot (k <- k, v <- v) reads only the 2 nearest of the source's 8 attention layers plus token embeddings
(7,168 inputs), while the DeltaNet slots read h of 6 source layers. If the attention slots are starved of source
information, all 8 source attention layers should lower k / v NRMSE and move gsminf off .000.

**Knob.** `stage1.nu_slot = {k = 8, v = 8}` (new, KEY_NEUTRAL, default unset = old behaviour): per target-slot band
width overriding `nu`. Map `sup1k_s1_tok_attnnu8`.

**Held fixed** (identical to `sup1k_s1_tok`): preset kvlingo-32k; nu 2 blocks for q_pre / k_pre / v_pre / a / b; lam .01,
uncentered, embed_t_tm1; docs generic-mix-v4-qwen3.8 (200 train / 32 select, 32k); stage-1 moments c2192dbc41db1a5c
(no stats pass); bf16 map; no stage 2; native head; gsminf@on reason4 protocol (thinking on, budget_first 16384, no
retry, seed 0, loop stop); HF continuous-v1 engine; the same 60 screen-20 items (`improve_r2_check.py items`: equal).
Result headers of attnnu8 vs s1 differ only in `arm.map` / label / result key (plus code commit / created).

**Code (branch improve).**
* `ReldepthRidgeConfig.nu_slot`; `reldepth_bands` / `type_abs_depth_bands` take it per slot; unknown slot names are
  rejected; the record carries `nu_slot`; an override gets its own park dir (`nu2+k8_v8`). CPU tests
  `tests/stage1/test_nu_slot.py` (golden keys of sup1k_s1_tok unchanged; DeltaNet bands equal nu 2; every k / v layer
  reads source attention layers [3, 7, ..., 31]; unknown slot rejected): pass.
* `ReldepthRidge.fit` now parks the solve before the held-out pass (a stopped pass keeps the ~13-min solve).
* Experiments-only escape: with `KVT_HELDOUT_DOCS=0` (no held-out doc scored) the auto intercept falls back to
  `none`, logged in the record (`intercept_unscored`). `sup1k_s1_tok` chose `none` for every slot too.

**Deviation: selection gate on TRAIN NRMSE, not held-out.** The held-out pass did not finish select doc 0 in 34 min
(first attempt of this round: >40 min, also stopped). It sits at 100% of one CPU core with ~0% GPU inside the source /
receiver prefill (`gqa._causal_attention` -> `sdpa_attention_forward`, masked path; sdpa fast-path probe reports no
flash / efficient / cudnn kernel) while 39.5 GiB of candidate maps are resident. The `sup1k_s1_tok` held-out NRMSE is
itself from select doc 0 only (its pass was capped after 1 doc). I refit from the parked solve with
`KVT_HELDOUT_DOCS=0` and gated on the train NRMSE (200 docs, millions of tokens; for s1 train and held-out k agree to
.001). Not root-caused; the held-out stall should be fixed before held-out NRMSE is used again on this pair.

**Stage-1 NRMSE** (train, 200 docs; s1 held-out on select doc 0 for reference):

| slot | s1 train | attnnu8 train | s1 held-out (doc 0) |
|---|---|---|---|
| k | .487 | **.448** | .486 |
| v | .439 | **.412** | .413 |
| q_pre / k_pre / v_pre | .343 / .314 / .366 | .343 / .314 / .366 (identical) | .359 / .331 / .396 |
| a / b | .247 / .186 | .247 / .186 (identical) | .283 / .211 |
| pooled | .356 | .353 | .376 |

k improves on every one of the 16 layers (e.g. L47 .551 -> .481, L23 .493 -> .439); v likewise (L47 .728 -> .637).
The DeltaNet slots are identical (sanity check). Gate (k below s1): PASS at nu 8, so nu 4 was not fitted.

**GPU smoke** (eval-time `load_arm`, 64-token continuation, KL(native receiver prefill || arm)):

| item (ctx tokens) | s1 | **attnnu8** | natkv oracle | floor |
|---|---|---|---|---|
| hard-16k-op06 (8,166) | .391 | **.320** (top-1 .77) | .127 | .0017 |
| hard-64k-op10 (58,965) | .448 | **.345** (top-1 .77) | .058 | .0011 |

attnnu8 closes about a quarter of the s1 -> natkv gap (27% / 26%).

**Eval: gsminf@on, 60 items (20 per bucket), paired 95% bootstrap CIs (10,000 resamples).**

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok | acc finished |
|---|---|---|---|---|---|---|---|---|---|
| **attnnu8** (f7815bf69f7358dd) | **.000** | .00 | .00 | .00 | 98 | 15 | 5 | 16,384 | .00 (1) |
| s1 (f736244ba34240e3, reused) | .000 | .00 | .00 | .00 | 83 | 48 | 17 | 6,668 | .00 (10) |
| canonical s2 (cf78246b4417fa90) | .167 | .15 | .20 | .15 | 83 | 28 | 17 | 16,384 | 1.00 (10) |
| natkv oracle (5466acbe3e36d7f6) | .617 | .90 | .55 | .40 | 38 | 0 | 62 | 13,998 | 1.00 (37) |
| source native | .600 | .85 | .45 | .50 | 38 | 2 | 63 | 13,941 | .97 (37) |
| receiver native | .900 | .95 | .80 | .95 | 7 | 0 | 93 | 8,054 | .96 (56) |

* attnnu8 - s1: **+.000 [+.000, +.000]** overall and in every bucket (both arms score 0 / 60).
* attnnu8 - source: -.600 [-.717, -.483]*; attnnu8 - natkv: -.617 [-.733, -.483]*; attnnu8 - s2: -.167 [-.267, -.083]*.
* Generation shape changes but not for the better: the loop stop fires less (48% -> 15%) because the text no longer
  repeats verbatim, but more rows now run to the 16k cap itself (35% -> 83%). Rows cut by the cap or the loop stop go 83% -> 98%.
  Thinking closes less often (17% -> 5%).

Excerpts (same items, both wrong):
* hard-16k-op06-ecb9 (gold 12). s1 caps while re-copying the problem ("copy it from the top, this time using the
  actual text I can see in the chat"). attnnu8 starts parsing ("Need find adult animals mentioned in Cedar Valley. I see
  'Cedar Valley' appears in: ...") then recites plausible but non-existent problem sentences until the cap.
* hard-16k-op06-cf22 (gold 18). s1 loops on one sentence (loop stop at 2,816 tokens). attnnu8 writes varied
  invented statements ("The number of adult Siberian husky in Starlit Ocean equals ...") to the 16k cap.
* hard-64k-op10-dd2a (gold not reached by either). Both re-read the first statement ("Wait exact: ...") and drift into
  recitation; attnnu8 runs 4,096 tokens before the stop vs 1,024 for s1.

**Verdict (per the criterion): TIE.** attnnu8 - s1 = +.000 [+.000, +.000], far below the +.10 bar. Widening the
attention slots' source band to all 8 source attention layers lowers k / v NRMSE (k .487 -> .448, v .439 -> .412) and
the teacher-forced KL by about a quarter of the gap to the natkv oracle, but gsminf stays at .000: the map still cannot
retrieve the facts. Read with the criterion: more source attention layers do not fix addressing; the source's own
attention k / v carry too little of what the receiver's attention needs (the natkv oracle shows the receiver's own
k / v do). Next lever per the plan: route receiver k / v from the source hidden state h (partial stats pass for the
h x k / v cross moments), or the k_gain variance key-scale fix, or a key-side / attention-output objective.
Not promoted to stage 2.

**GPU hours.** This executor: fit 07:31-08:26 UTC (0.9 h, mostly the stalled held-out pass), refit from the parked
solve 08:28-08:33 (0.1 h), smoke 08:44-08:47 (0.05 h), eval 08:47-09:39 (0.85 h): ~1.9 GPU h. An earlier executor
attempt of this round (06:32-07:29, held-out pass stopped) used another ~0.95 GPU h. Round total ~2.85 GPU h.

**Artifacts on h200p.**
* Map `/root/kvt/maps/qwen3.5-4b__qwen3.8-27b/d83f544e77349ba8` (sup1k_s1_tok_attnnu8, 41.6 GB, record with nu_slot).
* Parked solve `/root/kvt/resume/a69f2b48340d217b/58988836777c09c0/candidates/base.safetensors`.
* Rows `/root/kvt/results/gsminf@on/mapped/qwen3.5-4b__qwen3.8-27b/f7815bf69f7358dd.jsonl` (+ `.scores`).
* Logs `/root/kvt/logs/improve_r2{,_fit,_fit2,_smoke}.log`; fit step log
  `/root/kvt/runs/improve-r2-qwen/logs/fit/qwen3.5-4b__qwen3.8-27b/sup1k_s1_tok_attnnu8/`.
* Stage-1 moments c2192dbc41db1a5c (306 GB) and the s1 map 8c0caac26d6ecfb6 kept.

## Round 3: Qwen3.5-4B -> Qwen3.8-27B, native KEYS only vs native VALUES only on gsminf (diagnostic)

**Hypothesis.** Rounds 1-2 put the gsminf loss in the 16 receiver attention layers (natkv .617 vs s1 .000), and a
wider source band lowered NRMSE / KL but left gsminf at 0 / 60, with fluent invented problem sentences. That looks like
failed retrieval (addressing). H_k: the mapped KEYS break retrieval (ridge shrinks key energy: predicted k d95 169 vs the
receiver's 334, k NRMSE ~.49). Then native k alone recovers most of natkv and native v alone stays near s1. H_v: the
reverse. If neither single slot moves gsminf while natkv does, k and v must be fixed jointly.

**Knob.** Eval-time oracle `JobConfig.oracle_native`: round 1 used {k, v}; this round runs two single-slot arms,
`["k"]` -> `map:sup1k_s1_tok+natk` (result key 53f21ce7c1059d27) and `["v"]` -> `map:sup1k_s1_tok+natv`
(6aa040ad721ed363). Diagnostic only (the oracle prefills the receiver over the context).

**Held fixed.** Map sup1k_s1_tok (run key 8c0caac26d6ecfb6, digest 238e90980ecc054f, stats c2192dbc41db1a5c, bf16,
no stage 2, native head D27); DeltaNet q_pre / k_pre / v_pre / a / b mapped in both arms; reason4 gsminf@on (thinking
on, budget_first 16384, no retry, seed 0, loop stop); HF continuous-v1, prefill_chunk 8192; the same 60 items
(`/root/kvt/improve/screen20_ids.txt`). Reused, not rerun: s1 f736244ba34240e3, natkv 5466acbe3e36d7f6, and the
reference rows in `/root/kvt/improve/ref`.

**Code / checks (branch improve).**
* `configs/pipelines/improve-r3-qwen.toml`: two `[[jobs]]` on the same pair / map with `oracle_native = ["k"]` and
  `["v"]` (accepted by the loader). `scripts/improve_r3_plan.py` lists every step with its result key and done state:
  stats c2192dbc41db1a5c, fit 8c0caac26d6ecfb6 and the plain `map:sup1k_s1_tok` eval / score f736244ba34240e3 are
  **done** (0 new steps); only the natk / natv eval + score steps (and the plot) are new. PASS.
* `tests/evals/test_oracle_native_keys.py` (pod, 3 passed): unset -> f736244ba34240e3, ("k", "v") -> 5466acbe3e36d7f6,
  ("k",) / ("v",) get keys of their own (4 distinct); labels `+natk` / `+natv`.
* `scripts/improve_r1_smoke.py --splices none,k,v,kv` (only those builds; no floors).
* Both new result files hold exactly the 60 ids of screen20_ids.txt; their headers differ from natkv's only in
  arm.native_slots, arm_label, result_key, code_commit and created. PASS.

**GPU smoke** (eval-time `load_arm`, 64-token continuation, KL(native receiver prefill || arm), top-1 agreement):

| item (ctx tokens) | none | +natk | +natv | +natkv |
|---|---|---|---|---|
| hard-16k-op06 (8,166) | .391 (.77) | **.462** (.73) | **.239** (.81) | .127 (.80) |
| hard-64k-op10 (58,965) | .448 (.78) | **.355** (.81) | **.381** (.72) | .058 (.88) |

Sanity bars PASS: none reproduces .391 / .448 and natkv .127 / .058 (round 1) within 1e-3. Neither single slot gets
near natkv; on the short item native k alone is worse than no splice (native keys addressing mapped values). The gain
of k + v together is far more than the sum of the single-slot gains (super-additive on both items).

**Eval: gsminf@on, 60 items (20 per bucket), paired 95% bootstrap CIs (10,000 resamples).**

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok | acc finished |
|---|---|---|---|---|---|---|---|---|---|
| **natk** (53f21ce7c1059d27) | **.017** | .00 | .05 | .00 | 98 | 27 | 3 | 16,384 | 1.00 (1) |
| **natv** (6aa040ad721ed363) | **.000** | .00 | .00 | .00 | 95 | 45 | 5 | 15,543 | .00 (3) |
| s1 (f736244ba34240e3, reused) | .000 | .00 | .00 | .00 | 83 | 48 | 17 | 6,668 | .00 (10) |
| natkv (5466acbe3e36d7f6, reused) | .617 | .90 | .55 | .40 | 38 | 0 | 62 | 13,998 | 1.00 (37) |
| source native | .600 | .85 | .45 | .50 | 38 | 2 | 63 | 13,941 | .97 (37) |
| receiver native | .900 | .95 | .80 | .95 | 7 | 0 | 93 | 8,054 | .96 (56) |
| canonical s2 | .167 | .15 | .20 | .15 | 83 | 28 | 17 | 16,384 | 1.00 (10) |

| paired diff | all | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| natk - s1 | +.017 [+.000, +.050] | +.00 | +.05 [.00, +.15] | +.00 |
| natv - s1 | +.000 [+.000, +.000] | +.00 | +.00 | +.00 |
| natk - natkv | -.600 [-.717, -.467]* | -.90* | -.50* | -.40* |
| natv - natkv | -.617 [-.733, -.483]* | -.90* | -.55* | -.40* |
| natk - natv | +.017 [+.000, +.050] | +.00 | +.05 [.00, +.15] | +.00 |
| natk - source | -.583 [-.700, -.467]* | -.85* | -.40* | -.50* |
| natv - source | -.600 [-.717, -.483]* | -.85* | -.45* | -.50* |

The single correct natk row is in 16k-64k. Both arms are cut (cap or loop stop) far more often than natkv: 98% / 95% vs 38%. At the 16k cap itself the
figures are 72% / 50% vs 38%.
natk loops less than s1 (27% vs 48%) but closes thinking only 3% of the time; natv loops like s1 (45%).

Excerpts (same items as round 2; all wrong):
* hard-16k-op06-ecb9 (gold 12). natk parses the task correctly, then recites plausible but invented equations
  ("... children per adult wolf in Lapland equals the difference between ... deer in Cedar Valley ...") to the cap.
  natv finds one real-looking mention ("The number of adult roc in Antarctica equals the number of adult deer in Cedar
  Valley") and then argues about whether the answer is 0, to the cap.
* hard-16k-op06-cf22 (gold 18). natk sets up variables and guesses which line says "bear in Cedar Valley equals 2"
  ("I need know if the second ...") to the cap. natv quotes one sentence, then degenerates into "The number of adult
  fennec? The number of adult fennec? ..." (loop stop at 768 tokens).
* hard-64k-op10-dd2a. natk re-reads invented statements and hits the loop stop at 2,304 tokens. natv decides the
  asked variable is undetermined ("Maybe the generator accidentally created a question for a variable that is not
  determined") and runs to the cap.

**Verdict (per the criterion): JOINT.** Neither single slot moves gsminf: natk - s1 = +.017 [+.000, +.050] and natv
- s1 = +.000 [+.000, +.000], both far below the +.25 bar with CIs touching 0, while natkv = .617 on the same items
(natk - natkv -.600*, natv - natkv -.617*). H_k is rejected (native keys alone do not restore retrieval), and so is
H_v. Native k needs native v and vice versa: the mapped keys and mapped values are each wrong in a way the other
native slot cannot compensate for, which the smoke shows too (k + v together cut KL far more than the sum of the
single-slot cuts; native k alone raises KL on the short item). Next round per the plan: an attention-output objective
that fits k and v jointly for the 16 attention layers (match softmax(q_rec K^T) V under receiver queries); per-slot
fixes (k_gain variance alone, value-only routing) are deprioritised. The user makes the go / no-go call.

**GPU hours.** Smoke 09:46-09:50 UTC (0.06 h), natk 09:50-10:54 (1.08 h), natv 10:54-11:48 (0.89 h): ~2.0 GPU h.

**Artifacts on h200p.**
* Rows `/root/kvt/results/gsminf@on/mapped/qwen3.5-4b__qwen3.8-27b/53f21ce7c1059d27.jsonl` (natk) and
  `6aa040ad721ed363.jsonl` (natv), each with `.scores/gsminf@v1.jsonl`; pushed to `/workspace/kvt` by the runner.
* Logs `/root/kvt/logs/improve_r3.log`, `improve_r3_smoke.log`; runner chain `/root/kvt/improve/r3_chain.sh`.
* Kept: stage-1 moments c2192dbc41db1a5c, the s1 map 8c0caac26d6ecfb6, the attnnu8 map d83f544e77349ba8.

## Round 4: attention-output refinement of the attention k / v (sup1k_s1_tok_aout), stage 1 only: NO-GO at the gate

**Hypothesis.** The L2 ridge on k and v spends its capacity evenly over key and value directions, while retrieval needs
the coupled quantity softmax(q K^T) V to be right under the receiver's real queries (round 3: natk / natv alone do
nothing, natkv .617). Fitting k and v jointly for attention output, from the ridge init and on the same source
features, should cut held-out attention-output error well below the ridge's, lower smoke KL below s1 / attnnu8, and lift
gsminf above s1's .000.

**Knob.** One new KEY-affecting stage-1 option `ReldepthRidgeConfig.attn_refine` (default None = every existing key
unchanged; s1 run key still 8c0caac26d6ecfb6). Recipe `[maps.sup1k_s1_tok_aout]` (run key 22f7ae6ece1ccfa7): after the
ridge, Adam (lr 3e-4, on delta-W from 0, no decay) minimises per receiver attention layer
L_l = sum ||softmax(q K_hat^T / 16) V_hat - o||^2 / sum ||o||^2, with q the receiver's own native queries (q-norm
output, RoPE at their positions; K_hat re-roped at its rows), o the native attention output (pre-gate, pre-o_proj),
causal, GQA 24q / 4kv, K_hat = X_k W_k and V_hat = X_v W_v through the map's own bf16 apply. 512 queries per doc,
stratified over [1024, 32768). Train = the first 32 stage-1 train docs of generic-mix-v4-qwen3.8 (32k each), held-out
= the first 4 select docs; one Adam step per (doc, layer) with all 512 queries, doc order reshuffled per epoch; the
epoch (0 = ridge) with the lowest mean held-out L is kept (patience 2, max 6); W written bf16-rounded.

**Held fixed (identical to sup1k_s1_tok).** Preset kvlingo-32k, nu 2 blocks for every slot, lam .01, uncentered, no
intercept, embed_t_tm1; the same k / v inputs (2 source attention k or v layers + the tok block, d_in 7168); stats
c2192dbc41db1a5c (no stats pass, no ridge re-solve: W0 = the s1 map 8c0caac26d6ecfb6, digest 238e90980ecc054f);
DeltaNet slots q_pre / k_pre / v_pre / a / b copied as the same objects (asserted); bf16 map, no stage 2, native head.

**Code (branch improve).**
* `kvt/config/schema.py`: `AttnRefineConfig` (n_docs 32, n_heldout 4, queries_per_doc 512, query_min 1024,
  epochs_max 6, patience 2, lr 3e-4, weight_decay_to_init 0, seed 0) and `ReldepthRidgeConfig.attn_refine`
  (KEY_NEUTRAL at None).
* `kvt/methods/attn_refine.py`: capture (source slot rows via the source's streamed `capture_chunks`, as the decode
  bridge; token features from `tokfeat.features`; receiver native q via q_norm hooks, native k / v via its
  `capture_chunks`), `attend`, `refine`, NRMSE, `run`. `ReldepthRidge.fit` calls it after the ridge when the option
  is set (that in-fit path is not exercised this round).
* `scripts/improve_r4_refine.py`: the map from the s1 map on hot disk, written under the new run key with a record
  (`stage1.attn_refine`, `stage1.attn_refine_base`). `configs/pipelines/improve-r4-qwen.toml` (eval job, not run).
* `tests/stage1/test_attn_refine.py` (pod, 5 passed): `attend` equals a per-head causal loop; an exact ridge keeps
  epoch 0 and the map digest; a perturbed ridge is refined (held-out L down, other slots untouched); unset is
  key-neutral. `tests/evals/test_oracle_native_keys.py` and `tests/stage1/test_nu_slot.py` pass (s1 f736244ba34240e3,
  natkv 5466acbe3e36d7f6 unchanged). `tests/config/test_golden_keys` fails as on the base commit 2af16d0f
  (pre-existing: lowrank recipes), not because of this change.

**Gate 1, GPU sanity (PASS).** On train doc 0, attend(native q, native K, native V) * sigmoid(gate) vs the receiver's own
o_proj input: relative error 2.9e-3 to 3.3e-3 on all 16 layers (bar 1e-2; the bf16 floor). Geometry 24 q / 4 kv heads x
256, scale 1/16.

**Refinement (capture 36 docs 250 s, 6 epochs 158 s).** Mean held-out L by epoch: 0 (ridge) .2392, 1 .2135,
2 .2078, 3 .2050, 4 .2093, **5 .2022** (chosen), 6 .2047. Train L .2278 -> .1749 (still falling at epoch 6): the
held-out loss plateaus near .20 from epoch 3.

| layer | 3 | 7 | 11 | 15 | 19 | 23 | 27 | 31 | 35 | 39 | 43 | 47 | 51 | 55 | 59 | 63 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| held-out L, ridge | .102 | .185 | .227 | .304 | .267 | .401 | .222 | .246 | .266 | .340 | .250 | .377 | .281 | .258 | .072 | .030 |
| held-out L, epoch 5 | .108 | .175 | .207 | .283 | .254 | .344 | .175 | .189 | .210 | .275 | .192 | .322 | .240 | .188 | .048 | .026 |

Mean held-out L .2392 -> .2022 = **15.5% lower** (bar 20%). Choosing each layer's best epoch on the same held-out docs
(optimistic) would give .2005 (16.2%), still below the bar. NRMSE (k / v): train (first 4 docs) ridge .501 / .450 ->
refined .609 / .459; held-out ridge .460 / .420 -> refined .570 / .431. The refinement buys attention-output fidelity by
moving k away from the native keys in L2.

**Gate 3, smoke** (eval-time `load_arm`, 64-token continuation, KL(native receiver prefill || arm), top-1 agreement):

| item (ctx tokens) | s1 | attnnu8 | **aout** | natkv (oracle) |
|---|---|---|---|---|
| hard-16k-op06 (8,166) | .391 (.77) | .320 (.77) | **.310** (.73) | .127 (.80) |
| hard-64k-op10 (58,965) | .448 (.78) | .345 (.77) | **.301** (.80) | .058 (.88) |

aout is below s1 on both items (PASS) and below attnnu8 on both (largest smoke gain of any non-oracle stage-1 variant so
far: 21% / 33% of s1's KL; it closes 31% / 37% of the s1 -> natkv gap).

**Verdict (per the criterion): NO-GO at the gate.** GO needed held-out attention-output L at least 20% below the ridge
AND smoke KL below s1 on both items. The second holds (.310 / .301 vs .391 / .448), the first does not (15.5%), so the
gsminf eval was not run (saves about 1 GPU hour; no gsminf number for aout). By the plan's reading, a linear map on
the current source attention k / v + token features gets only ~15% closer to the receiver's attention output than the
ridge: the ridge is already near the best linear map for attention output on these inputs, and the remaining lever is
new source information for the attention slots (route k / v from source h, or a stage-2 attention-output term), not
objective tuning. Caveat: the optimiser budget was the plan's (32 docs x 1 Adam step per layer per epoch, 192 steps
max); the train loss was still falling, the held-out loss was not. The user makes the go / no-go call.

**GPU hours.** Sanity 12:03-12:07 UTC (0.06 h), capture + refine + map write 12:07-12:17 (0.17 h), smoke 12:17-12:20
(0.05 h): ~0.3 GPU h.

**Artifacts on h200p.**
* Map `/root/kvt/maps/qwen3.5-4b__qwen3.8-27b/22f7ae6ece1ccfa7/` (sup1k_s1_tok_aout, digest 3a62b9f50ea81cb5,
  41.6 GB; record with per-epoch, per-layer held-out / train L, sanity errors and NRMSE). Not pushed to /workspace.
* Logs `/root/kvt/logs/improve_r4_sanity.log`, `improve_r4_refine.log`, `improve_r4_smoke.log`.
* Kept: stats c2192dbc41db1a5c, maps 8c0caac26d6ecfb6 (s1) and d83f544e77349ba8 (attnnu8).

## Round 5: attention k / v regressed on the source DeltaNet feature h (sup1k_s1_tok_attnh), stage 1 only: TIE (0/60)

**Hypothesis.** s1's 16 receiver attention slots are information-starved: each k (or v) is regressed on 2 source attention
k (or v) layers (2,048 dims) + the tok block, while the DeltaNet slots read 15,360 dims of h. R1 (natkv .617) says the
source carries enough once attention is right; R2 (more source k / v layers) and R4 (softmax-aware objective on the same
inputs) barely moved the fit. Regressing k / v on the source's residual-stream feature h of the same band should cut
held-out k / v NRMSE clearly (k to ~.38), cut smoke KL toward natkv, and lift gsminf off 0.

**Knob.** The stage-1 source route of the attention slots: k <- (h,), v <- (h,) instead of k <- (k,), v <- (v,).
New KEY_NEUTRAL `ReldepthRidgeConfig.route` (slot -> source slots, None = the adapter's `ROUTES`), applied in
`kvt.models.base.routing(..., override)` and passed by `kvt.fit`, `kvt.perf` and `check_capabilities`. Recipe
`[maps.sup1k_s1_tok_attnh]` (run key f6338d59aefb4a1e, map digest 5a8ff6d338a9b008).

**Band rule (resolved ambiguity).** `reldepth_bands` refused a route across layer types (1 attention layer vs 3 DeltaNet
layers per block); it now gives such a slot the `nu` source BLOCKS nearest its receiver block by relative block depth,
read on every h layer of those blocks (here 2 blocks x 3 = 6 h layers + tok, d_in 20,480). These are exactly the source
blocks whose attention layers s1's k / v read (asserted in the test). The plan's "as for the DeltaNet slots of the same
receiver block" is not unique: the three DeltaNet layers of one receiver block have bands that differ by one layer in
11 of 16 blocks. The new branch is reached only where the old code raised, so no existing key or map changes.

**Held fixed (identical to sup1k_s1_tok).** Preset kvlingo-32k, nu 2 blocks, no nu_slot / attn_refine / target_rank,
lam .01, uncentered, intercept none, embed_t_tm1; stage-1 docs generic-mix-v4-qwen3.8 (200 train / 32 select, 32k),
the same 409,600 rows (stride 16) as stats c2192dbc41db1a5c; DeltaNet slots q_pre / k_pre / v_pre / a / b the same
objects as map 8c0caac26d6ecfb6 (asserted); bf16 map, no stage 2, native head; reason4 gsminf@on (thinking on,
budget_first 16384, no retry, seed 0, loop stop); HF continuous-v1 engine, prefill_chunk 8192; the 60 items of
`/root/kvt/improve/screen20_ids.txt`.

**Code (branch improve).** `kvt/config/schema.py` (`route`), `kvt/models/base.py` (`routing` override),
`kvt/methods/reldepth_ridge.py` (cross-type block bands), `kvt/fit.py`, `kvt/perf.py`, `kvt/methods/base.py`;
`scripts/improve_r5_fit.py`; `configs/pipelines/improve-r5-qwen.toml`; `tests/stage1/test_route_override.py` (pod: 2
passed, the run-key test skips under pytest's tmp hot root; the keys were checked in the script instead: s1 run key
8c0caac26d6ecfb6 and stats key c2192dbc41db1a5c unchanged, attnh f6338d59aefb4a1e). `test_nu_slot`,
`test_oracle_native_keys` (s1 f736244ba34240e3, natkv 5466acbe3e36d7f6 unchanged) and `test_attn_refine` pass.

**Partial stats pass (25 min).** `scripts/improve_r5_fit.py` ran `kvt.stats.capture.capture_moments` with the route
restricted to {k, v} and the one group h+tok (66,560 features) over the 200 train docs: G, xs and C for receiver k / v
only (C 66,560 x 16,384 each; 52.9 GB fp64 host sums). The DeltaNet-slot moments were not touched. **Consistency
check PASS:** G rows [15360, 30720) (the h layers of source blocks 2-3, every column incl. tok) and xs equal the
stored c2192dbc moments with relative error **0.0** (bitwise), n = 409,600. So these are the same rows. The moments
were not kept as a stats key; the 50 GB mid-pass checkpoint was deleted afterwards (recomputable).

**Fit NRMSE.** The k / v ridge solve took 70 s. Held-out = 4 select docs (32k tokens each, every token), through R4's
`attn_refine.capture_doc` / `nrmse` path, s1 and attnh on the same docs. The held-out figure is the mean over docs of
each doc's NRMSE pooled over layers.

| map | train k | train v | held-out k | held-out v |
|---|---|---|---|---|
| s1 (sup1k_s1_tok) | .487 | .439 | .458 | .416 |
| attnnu8 (R2) | .448 | .412 | — | — |
| aout (R4) | .609 (first 4 docs) | .459 | .570 | .431 |
| **attnh** | **.440** | **.401** | **.434** | **.397** |

Per held-out doc (s1 -> attnh), k: .486 -> .465, .509 -> .482, .385 -> .355, .452 -> .431. All 16 layers are lower
for k and for v. The biggest drops are early (k L7 .344 -> .306, v L3 .512 -> .453), and the late layers barely move
(k L59 .428 -> .423, v L63 .266 -> .260). Held-out k falls by only .025, not the predicted ~.08.

**Smoke** (eval-time `load_arm`, 64-token continuation, KL(native receiver prefill || arm), top-1 agreement):

| item (ctx tokens) | s1 | attnnu8 | aout | **attnh** | natkv (oracle) |
|---|---|---|---|---|---|
| hard-16k-op06 (8,166) | .391 (.77) | .320 (.77) | .310 (.73) | **.491** (.75) | .127 (.80) |
| hard-64k-op10 (58,965) | .448 (.78) | .345 (.77) | .301 (.80) | **.338** (.73) | .058 (.88) |

Mixed: worse than s1 on the short item and better on the long one. **Sanity gate PASS** (the gate stops only on worse
held-out NRMSE for both k and v, or worse KL on both items).

**Eval: gsminf@on, 60 items (20 per bucket).** Result key 19dcc3cd95212f4c. Checks: exactly the 60 screen20 ids; the
header differs from s1's f736244ba34240e3 only in arm.map, arm_label, result_key, code_commit and created.

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok | acc finished |
|---|---|---|---|---|---|---|---|---|---|
| **attnh** | **.000** | .00 | .00 | .00 | 95 | 45 | 5 | 16,359 | .00 (3) |
| s1 | .000 | .00 | .00 | .00 | 83 | 48 | 17 | 6,668 | .00 (10) |
| attnnu8 | .000 | .00 | .00 | .00 | 98 | 15 | 5 | 16,384 | .00 (1) |
| canonical s2 | .167 | .15 | .20 | .15 | 83 | 28 | 17 | 16,384 | 1.00 (10) |
| natkv (oracle) | .617 | .90 | .55 | .40 | 38 | 0 | 62 | 13,998 | 1.00 (37) |
| source native | .600 | .85 | .45 | .50 | 38 | 2 | 63 | 13,941 | .97 (37) |
| receiver native | .900 | .95 | .80 | .95 | 7 | 0 | 93 | 8,054 | .96 (56) |

Paired 95% bootstrap CIs (10,000 resamples), overall (by bucket 0-16k / 16k-64k / 64k+):
* attnh - s1: **+.000 [+.000, +.000]** (0 in every bucket)
* attnh - s2: -.167 [-.267, -.083]* (-.15 n.s. / -.20* / -.15 n.s.)
* attnh - source: -.600 [-.717, -.483]* (-.85* / -.45* / -.50*)
* attnh - natkv: -.617 [-.733, -.483]* (-.90* / -.55* / -.40*)
* attnh - attnnu8: +.000 [+.000, +.000]

Excerpts:
* hard-64k-op10 (cap, 16,384 tokens): "We need answer math word problem. Need parse. ... The number of adult giraffe in Java
  Trench equals the sum of the number of adult blue jay in Hamilton Farm and the average number of newborn children per
  adult blue jay in Hamilton Farm. ..." It recites plausible but invented problem sentences.
* The 3 finished rows all answer from "not mentioned, so 0": "Since **no adult animal type** is mentioned as being in
  Pine Ridge, ... Answer: 0" (gold 10). The loops look like s1's: "The number of adult beluga? no." repeated.

**Verdict: TIE / NO-GO.** attnh - s1 = +.000 [+.000, +.000], far below the +.10 bar, so the map is not promoted to
stage 2. By the criterion's diagnostic reading:
* Held-out NRMSE moved by less than .03 (k -.025, v -.020). Linearly, the source's h band holds little more
  information about receiver k / v than the source's own k / v do. Train NRMSE is about the same as attnnu8's (.440 /
  .401 vs .448 / .412), which reads all 8 source attention layers. The attention slots look capped near .43-.44
  held-out k for any linear map from the source at stage 1.
* Smoke KL did not fall clearly (.491 / .338).

None of the attention-slot changes so far moves gsminf off the floor:
* R2, wider source k / v band: 0/60.
* R5, richer source features: 0/60.
* R4, softmax-aware objective: stopped at its gate. It has no eval but the best smoke KL.
* R3, native k alone or native v alone (oracles): 1/60 and 0/60.

Only native k and v together recover gsminf (.617). Stage 2 (s2 .167) is the only non-oracle gain so far. Per the plan's
reading, the next round should test a stage-2 variant or the DeltaNet x attention interaction (R1's caveat: natkv's
k / v come from a residual stream that includes the receiver's native DeltaNet), not another stage-1 attention-slot
fit. The go/no-go call is yours.

**Deviations.**
1. Band rule for a cross-type route: block bands, as above. The plan's wording was ambiguous.
2. The partial pass also recomputed the h+tok G, because the accumulator always sums it. That served as the
   consistency check, which came out bitwise equal. It was run in `scripts/improve_r5_fit.py`, not the pipeline's stats
   step. The pipeline's planned stats key for attnh (c2244ba0, h+tok feeding every slot) was never computed; the eval
   runner counted the fit done from the map record.
3. Held-out NRMSE is the doc-mean of per-doc pooled NRMSE (s1 .458 / .416 here vs R4's docs-pooled .460 / .420 on the
   same docs).
4. A 2-doc dry run (stats -> solve -> held-out, map not written) came first; it reproduced s1's doc-0 held-out
   .486 / .413.
5. Push hazard: to keep the eval runner from pushing 40 GB maps to geesefs (R2 hang), both unpushed maps were moved to
   `/root/kvt/improve/localmaps/` and symlinked back into `/root/kvt/maps/qwen3.5-4b__qwen3.8-27b/`. The push walk
   does not follow directory symlinks, and loading reads through them. The runner pushed only the result rows and
   scores. The maps are not on /workspace.

**GPU hours.**
* dry run 12:30-12:38 UTC: 0.13 h
* partial stats + solve + held-out + map write 12:38-13:08: 0.5 h
* smoke 13:08-13:11: 0.05 h
* eval 13:11-14:04: 0.88 h

Total about 1.6 GPU h.

**Artifacts on h200p.**
* Map sup1k_s1_tok_attnh: `/root/kvt/improve/localmaps/f6338d59aefb4a1e/` (41 GB, digest 5a8ff6d338a9b008; record
  with bands, train / held-out NRMSE and the stats check), symlinked as `/root/kvt/maps/qwen3.5-4b__qwen3.8-27b/f6338d59aefb4a1e`.
  The R4 aout map 22f7ae6ece1ccfa7 is likewise in `localmaps/` and symlinked.
* Results `/root/kvt/results/gsminf@on/mapped/qwen3.5-4b__qwen3.8-27b/19dcc3cd95212f4c.jsonl` + `.scores` (also on
  /workspace/kvt).
* `/root/kvt/improve/r5/summary.json` (NRMSE per layer, bands, check, timings); logs
  `/root/kvt/logs/improve_r5_{dry,dry2,fit,smoke,chain}.log`; `/root/kvt/improve/r5_chain.sh`.
* Kept: stats c2192dbc41db1a5c, maps 8c0caac26d6ecfb6 (s1) and d83f544e77349ba8 (attnnu8).

## Round 6: Gemma-4-E4B -> Gemma-4-31B, layer-type oracle on docmath (native global k_g vs native sliding k_sw / v_sw; diagnostic)

**Hypothesis.** H_g: the Gemma map's reason4 loss sits in the 31B's 10 full-attention (global) layers. Past 1023
positions back only those layers see the document, through one tied K = V tensor `k_g` (k_eq_v), the worst-fit slot
(held-out NRMSE .616, .67-.71 at layers 29 / 35; forensics T1, reports/1025 section 4). Splicing native `k_g` should lift
docmath from the map's level to at least the source's. H_sw (alternative): the sliding layers carry it, so native
`k_sw` + `v_sw` recovers and native `k_g` does not. Neither -> joint (as Qwen R3) or source-limited.

**Knob.** Eval-time oracle `JobConfig.oracle_native` on the canonical map: arm A `["k_g"]` ->
`map:sup1k_tad_nu4_p128_tok+natk_g` (result key dcfba7d3da504962; the 31B adapter has no `v_g` slot: its full-layer
value derives from `k_g`, so native `k_g` makes both K and V native on the 10 global layers); arm B (stretch)
`["k_sw", "v_sw"]` -> `map:sup1k_tad_nu4_p128_tok+natk_swv_sw` (7427ee41e1ed6a5c), `k_g` mapped. Diagnostic only (the
oracle prefills the receiver over the context).

**Held fixed.** Map sup1k_tad_nu4_p128_tok (run key b8437603d47f1de5, digest c9fc4926a5bb48a8, stage 2, bf16, native
head D27); reason4 docmath@on (thinking on, budget_first 16384, no retry, seed 0, loop stop, think sampling temp 1.0 /
top_p .95 / top_k 64); pinned google/gemma-4-E4B-it @ ee0ef602 and google/gemma-4-31B-it @ 842da379; HF engine,
prefill_chunk 8192; the docmath screen_n = 20 items (60; `/root/kvt/improve/screen20_docmath_ids.txt`). Reused, not
rerun: map 1990f8c611b643f6, source native c7982aa23ede1924, receiver native 26b07726d542926f, no-context (qonly)
712ab4792e6aeaf6 (copies in `/root/kvt/improve/ref_gemma`).

**Code / checks (branch improve).**
* `kvt/models/gemma4_decode.py` and `kvt/models/gqa_decode.py` `build_prefix`: a prefix with native slots is written
  from `[prefix.build(adapter, chunk)]` (one whole cache) instead of `prefix.pieces()`, which refuses native slots.
* `kvt/maps/bridge.py` `_put_native`: a slot absent from a source range is skipped instead of raising. Gemma's
  `_kept_mapped` maps `k_sw` / `v_sw` only for the ranges that reach the last W - 1 rows, so the natsw splice failed
  on every earlier range (found by the smoke). Key-neutral.
* `kvt/evals/arms.py` `MappedPrefix.build_bytes` (oracle sizing only, `if self.native`): the first natg launch OOMed
  three times in the engine's pool sizing ("56.6 GiB free holds 0 KV pages, fewer than the longest request needs
  (991)"): the estimate counted the receiver capture at every slot's full length (~95 GB at the 110k-token item). It
  now counts the windowed `cache_bytes` twice (capture + the whole built cache), the recorded piece's spliced slots plus
  activations, and the source capture's windowed `cache_bytes`. No key changes; plain-map sizing untouched.
* `configs/pipelines/improve-r6-gemma.toml` (two `[[jobs]]`, HF engine, no `mapped = "vllm:..."`).
  `scripts/improve_r3_plan.py` on it: weights, fit b8437603d47f1de5 and the plain map eval / score
  **1990f8c611b643f6 done (0 new steps)**; new: only the natg / natsw eval + score (stats / answers are listed as
  never-built deps of the done fit and were not run). PASS.
* `tests/evals/test_oracle_native_keys.py` (pod, 5 passed): plain Gemma docmath key = 1990f8c611b643f6; natg / natsw
  get keys of their own; the Qwen keys are unchanged.
* `scripts/improve_r6_check.py`: the 60 screen-20 ids nest in the n = 150 screen-50 set and in all four reference row
  sets (0 missing). 26b07726d542926f is the receiver native (reason4 header: thinking on, budget_first 16384,
  retry none); 712ab4792e6aeaf6 is the 31B no-context (`qonly`) arm with the same protocol. PASS.
* Note: the reused map rows were decoded on the vLLM server (`mapped = "vllm:gemma-4-31b-b300"`; vLLM rows share the
  HF key), the oracle arms on the HF engine. Same key, different decode engine.

**GPU smoke** (`scripts/improve_r6_smoke.py`, eval-time `load_arm`, 64-token continuation after the context,
KL(native receiver prefill || arm), top-1 agreement in brackets):

| item (ctx tokens) | none | +k_g (natg) | +k_sw v_sw (natsw) | all (k_g + k_sw + v_sw) | floor: native re-chunked 4096 | floor: slot round trip (arm A) |
|---|---|---|---|---|---|---|
| testmini:complong-testmini-76 (8,583) | 2.178 (.58) | **2.363** (.59) | **1.161** (.69) | .0057 (.95) | .00000 (1.00) | .0037 (.95) |
| test:complong-test-168 (110,231) | 2.820 (.47) | **1.899** (.64) | **2.225** (.56) | .0161 (.92) | .00000 (1.00) | not run (> 16k) |

Sanity: `none` = a second `none` build bit for bit. The plan's floor (native prefill re-chunked) is exactly 0 on this
receiver, so "within 2x of the floor" cannot pass for any non-identical path; I added the slot round-trip floor
(to_slots -> identity map -> from_slots; the R1 "arm A" path) as the floor of the splice path: `all` .0057 is within
1.6x of it (.0037) with equal top-1 (.95). PASS on that floor (deviation logged). On the 110k item `all` is .016,
0.6% of `none`. Single-type splices are far from `all` on both items (super-additive, as Qwen R3): native `k_g` alone is
worse than none on the 8.6k item and the better single splice at 110k; native sliding is the better one at 8.6k.

**Eval: docmath@on, the 60 screen-20 items, paired 95% bootstrap CIs (10,000 resamples).** natg ran in full
(14:44-15:30 UTC, 4 slots, 44.5 min). natsw was stopped at the time-box with **36 / 60** rows (16:12 UTC; ETA was
16:45, past the 2.2 GPU-h cap); its rows were rescored with `kvt.scoring.docmath.docmath_correct`
(`scripts/improve_r6_partial_score.py`, which reproduces the stored scores of natg 60 / 60 and map 150 / 150).

All 60 items:

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok | acc finished |
|---|---|---|---|---|---|---|---|---|---|
| **natg** (dcfba7d3da504962, HF) | **.450** | .45 | .45 | .45 | 0 | 0 | 100 | 1,942 | .45 (60) |
| map (1990f8c611b643f6, reused, vLLM) | .117 | .20 | .05 | .10 | 8 | 8 | 92 | 4,468 | .13 (55) |
| source native (c7982aa23ede1924, HF) | .367 | .35 | .35 | .40 | 0 | 0 | 100 | 1,441 | .37 (60) |
| receiver native (26b07726d542926f, vLLM) | .450 | .45 | .45 | .45 | 2 | 2 | 98 | 1,700 | .46 (59) |
| no-context (712ab4792e6aeaf6, vLLM) | .050 | .00 | .00 | .15 | 0 | 0 | 100 | 6,624 | .05 (60) |

| paired diff (n = 60) | all | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| natg - map | **+.333 [+.217, +.450]*** | +.25 [+.05, +.45]* | +.40 [+.20, +.60]* | +.35 [+.15, +.55]* |
| natg - source | +.083 [-.033, +.200] | +.10 | +.10 [.00, +.25] | +.05 |
| natg - receiver | +.000 [-.083, +.083] | .00 | .00 | .00 |
| map - source | -.250 [-.367, -.133]* | -.15 | -.30* | -.30* |

Per item: natg is right and map wrong on 20 items, the reverse on 0; natg agrees with the receiver native on 54 / 60.

The 36 items natsw finished (8 / 20 / 8 per bucket; the engine finishes short-generation rows first, so this subset is
not random: the map scores .056 and the receiver .417 on it):

| arm (same 36 items) | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | median gen tok |
|---|---|---|---|---|---|---|---|
| natsw (7427ee41e1ed6a5c, partial) | .139 | .38 | .10 | .00 | 6 | 6 | 4,740 |
| natg | .389 | .50 | .45 | .12 | 0 | 0 | 2,466 |
| map | .056 | .12 | .05 | .00 | 6 | 6 | 4,726 |
| source native | .250 | .12 | .35 | .12 | 0 | 0 | 1,458 |
| receiver native | .417 | .50 | .45 | .25 | 0 | 0 | 1,928 |

| paired diff (n = 36) | all |
|---|---|
| natsw - map | +.083 [+.000, +.194] (n.s.) |
| natg - map | +.333 [+.194, +.500]* |
| natg - natsw | **+.250 [+.083, +.417]*** (16k-64k: +.35 [+.15, +.55]*) |
| natsw - source | -.111 [-.250, +.028] (16k-64k: -.25*) |
| natg - source | +.139 [+.000, +.278] |
| natg - receiver | -.028 [-.083, +.000] |

Wrong-answer excerpts (answer section):
* natg (3 of 33 wrong; the receiver native is also wrong on all three): complong-test-846 sums four cost lines to
  677,000 (gold 680,720); complong-test-924 adds interest + fees = 45,397 (gold 32,573); complong-testmini-216
  computes a 97.73% ratio (gold 146.94). Arithmetic / reading choices, not fabrication.
* map: complong-test-674 "DOL = -1.34% / -26.53% = 5.05%" (gold -1.197; receiver right); complong-test-4 combines
  invented gain / loss lines to 7.03 (gold -0.30; receiver right); complong-test-846 totals 437,000 with a made-up
  royalty line.
* natsw: complong-test-674 "DOL = .25476 / .18335 = 138.9%" (other wrong figures); complong-test-4 hits the cap
  re-reading a table whose rows all read "(257.5)" (a copied-garbled table); complong-test-846 totals 327,000.

**Verdict: GLOBAL.** natg - map = +.333 [+.217, +.450]*, above the +.10 bar in every bucket, and natg ties both the
source (+.083 [-.033, +.200]) and the receiver native (+.000 [-.083, +.083]; equal per bucket, 54 / 60 items agree).
With the 31B's own 10 global layers (K and V via k_eq_v), a mapped sliding cache costs nothing measurable on docmath:
the wrong-answer failure follows the 10 global layers, as forensics T1 predicted and as Qwen's followed its 16
attention layers (R1). The partial natsw arm agrees: on its 36 items it does not separate from the map (+.083
[+.000, +.194], n.s.) and natg beats it (+.250 [+.083, +.417]*). natsw is incomplete (36 / 60, a non-random subset), so
the SLIDING alternative is judged on partial data only, but nothing in it points there.

Reading, with the caveats:
* The native `k_g` comes from the receiver's own residual stream, which runs on native sliding layers too (R1's
  caveat). The oracle shows where a fix pays off (the `k_g` slot), not that a better linear `k_g` map alone gets there.
* Unlike Qwen (where natkv was source-level and below the receiver), native globals bring Gemma all the way to the
  receiver (.450), above the source (.367). Review correction: that gap is n.s. (+.083 [-.033, +.200]).
  The native `k_g` also carries receiver-side information (previous bullet). So this does not show that the map is free
  of a source limit on docmath. It shows that `k_g` is where a fix pays off.
* Smoke vs eval: the next-token KL right after the context barely moves with native `k_g` (2.18 -> 2.36 / 2.82 -> 1.90),
  yet the eval recovers fully. That KL is dominated by the question tokens' sliding-window reads of the mapped last
  ~1k document rows; the answers depend on long-range retrieval through the global layers. Next-token KL is a poor
  proxy for this failure.
* Engine: the reused map, receiver native and no-context rows were decoded on vLLM (`sampler` vllm-0.32.0). The
  oracle arms and the source native ran on HF (continuous-v1). They share a key.
* natg - map, natg - receiver and natsw - map therefore cross engines.
* No same-engine (HF) run of the canonical map on these 60 items exists. It would remove this caveat (~0.75 GPU h).

Next (the user decides): the evidence says Gemma capacity, loss weight or source information should go to `k_g`:
untie / split the `k_g` fit, a key-side or attention-output objective on the 10 global layers (GLM's lever: key-side
NRMSE .16 vs .62 here), a `k_g` loss weight in stage 2, or more source layers feeding `k_g` only. A cheap bracket
first: forensics T2 (mapped K with native V on the global layers, bypassing k_eq_v, and the reverse) needs a small
from_slots hook; finishing natsw (24 rows left, ~35 min, resumes from the stopped rows) would close the SLIDING arm.

**Deviations.**
1. Smoke floor: the plan's floor (native prefill re-chunked) is exactly 0 here; I judged `all` against the slot round
   trip floor (.0057 vs .0037, 1.6x) on the short item. The 110k item has no round-trip floor (the swap-probe path is
   short items only); its `all` is .016 (0.6% of none).
2. Smoke items: the default picks were the 0-16k item nearest 8k (8,583 tokens) and the longest screen item (110,231
   tokens; docmath contexts reach 110k, the 32k context_cap does not bind these prompts).
3. Three code fixes beyond the planned one (all key-neutral; the plain-map key test passes): `_put_native` skips tail
   slots absent from a range; oracle-only sizing in `MappedPrefix.build_bytes` (three commits). The first natg launch
   ran on an undeployed checkout for a few seconds and was killed before any row; the OOM launches wrote no rows.
4. natsw stopped at the time-box with 36 / 60 rows; its partial RowLog (unscored) sits at the result path and on
   /workspace (the runner pushed it), and resumes from those rows if the step is rerun.

**GPU hours.** setup (downloads 1 min, map copy 3 min) no GPU; smokes 14:15-14:29 (0.23 h); OOM launches 14:29-14:44
(0.25 h); natg 14:44-15:30 (0.77 h); natsw 15:30-16:12 (0.70 h). Total about 1.95 GPU h.

**Artifacts on h200p.**
* Weights (hot cache): `/root/kvt/_hot/weights/models--google--gemma-4-31B-it` (59 GB, @ 842da379) and
  `models--google--gemma-4-E4B-it` (@ ee0ef602).
* Map `/root/kvt/maps/gemma-4-e4b__gemma-4-31b/b8437603d47f1de5/` (20 GB, sha256 verified, digest c9fc4926a5bb48a8).
* Results `/root/kvt/results/docmath@on/mapped/gemma-4-e4b__gemma-4-31b/dcfba7d3da504962.jsonl` + `.scores` (natg,
  also on /workspace/kvt); `7427ee41e1ed6a5c.jsonl` (natsw, partial 36 / 60, unscored); the map rows
  1990f8c611b643f6 copied in.
* `/root/kvt/improve/ref_gemma/` (reference rows), `/root/kvt/improve/screen20_docmath_ids.txt`,
  `/root/kvt/improve/natsw_partial.jsonl` + `.scores` (rescored partial).
* Logs `/root/kvt/logs/improve_r6_smoke.log`, `improve_r6_smoke2.log`, `improve_r6.log`; run logs under
  `/root/kvt/runs/improve-r6-gemma/`; scripts `/root/kvt/improve/r6_{setup,smoke,smoke2,chain}.sh`.
* Kept from earlier rounds: Qwen stats c2192dbc41db1a5c and maps 8c0caac26d6ecfb6 / d83f544e77349ba8 / localmaps.
