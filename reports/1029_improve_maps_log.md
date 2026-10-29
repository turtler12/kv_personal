# Improving the Qwen3.8 / Gemma-4 maps, guided by "why GLM works": round log

One H200 (h200p), about 12 hours. Every round changes one knob. Headline numbers are on reason4 eval items, with
paired 95% bootstrap CIs over items (10,000 resamples; `scripts/improve_r1_analyze.py`). n.s. = tie.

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

Cap % by bucket: s1 85 / 90 / 75, natkv 10 / 45 / 60, source 15 / 50 / 50, receiver 0 / 15 / 5.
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
* Looping goes 48% -> 0%, cap 83% -> 38% (= the source's 38%). Finished-row accuracy goes .00 -> 1.00.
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
* Map `/root/kvt/maps/qwen3.5-4b__qwen3.8-27b/8c0caac26d6ecfb6` (sup1k_s1_tok), stats c2244ba0 (lowrank session's).
* Reference copies and screen ids: `/root/kvt/improve/ref`, `/root/kvt/improve/screen20_ids.txt`.
* Logs: `/root/kvt/logs/improve_r1{,_smoke,_smoke2}.log`.
