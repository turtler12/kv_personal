# Fixing the Gemma-4-E4B -> Gemma-4-31B map in its global layers: round log

Branch `fixmaps-gemma` (from `improve` @ 2fc6d2f9). Pod b300, GPUs 2,3 only (the Qwen track owns 0,1). Protocol:
docmath@on (thinking on, budget_first 16384, no retry, seed 0, loop stop) on the 60 screen-20 items
(`screen20_docmath_ids.txt`, 20 per bucket 0-16k / 16k-64k / 64k+), paired 95% bootstrap CIs over items (10,000
resamples); `*` = CI excludes 0, n.s. = tie. No baseline reruns: the contrast is against the existing rows on the same
items. WIN = new - canonical >= +.10 with the CI lower bound > 0.

"cap %" below = rows that actually reach max_new (16,384 generated tokens) without a loop stop; "loop %" = rows cut by
the loop stop. (improve's "cap %" counted both.)

## Round 1: stage-2 attention-output term on the 31B's 10 global layers (`sup1k_tad_nu4_p128_tok_aoutg`)

**Hypothesis.** improve R6 put the docmath loss in the 31B's 10 global layers: native `k_g` (K and V there, k_eq_v)
lifts the canonical map from .117 to .450 (= receiver). Next-token KL, which canonical stage 2 optimises, barely sees
that error (R6 smoke KL 2.18 -> 2.36 / 2.82 -> 1.90 while the eval recovered). A relative-MSE term on the global
layers' attention output at the continuation queries scores what the oracle fixed, K and V jointly through `k_g`.
Prediction: docmath .117 -> >= .25; fewer loop / cap rows.

**Knob (one).** Stage-2 loss + `stage2.loss.terms.attn_out = { kind = "attn_out", weight = 2.0, layer_every = 6 }`:
per-layer relative MSE of the self-attention output (o_proj, before the post-attention norm) at the continuation rows,
averaged over layers 5, 11, ..., 59 = `per_layer_layers(60, 6)` = exactly the 31B's full-attention layers (checked
against the pinned config's layer types in the smoke). W = 1.0 x mean KL / mean attn_out at step 0 (smoke) = 2.0.
Recipe `maps.sup1k_tad_nu4_p128_tok_aoutg`, run key **fb05ef1ec2790b7b** (map digest 3619ca52384dee19).

**Held fixed (= sup1k_tad_nu4_p128_tok, run key b8437603d47f1de5).** Preset kvlingo-32k; stage 1 band
type_abs_depth, nu 4, token features embed_t_tm1 (stats key 6a6a4d28644c7945, stage-1 digest 6a78c1b3195b2f95, both
verified equal to canonical); stage 2 kl_distill, lowrank rank-16 adapter on k_sw / v_sw / k_g, prompts
generic-selfstudy-v4-gemma4 (1536 train / 120 held-out, cap 31744, answers 9e25a4d00df25b8f), constant LR, patience
128, held-out-KL selection, TP 2, seed 0; eval protocol and engine (vLLM server gemma-4-31b-b300, vllm-0.32.0, one
B300) as the canonical rows 1990f8c611b643f6.

**Code / checks.**
* `kvt/models/gemma4.py`: `Gemma4Adapter.per_layer_capture` (forward hooks on `self_attn` -> `trace.attn_out`, on the
  layer -> `trace.hidden`; `attn_probs` raises NotImplementedError) + `Capability.ATTENTION_PROBS`. Under TP the
  o_proj is `RowParallelLinear` (`y = all_reduce(x_r W_r^T)`), so every rank holds the full attention output
  (checked in code only; not compared across ranks at runtime). Key-neutral (gemma4.py is in no code digest).
* Reverted 57b83b67 (the HF canonical-map baseline pipeline; user ruled out baseline reruns) as 7797cdb4.
* `configs/pipelines/fixg-r1-aoutg.toml` (one job, `mapped = "vllm:gemma-4-31b-b300"`, `tensor_parallel = 2` as the
  canonical fit's speed record). Plan: weights / answers done; new = fit fb05ef1ec2790b7b, eval, score.
* `scripts/fixg_r1_smoke.py` (smoke + `--maps --heldout` terms-only scoring), `scripts/fixg_analyze.py`
  (improve_r6_analyze + cap at max_new vs loop split + flip counts).

**GPU smoke** (one B300, GPU 3, canonical map b8437603d47f1de5 as the base, the 2 longest train prefixes):

| example (prefix + cont) | KL | attn_out (mean of 10 global layers) | per layer 5 / 11 / 17 / 23 / 29 / 35 / 41 / 47 / 53 / 59 |
|---|---|---|---|
| 31,460 + 46 | 1.033 | .567 | .09 / .08 / .11 / .44 / .78 / .84 / .82 / 1.20 / .47 / .85 |
| 31,290 + 590 | .341 | .126 | .03 / .05 / .04 / .12 / .14 / .17 / .15 / .17 / .12 / .26 |
| mean | .687 | .346 | W = .687 / .346 = 1.98 -> **2.0** |

Traced layers == global layers (PASS); finite; no OOM. Time on ONE GPU per example fwd+bwd: KL only 3.0 / 2.1 s (peak
+33 / +45 GiB), KL + aout 6.7 / 7.4 s (peak +52 / +51 GiB; the traced teacher forward runs every visit) -> <= 59 s/step
at eff_batch 8 on one GPU (upper bound); the real TP-2 fit ran at **14.7 s/step**, the canonical fit's rate (14.3).

**Stage 2.** Started from the restored-equal stage-1 base (6a78c1b3195b2f95) at 17:54 UTC. Step-0 held-out KL .70548
(canonical .70548). Held-out KL every 5 steps:

| step | 0 | 10 | 20 | 50 | 100 | 120 | 135 | **155** | 165 |
|---|---|---|---|---|---|---|---|---|---|
| aoutg | .705 | .305 | .292 | .258 | .249 | .239 | .233 | **.2297** | .239 |
| canonical | .705 | .331 | .278 | .248 | .245 | **.2381** | .240 | .248 | .263 |

The fit was **finalized at step 165 by an external stop request** (the ledger shared on this pod held
`stop:fit-gemma-...aoutg = finalize`, written next to the Qwen track's own fit finalize; I did not issue it), 43 min
into stage 2, before the planned ~100-min box. Selected step **155**, best held-out KL **.2297** (canonical .2381 @ 120,
stopped 310). Speed record: no recompute, no teacher memo (traced path), map_chunk 1024.

**Global-layer attention-output error, held-out** (`fixg_r1_smoke.py --heldout --n 6 --maps`, the 6 longest held-out
prompts 14.7k-29.2k tokens, untrained adapter = the stored map; one GPU):

| map | KL (mean) | attn_out (mean, 10 global layers) | per layer 5 / 11 / 17 / 23 / 29 / 35 / 41 / 47 / 53 / 59 |
|---|---|---|---|
| stage 1 (6a78c1b3195b2f95) | .913 | .220 | .02 / .05 / .06 / .15 / .32 / .46 / .50 / .25 / .16 / .22 |
| canonical s2 (b8437603d47f1de5) | .333 | .260 | .05 / .06 / .07 / .25 / .38 / .43 / .40 / .38 / .19 / .39 |
| **aoutg** (fb05ef1ec2790b7b) | .341 | **.154** | .05 / .05 / .07 / .16 / .23 / .27 / .27 / .16 / .11 / .18 |

Canonical stage 2 makes the global layers' attention output WORSE than stage 1 (.220 -> .260) while cutting KL; aoutg
keeps the KL (.341 vs .333) and cuts global attn_out by 41% vs canonical (30% vs stage 1), most at layers 29-47.

**Eval: docmath@on, the 60 screen-20 items** (result key **9215bc51129d9782**, vLLM server gemma-4-31b-b300 on GPU 3,
vllm-0.32.0, HF source + map build on GPU 2; 18:41-18:56 UTC, 11 min decode). Injection verified:
`vllm:external_prefix_cache_hits_total` 0 -> 2,500,314. The 60 ids nest in all reference row sets (0 missing). The pair
item walk's "12 skipped beyond its window" note is the same walk as the canonical rows'.

| arm | all | 0-16k | 16k-64k | 64k+ | cap % (at 16,384) | loop % | think closed % | median gen tok | acc finished |
|---|---|---|---|---|---|---|---|---|---|
| **aoutg** (9215bc51129d9782, vLLM) | **.100** | .20 | .05 | .05 | 2 | 3 | 95 | 4,932 | .11 (57) |
| canonical map (1990f8c611b643f6, vLLM) | .117 | .20 | .05 | .10 | 0 | 8 | 92 | 4,468 | .13 (55) |
| source native (c7982aa23ede1924, HF) | .367 | .35 | .35 | .40 | 0 | 0 | 100 | 1,441 | .37 (60) |
| receiver native (26b07726d542926f, vLLM) | .450 | .45 | .45 | .45 | 0 | 2 | 98 | 1,700 | .46 (59) |
| natg oracle (dcfba7d3da504962, HF) | .450 | .45 | .45 | .45 | 0 | 0 | 100 | 1,942 | .45 (60) |
| no-context (712ab4792e6aeaf6, vLLM) | .050 | .00 | .00 | .15 | 0 | 0 | 100 | 6,624 | .05 (60) |

| paired diff (n = 60; flips +/-) | all | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| **aoutg - canonical** (same engine) | **-.017 [-.100, +.067]** (+3 / -4) | +.00 [-.20, +.20] | +.00 [-.15, +.15] | -.05 [-.15, .00] |
| aoutg - source (HF) | -.267 [-.383, -.150]* (+1 / -17) | -.15 [-.35, +.05] | -.30* | -.35* |
| aoutg - receiver | -.350 [-.467, -.233]* (+0 / -21) | -.25* | -.40* | -.40* |
| aoutg - natg (HF) | -.350 [-.467, -.233]* (+0 / -21) | -.25* | -.40* | -.40* |

Loop stops fall (8% -> 3%; 64k+ 20% -> 5%) and one row reaches the 16,384 cap (16k-64k); neither moves accuracy.
Wrong-answer excerpts (aoutg wrong, receiver right; canonical also wrong on all four):
* complong-test-4 (77k): "2,383 million - 1,183 million = 1,200" from a table the document does not contain (gold -0.30).
* complong-test-891 (54k): "$200 million / 0.75 = 266.67 million" (gold 533.3): an invented base figure.
* complong-testmini-272 (53k): sums five leased sites to 105,810 sq ft + 30,000 = 135,810 (gold 136,349): near-miss
  reading of the property table.
* complong-test-195 (28k): EPS "$1.04 vs $0.66 -> 57.58%" (gold 447.4): wrong table cells.
Same failure as the canonical map: confident arithmetic on mis-retrieved or invented document figures.

**Verdict: TIE.** aoutg - canonical = -.017 [-.100, +.067] (n.s., 3 wins / 4 losses), far from the +.10 bar; every
bucket ties. The objective did what it targets on held-out prompts (global-layer attention-output error -41% vs
canonical, -30% vs stage 1, at equal next-token KL and a slightly better held-out selection KL .230 vs .238), yet
docmath does not move. So a 41% cut in relative attention-output MSE on the global layers, measured at the
continuation queries of selfstudy prompts, is not what natg fixes: the remaining global-layer error (.154 mean, .27 at
layers 35 / 41) is still far from native, and/or the docmath questions' retrieval queries differ from the training
continuations'. Per the plan's tie reading: a global-layer attention-output objective at rank-16 stage 2 does not fix
`k_g`.

Deviations:
1. Stage 2 was finalized at step 165 (43 min) by an external `finalize` request in the pod's shared ledger (written
   alongside the Qwen track's own finalize; not issued by this session), not by the ~100-min box. The selected step
   (155) had already passed the canonical best step (120) and the canonical best held-out KL.
2. The smoke ran on one GPU (not TP 2); TP-2 attention-output equality across ranks was checked from the code
   (row-parallel all-reduce), not measured. W was calibrated on the canonical stage-2 map as the plan specified.
3. A first fit launch with the placeholder W = 1.0 (run key fdf2f89e7e8974b9) ran 7 min of moments capture and was
   killed before stage 1; nothing of it was kept.
4. `KVT_HELDOUT_DOCS=0` (stage-1 held-out NRMSE not computed); the stage-1 digest is equal to canonical.

Next (the user decides), per the tie: move capacity or source information to `k_g` rather than tune the objective,
e.g. a per-slot rank for `k_g` in stage 2, or more / different source layers feeding `k_g` in stage 1. A cheap
diagnostic that would sharpen the choice: attn_out on the docmath items themselves for natg vs aoutg vs canonical
(how far .154 is from the error level natg removes).

**GPU hours** (GPUs 2,3). Placeholder fit 17:14-17:21 (0.23); smoke 17:18-17:22 (1 GPU, 0.07); fit 17:21-18:38
(moments + stage 1 32 min, stage 2 43 min; 2.57); held-out term scoring 18:39-18:44 (1 GPU, 0.08); vLLM server + eval
18:39-18:56 (0.57). Total about **3.5 GPU h**, 1.9 h wall.

**Artifacts (b300, pod-local).**
* Map `/root/kvt/maps/gemma-4-e4b__gemma-4-31b/fb05ef1ec2790b7b/` (map.safetensors 20.6 GB + record.json; durable
  copy only in the pod-local `KVT_DURABLE=/root/kvt-fixg-durable`, not on /workspace).
* Stage-1 base `/root/kvt/resume/89f9a73cab9b792a/5c45d55a0969ba46/stage1_map.safetensors` (digest 6a78c1b3195b2f95).
* Rows `/root/kvt/results/docmath@on/mapped/gemma-4-e4b__gemma-4-31b/9215bc51129d9782.jsonl` + `.scores/`.
* Logs `/root/kvt/fixg/r1/{fit_w1,fit,smoke,terms,eval,vllm_start}.log`; scripts `/root/kvt/fixg/r1/*.sh`; reference rows
  `/root/kvt/fixg/ref/`; ids `/root/kvt/fixg/screen20_docmath_ids.txt`.

## Round 2: dose-response oracle, `k_g` blended toward native (diagnostic)

**Hypothesis.** R1's tie has two readings. GRADUAL: docmath rises with how close `k_g` is to native, so a ~2x cut of
the `k_g` error (blend alpha = 0.5) already gives a clear gain. THRESHOLD: exact-figure retrieval only returns near
native (alpha = 0.75 or only 1). Prediction (planner): threshold-like.

**Knob (one).** Eval-only oracle blend on the 31B's 10 global layers: `k_g = mapped + alpha * (native - mapped)`
(k_eq_v: K and V both move), alpha in {0.5, 0.75}, one arm per GPU. Endpoints already exist: alpha 0 = canonical map
rows 1990f8c611b643f6 (vLLM), alpha 1 = natg dcfba7d3da504962 (HF, improve R6). Sliding `k_sw` / `v_sw` stay mapped.

**Held fixed (= the R6 natg arm).** Map b8437603d47f1de5 (digest c9fc4926a5bb48a8), bf16; oracle slot `k_g` only;
HF engine, prefill_chunk 8192; docmath@on thinking on, budget_first 16384, no retry, seed 0, loop stop, think sampling
(temp 1.0 / top_p .95 / top_k 64); pinned gemma-4-E4B-it @ ee0ef602, gemma-4-31B-it @ 842da379; the 60 screen-20 ids
(0 missing in every arm).

**Code and checks** (ef922d8d, 7a83d1fa). `JobConfig.oracle_mix` (0 < mix <= 1, only with `oracle_native`);
`ArmId.native_mix`, keyed only when not None / 1.0; label `map:<name>+natk_g@<mix>`; `MappedPrefix.mix` ->
`mapped_prefix(mix=)` -> `_put_native`, which blends in fp32 (mix 1.0 / None = the old splice, bitwise); the first 6
builds of a process log per spliced layer `||blend - native|| / ||native||` and `||mapped - native|| / ||native||`
(RoPE-free cached `k_g`). CPU tests (`tests/evals/test_oracle_native_keys.py`, 16 pass on the pod): natg key still
dcfba7d3da504962 at mix None and 1.0, mix .5 / .75 distinct keys, mix 1.0 bitwise = old splice, mix .5 = midpoint.
Pipeline `configs/pipelines/fixg-r2-mix.toml`; the plan listed only the two new eval + score steps for this round's
work (fit / stats / answers resolve to the existing canonical artifacts; the plain map arm was not run). Launched as
two direct `kvt step` invocations (exact step keys, no runner): alpha .5 on GPU 2 -> result key **04eb2d80c142d20a**,
alpha .75 on GPU 3 -> **0e1afe08efa9e6bf**. 19:07-19:32 UTC (25 min wall in parallel; GPUs at 100%).

**Realized relative `k_g` error** (6 first items, T 2.3k-77k, mean over the 10 global layers; per layer 5 / 11 / 17 /
23 / 29 / 35 / 41 / 47 / 53 / 59):

| alpha | mean rel err | per layer |
|---|---|---|
| 0 (map) | **.850** | .62 / .71 / .66 / .75 / .84 / .95 / .86 / 1.09 / .95 / 1.08 |
| .5 | **.425** | .31 / .36 / .33 / .38 / .42 / .48 / .43 / .54 / .47 / .54 |
| .75 | **.213** | .16 / .18 / .17 / .19 / .21 / .24 / .21 / .27 / .24 / .27 |
| 1 (natg) | 0 | |

The canonical map's cached `k_g` is far from native (relative error .85; >= 1 at layers 47 / 59, i.e. no better
than zero there). The planner's "alpha .5 = NRMSE .31 / alpha .75 = .155" assumed a base error of ~.62; the measured
base is .85, so the blends sit at .43 and .21.

**Eval: docmath@on, 60 items.**

| arm | all | 0-16k | 16k-64k | 64k+ | cap % (at 16,384) | loop % | think closed % | median gen tok | acc finished |
|---|---|---|---|---|---|---|---|---|---|
| **alpha .5** (04eb2d80c142d20a, HF) | **.450** | .45 | .40 | .50 | 0 | 0 | 100 | 2,020 | .45 (60) |
| **alpha .75** (0e1afe08efa9e6bf, HF) | **.450** | .50 | .40 | .45 | 0 | 0 | 100 | 1,814 | .45 (60) |
| natg = alpha 1 (dcfba7d3da504962, HF) | .450 | .45 | .45 | .45 | 0 | 0 | 100 | 1,942 | .45 (60) |
| canonical = alpha 0 (1990f8c611b643f6, vLLM) | .117 | .20 | .05 | .10 | 0 | 8 | 92 | 4,468 | .13 (55) |
| aoutg (9215bc51129d9782, vLLM) | .100 | .20 | .05 | .05 | 2 | 3 | 95 | 4,932 | .11 (57) |
| source native (c7982aa23ede1924, HF) | .367 | .35 | .35 | .40 | 0 | 0 | 100 | 1,441 | .37 (60) |
| receiver native (26b07726d542926f, vLLM) | .450 | .45 | .45 | .45 | 0 | 2 | 98 | 1,700 | .46 (59) |
| no-context (712ab4792e6aeaf6, vLLM) | .050 | .00 | .00 | .15 | 0 | 0 | 100 | 6,624 | .05 (60) |

| paired diff (n = 60; flips +/-) | all | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| **alpha .5 - canonical** (engine caveat) | **+.333 [+.217, +.450]*** (+20 / -0) | +.25* | +.35* | +.40* |
| **alpha .75 - canonical** (engine caveat) | **+.333 [+.217, +.450]*** (+20 / -0) | +.30* | +.35* | +.35* |
| alpha .5 - natg (same engine) | +.000 [-.083, +.083] (+3 / -3) | .00 | -.05 | +.05 |
| alpha .75 - natg (same engine) | +.000 [-.067, +.067] (+2 / -2) | +.05 | -.05 | .00 |
| alpha .75 - alpha .5 (same engine) | +.000 [-.083, +.083] (+3 / -3) | +.05 | .00 | -.05 |
| alpha .5 - aoutg (vLLM) | +.350 [+.233, +.467]* (+21 / -0) | +.25* | +.35* | +.45* |
| alpha .75 - aoutg (vLLM) | +.350 [+.233, +.467]* (+21 / -0) | +.30* | +.35* | +.40* |
| alpha .5 - source (HF) | +.083 [-.017, +.183] (+8 / -3) | +.10 | +.05 | +.10 |
| alpha .75 - source (HF) | +.083 [-.017, +.183] (+7 / -2) | +.15 | +.05 | +.05 |
| alpha .75 - receiver | +.000 [-.083, +.083] (+3 / -3) | +.05 | -.05 | .00 |

No row reaches the cap and no row loop-stops in either blend arm (canonical: 8% loop stops, 20% in 64k+).

**Optional diagnostic: global-layer attention output on docmath question rows** (`scripts/fixg_r2_aout.py`, GPU 2,
19:34-19:42; the same 6 items; the eval's own prefix build; rel MSE `sum (a - a_nat)^2 / sum a_nat^2` of the
self-attention output over the question rows vs the receiver's native prefill, mean over the 10 global layers):

| variant | docmath | attn_out mean | per layer 5 / 11 / 17 / 23 / 29 / 35 / 41 / 47 / 53 / 59 |
|---|---|---|---|
| canonical (alpha 0) | .117 | .259 | .07 / .14 / .08 / .14 / .31 / .28 / .29 / .33 / .20 / .76 |
| aoutg | .100 | **.154** | .07 / .10 / .09 / .13 / .20 / .20 / .16 / .15 / .14 / .31 |
| alpha .5 | .450 | .170 | .04 / .09 / .06 / .09 / .22 / .18 / .19 / .20 / .15 / .48 |
| alpha .75 | .450 | .134 | .03 / .05 / .05 / .07 / .19 / .15 / .16 / .15 / .12 / .39 |
| natg (alpha 1) | .450 | .122 | .02 / .04 / .03 / .07 / .17 / .17 / .15 / .13 / .13 / .34 |

aoutg's attention-output error on the docmath items (.154, the same as its held-out .154) is LOWER than alpha .5's
(.170), yet aoutg scores .100 and alpha .5 scores .450. Mean global-layer attn_out at the question rows does not
predict docmath: natg itself keeps .122 (the mapped sliding layers feed the global layers a different residual
stream). Where they differ: aoutg is no better than canonical at the early global layers 5 / 17 / 23 (.07 / .09 / .13
vs .07 / .08 / .14) and wins its mean at the late layers (47 / 59), whereas the blends cut the early layers (alpha .5:
.04 / .06 / .09).

**Verdict: GRADUAL (the plan's first reading), and stronger than predicted.** Halving the `k_g` error (alpha .5,
relative error .85 -> .43) already recovers the full natg level: alpha .5 - canonical = +.333 [+.217, +.450]*
(+20 / -0 flips; engine caveat: canonical is vLLM, alpha .5 is HF) and alpha .5 - natg = +.000 [-.083, +.083] on the
same engine; alpha .75 adds nothing over .5 (+.000 [-.083, +.083]). The curve is flat from alpha .5 to 1, so the bend
lies between alpha 0 and .5 (relative `k_g` error between .85 and .43). The planner's threshold prediction is
refuted. Both blends also tie the receiver native (.450) and sit +.083 [-.017, +.183] (n.s.) above the source native.

Reading for the next round (the user decides): a `k_g` that is twice as close to native is enough, so `k_g` fit work
has a real target, but R1 shows that global-layer attn_out at continuation/question rows is the wrong target (aoutg
reaches a lower attn_out than alpha .5 without any docmath gain). Candidates, one per round: (a) a direct stage-2 term
on the cached `k_g` itself (relative MSE to the receiver's own `k_g`, which is available at fit time from the teacher
prefill) on the 10 global layers; (b) more `k_g`-only capacity in stage 2 (the plan's GRADUAL follow-up); (c) a cheap
dose point alpha .25 (relative error ~.64) to place the bend before choosing between them. Measuring aoutg's own
realized `k_g` error (one build, no eval) would also tell whether R1 moved `k_g` at all.

Caveats.
1. Engine: the alpha 0 endpoint (canonical, .117) and aoutg are vLLM rows; the blends and natg are HF rows. The
   alpha-.5-vs-natg and alpha-.75-vs-.5 contrasts are same-engine; the gain over canonical carries the engine caveat.
   It is +20 / -0 flips, far beyond engine noise seen so far, but no same-engine alpha 0 row exists (no baseline was
   rerun, per protocol).
2. A blend is not a better predictor: when mapped and native `k_g` disagree in direction, their average also has a
   smaller norm (softer global-layer attention). The realized relative error is exactly (1 - alpha) x the map's.
3. Oracle: the receiver prefills the whole context; never a deployable map.

**GPU hours** (GPUs 2,3). Two eval arms 19:07-19:32 in parallel (0.83); attn_out diagnostic 19:34-19:42 on GPU 2
(0.13). Total about **1.0 GPU h**; ~1.0 h wall including code.

**Artifacts (b300, pod-local).**
* Rows `/root/kvt/results/docmath@on/mapped/gemma-4-e4b__gemma-4-31b/{04eb2d80c142d20a,0e1afe08efa9e6bf}.jsonl` +
  `.scores/` (alpha .5 / .75).
* Logs `/root/kvt/fixg/r2/{eval_05,eval_075,aout}.log` (realized `k_g` error lines `[oracle_mix]`), scripts
  `/root/kvt/fixg/r2/*.sh`, analysis `/root/kvt/fixg/r2/analyze.txt`.
* Code: `configs/pipelines/fixg-r2-mix.toml`, `scripts/fixg_r2_aout.py`, oracle_mix in `kvt/{config,evals,maps,pipeline}`.
