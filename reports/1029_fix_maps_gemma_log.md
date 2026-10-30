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

## Round 3: norm audit + direction-vs-norm decomposition of the canonical map's `k_g` error (diagnostic)

**Question (user).** Is retrieval lost to key SIZE / sharpness or to key DIRECTION? And is there any norm bug ("no
weird norm fuckery")? Prediction (planner): mostly direction; norm and tau move attention < 30% of the gap.

**Knob (one).** Eval-time oracle swap op on the 31B's 10 global layers' cached RoPE-free `k_g` (canonical map
b8437603d47f1de5), per (token, head), with the same prompt's native `k_g` (k = native, k_hat = mapped; mapped rows
only, native head rows untouched, sliding `k_sw` / `v_sw` stay mapped):
`norm` k_hat |k| / |k_hat|; `dir` k |k_hat| / |k|; `norm_c` / `dir_c` the same on the parts minus the per-head native
mean mu (added back; mu over each build range, <= 8192 rows); `scale` tau k_hat, tau in {1.1, 1.25, 1.5}.
k_eq_v split: v = v_norm(k_g / w) is invariant to a per-(token, head) scale, so `norm` and `scale` change keys only;
`dir`, `dir_c` and also `norm_c` (its centering makes it not a pure per-token scale) change K and V.

**Held fixed (= R2 / natg protocol).** Map b8437603d47f1de5 (digest c9fc4926a5bb48a8), bf16; oracle slot `k_g` only;
HF engine, prefill_chunk 8192; docmath@on thinking on, budget_first 16384, no retry, seed 0, loop stop, temp 1.0 /
top_p .95 / top_k 64; pinned gemma-4-E4B-it @ ee0ef602, gemma-4-31B-it @ 842da379; the 60 screen-20 ids;
KVT_DURABLE=/root/kvt-fixg-durable.

**Code and checks** (785aad2b, 93c4d7bb). `JobConfig.oracle_op` (blend | norm | dir | norm_c | dir_c | scale) and
`oracle_tau` (scale only); `ArmId.native_op` / `native_tau`, keyed only when not blend / not 1.0; labels
`map:<name>+natk_g@norm|@dir|@norm_c|@dir_c|@x<tau>`; `MappedPrefix` -> `mapped_prefix(op=, tau=)` ->
`_put_native` -> `bridge._oracle_op` (fp32, per (token, head) from the slot's head_dim, eps 1e-6, cast back; never
divides by the norm weight). The `[oracle_mix]` realized-error log carries the op. CPU tests on the pod (14 pass in
`tests/evals/test_oracle_native_keys.py`): natg key still dcfba7d3da504962 (op None and "blend"), mix .5 / .75 keys
04eb2d80c142d20a / 0e1afe08efa9e6bf unchanged, every op key distinct; norm / dir / norm_c / dir_c on k_hat = native
give native; tau 1 is bitwise the map; |k'| = |k| (norm), = |k_hat| (dir); centered norms likewise.
Step-A script `scripts/fixg_r3_attn.py` (summary `scripts/fixg_r3_summarize.py`): builds each arm's prefix exactly as
the eval does (`MappedPrefix.build`), forwards the question rows, captures the global layers' post-q_norm post-RoPE
queries and full keys / values by wrapping the registered `kvt_gemma4` attention function (the model's attention runs
unchanged), and computes logits outside the model in fp32 per KV head. Queries come from each arm's own forward; the
native prefill + forward is the reference. The native 31B `k_g` capture is taken once per item and replayed for all
oracle arms. Gemma 4 global attention uses scaling 1.0, so logits are raw q.k.

### Mandatory norm audit (GPU measurements; the code-level audit found no bug, 19:35 steer)

20 docmath screen-20 items (every 3rd id: T 6.6k-97.9k; 8 / 5 / 7 items under 16k / 16k-64k / 64k+ tokens),
canonical map vs the native prefill, RoPE-free cached `k_g` of the context rows after the 11 native head rows, per
(token, head); pooled p10 / p50 / p90 over tokens x heads x items (4,096 sampled per item and layer), then per-layer
p50. mu = per-head native mean over the item's rows.

| canonical vs native | p10 | p50 | p90 | mean |
|---|---|---|---|---|
| total key norm ratio \|k_hat\| / \|k\| | .758 | .906 | 1.141 | .934 |
| centered key norm ratio \|k_hat - mu\| / \|k - mu\| | .734 | .907 | 1.207 | .953 |
| centered cosine | .157 | .600 | .799 | .535 |
| value norm ratio | .9996 | 1.000 | 1.0004 | 1.000 |
| value cosine | .338 | .668 | .824 | |

| layer | 5 | 11 | 17 | 23 | 29 | 35 | 41 | 47 | 53 | 59 |
|---|---|---|---|---|---|---|---|---|---|---|
| key norm ratio p50 | .93 | .93 | .90 | .84 | .79 | .84 | .85 | 1.07 | .94 | 1.19 |
| key norm ratio p10-p90 | .84-1.02 | .81-1.05 | .78-1.00 | .71-.93 | .68-.89 | .73-.97 | .74-.94 | .93-1.30 | .81-1.08 | 1.00-1.52 |
| centered norm ratio p50 | .92 | .95 | .91 | .83 | .77 | .83 | .84 | 1.10 | .94 | 1.32 |
| centered cosine p50 | .79 | .69 | .76 | .68 | .55 | .41 | .58 | .39 | .41 | .41 |
| value cosine p50 | .81 | .76 | .79 | .72 | .62 | .51 | .63 | .49 | .54 | .58 |
| rel `k_g` error | .62 | .71 | .66 | .75 | .84 | .95 | .86 | 1.08 | .95 | 1.08 |

* The per-head mean holds 17% of the native key energy (||mu||^2 T / ||k||^2 = .169), so the centered,
  token-specific part dominates; centering does not change the picture (centered ratio ~ total ratio).
* Norms are close: median ratio .91 (mean .93), from .79 (L29) to 1.19 (L59, mapped keys too LARGE). There is mild
  regression-to-the-mean shrink in layers 23-41, and over-size in 47 and 59. The planner's prior (E||k_hat||^2 =
  (1 - NRMSE^2)||k||^2) does not hold: at a relative error of .85 that would be a ratio of ~.53.
* Direction is far off: median centered cosine .60, and only ~.4 in layers 35, 47, 53, 59. The relative error of
  .85 is almost all angle.
* Values: |v| = sqrt(D) exactly (v_norm has no scale), so the value-norm ratio is 1 by construction; the value cosine
  (.67) tracks the key direction error.
* Global `k_norm` weights (suspect S1): every global layer's `k_norm.weight` is one constant per layer
  (.0601-.0654; q10 = q50 = q90 = max), min |w| .060, share |w| < .05 = 0. So `v_norm(k_g / w)` = `v_norm(k_g)`: the
  1/w division is a uniform scale that the RMSNorm cancels; there is no per-dimension amplification. S1 is ruled
  out. (A "renorm onto the k_norm manifold" k' = w v_norm(k_hat / w) is then just a per-(token, head) rescale to
  |k'| = w sqrt(D), the same family as `norm`.)
* Logit scale at the question rows (raw q.k over context positions, mean over layers): canonical RMS 3.73 / std 1.76
  vs native 3.76 / 2.04. Entropy: canonical 5.12 vs native 5.64 nats, i.e. canonical attention is NOT flatter overall;
  it is sharper because the native head rows absorb mass (head-row mass .284 vs native .148) while the mapped content
  gets less (mass on native's top-8 content positions after the head: .015 vs .082).
* No norm bug: the swaps reproduce their identities on GPU (norm: key ratio 1.000 [.9997, 1.0003]; dir: centered
  cosine .998 p50; natg rel error .001).

### Step A: attention at the docmath question rows per swap (same 20 items, no generation)

Per global layer, per question row and query head, vs the native forward; then means over rows, heads, items and the
10 layers. r = Pearson of logits over context positions; top-k ov = overlap of the top-k context positions; mass8 =
softmax mass (full causal set) on native's top-8 context positions (these include the native head / sink rows);
mass8x = mass on native's top-8 content positions after the head rows; TV = total variation to native's attention;
gap closed = (arm - canon) / (natg - canon). Native reference: entropy 5.64, mass8 .209, mass8x .082, head mass .148.
Run: GPU 2, 20:01-20:19 UTC (18 min).

| arm | changes | r | top-8 ov | top-32 ov | entropy | mass8 | gap mass8 | gap ov32 | mass8x | gap mass8x | head mass | TV | gap TV | rel `k_g` err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| canon | - | .555 | .390 | .222 | 5.12 | .264 | 0% | 0% | .015 | 0% | .284 | .558 | 0% | .849 |
| norm | K | .554 | .394 | .223 | 5.12 | .263 | +2% | +0% | .018 | +5% | .279 | .559 | -0% | .862 |
| norm_c | K, V | .552 | .396 | .229 | 5.26 | .251 | +22% | +2% | .020 | +9% | .262 | .558 | +0% | .856 |
| x1.1 | K | .553 | .383 | .219 | 4.99 | .263 | +3% | -0% | .021 | +12% | .276 | .568 | -3% | .888 |
| x1.25 | K | .550 | .364 | .213 | 4.81 | .254 | +18% | -2% | .032 | +34% | .255 | .593 | -12% | .961 |
| x1.5 | K | .537 | .319 | .197 | 4.50 | .232 | **+54%** | -5% | .052 | +74% | .212 | .654 | -33% | 1.114 |
| dir | K, V | **.888** | .542 | **.555** | 5.49 | .218 | **+77%** | **+69%** | .059 | **+88%** | .185 | **.326** | **+79%** | .174 |
| dir_c | K, V | .899 | .471 | .438 | 5.14 | .244 | +34% | +45% | .050 | +70% | .227 | .418 | +48% | .184 |
| natg | K, V | .914 | .695 | .704 | 5.60 | .204 | 100% | 100% | .065 | 100% | .164 | .266 | 100% | .001 |
| aoutg (R1 map) | - | .560 | .389 | .218 | 5.16 | .239 | +42% | -1% | .014 | -2% | .261 | .557 | +0% | .818 |

Per layer (top-32 overlap; canon / norm / x1.5 / dir / dir_c / natg):

| layer | 5 | 11 | 17 | 23 | 29 | 35 | 41 | 47 | 53 | 59 |
|---|---|---|---|---|---|---|---|---|---|---|
| canon | .33 | .17 | .23 | .25 | .25 | .19 | .22 | .17 | .17 | .24 |
| norm | .33 | .17 | .23 | .26 | .25 | .19 | .22 | .17 | .17 | .26 |
| x1.5 | .29 | .15 | .21 | .22 | .22 | .17 | .20 | .15 | .16 | .21 |
| dir | .61 | .62 | .70 | .53 | .56 | .49 | .52 | .49 | .52 | .53 |
| dir_c | .60 | .55 | .60 | .43 | .41 | .36 | .39 | .31 | .36 | .37 |
| natg | .68 | .83 | .85 | .72 | .66 | .65 | .68 | .73 | .68 | .55 |

Reading.
* Direction, not norm. Giving the mapped keys the native NORM (norm, norm_c) moves nothing: r .554 vs .555, top-32
  overlap +0-2% of the gap, TV unchanged. Giving them the native DIRECTION (dir) closes 69-88% of the gap on every
  attention measure, with r .888 vs natg .914. Its K error drops from .85 to .17 (all of it norm mismatch).
* Sharpening (tau) makes the mapped keys pull mass back from the head rows (head mass .284 -> .212 at x1.5, so mass8
  and mass8x rise), but onto the WRONG positions: top-k overlap and r fall and TV to native rises (-33% of the gap).
  mass8 (which includes the sink rows) therefore calls x1.5 a 54% gap-closer, while overlap / TV say it moves
  away from native. The plan's decision rule (mass8, >= 50%) selects x1.5 as the keys-only arm, so Step B tests that
  disagreement directly.
* `dir_c` is weaker than `dir`: it keeps the mapped centered norm, which is itself off in layers 47 / 59 (over-size)
  and 23-41 (shrink).
* R1's aoutg map did move `k_g` slightly (rel error .82 vs .85, same median cosine) but its attention is no closer to
  native (r .560, ov32 .218, TV .557); this explains its docmath tie.
* Decision (plan rule): best keys-only arm by mass8 gap = x1.5 (+54%, >= 50%); best direction arm = dir (+77%).
  Both pass the 50% bar, so both are generated, one per GPU.

### Engine control (main session's run; read, not rerun) and the branch taken

The canonical map on HF (`map:sup1k_tad_nu4_p128_tok+natk_g@1e-06`, numerically the plain map; result key
b7c38ff9e25b7dc6, log `/root/kvt/fixg/main/hfmap0.log`, scored 20:15 UTC): **.133** (.20 / .10 / .10), cap 0%,
loop 3%, think closed 97%, median 4,420 generated tokens. HF canon - vLLM canon (1990f8c611b643f6):
+.017 [-.050, +.100], n.s. (+3 / -2). HF canon - natg: -.317 [-.450, -.200]*. mix .5 - HF canon:
+.317 [+.200, +.433]* (+19 / -0), now a same-engine contrast.
So **Branch B (a real map gap; no vLLM engine bug)**. R2's gains over canonical now hold on one engine.

### Step B: docmath@on, 60 screen-20 items, HF engine (same engine as the control and natg)

Arms by the plan rule: `dir` (GPU 2, result key **7c7eed8b750b3eca**) and `x1.5` (GPU 3, **fa11df575b5609d4**),
direct `kvt step` eval + score with exact keys from `configs/pipelines/fixg-r3-op.toml`, no runner;
20:20-20:46 and 20:20-20:51 UTC. Realized `k_g` error (`[oracle_mix]`, first items): dir .17-.18, x1.5 1.11-1.13
(map .84-.86).

| arm | all | 0-16k | 16k-64k | 64k+ | cap % (16384) | loop % | think closed % | median gen tok |
|---|---|---|---|---|---|---|---|---|
| **dir** (7c7eed8b750b3eca, HF) | **.400** | .40 | .40 | .40 | 0 | 0 | 100 | 2,255 |
| **x1.5** (fa11df575b5609d4, HF) | **.233** | .35 | .20 | .15 | 0 | 0 | 100 | 3,746 |
| canonical, HF control (b7c38ff9e25b7dc6) | .133 | .20 | .10 | .10 | 0 | 3 | 97 | 4,420 |
| canonical, vLLM (1990f8c611b643f6) | .117 | .20 | .05 | .10 | 0 | 8 | 92 | 4,468 |
| mix .5 (04eb2d80c142d20a, HF) | .450 | .45 | .40 | .50 | 0 | 0 | 100 | 2,020 |
| natg (dcfba7d3da504962, HF) | .450 | .45 | .45 | .45 | 0 | 0 | 100 | 1,942 |
| source native (c7982aa23ede1924, HF) | .367 | .35 | .35 | .40 | 0 | 0 | 100 | 1,441 |
| receiver native (26b07726d542926f, vLLM) | .450 | .45 | .45 | .45 | 0 | 2 | 98 | 1,700 |
| no-context (712ab4792e6aeaf6, vLLM) | .050 | .00 | .00 | .15 | 0 | 0 | 100 | 6,624 |

No row of any arm reached max_new (cap 0% everywhere); loop stops are reported separately.

Paired 95% bootstrap CIs (10,000 resamples over items; * = excludes 0):

| contrast | all | 0-16k | 16k-64k | 64k+ | flips |
|---|---|---|---|---|---|
| **dir - HF canon** (same engine) | **+.267 [+.167, +.383]*** | +.20* | +.30* | +.30* | +16 / -0 |
| **x1.5 - HF canon** (same engine) | **+.100 [+.033, +.183]*** | +.15 n.s. | +.10 n.s. | +.05 n.s. | +6 / -0 |
| dir - x1.5 | +.167 [+.083, +.267]* | +.05 | +.20* | +.25* | +10 / -0 |
| dir - vLLM canon .117 (engine caveat) | +.283 [+.167, +.400]* | | | | +17 / -0 |
| x1.5 - vLLM canon .117 (engine caveat) | +.117 [+.050, +.200]* | | | | +7 / -0 |
| dir - natg | -.050 [-.133, +.017] | | | | +1 / -4 |
| x1.5 - natg | -.217 [-.333, -.100]* | | | | +1 / -14 |
| dir - mix .5 | -.050 [-.133, +.017] | | | | +1 / -4 |
| dir - source | +.033 [-.067, +.133] | | | | +6 / -4 |
| x1.5 - source | -.133 [-.250, -.033]* | | | | +2 / -10 |
| dir - receiver | -.050 [-.133, +.017] | | | | +1 / -4 |

**Verdict.** Both arms meet the WIN bar against the same-engine HF canonical control. **Direction is decisive.**
- `dir` (native direction, the map's own per-(token, head) norm): .400, +.267 [+.167, +.383]. It ties natg, mix .5,
  the receiver and the source, and gains in every bucket.
- `x1.5` (sharpening only, keys only, no native information): .233, +.100 [+.033, +.183]. That is exactly the bar,
  driven by the 0-16k bucket, and no bucket is significant on its own. It stays far below dir (-.167*), natg and the
  source.
- Giving the mapped keys the native NORM moves no attention measure (Step A), so norm was not generated.
- Reading (plan): "win only for dir / dir_c" would point to k_g capacity / nonlinearity in stage 2. Here a pure
  sharpening also gives a small win. Size/sharpness is a secondary, partial lever (about a third of dir's gain); the
  main loss is the direction of the global-layer keys.

**Proxy check.** By docmath the order is natg .450 > dir .400 > x1.5 .233 > canon .133.
- Mass on native's top-8 (mass8 gap 100 / 77 / 54 / 0%) and its sink-free variant (mass8x .065 / .059 / .052 /
  .015) rank all four arms in that order.
- Top-k overlap, Pearson r and TV rank dir correctly but put x1.5 BELOW canon (ov32 .197 vs .222, TV .654 vs .558).
- So retrieval mass on native's top positions tracks docmath here, where distribution similarity, KL and attn_out did
  not. Only two new arms test this, so it is thin evidence.

**Caveats.**
1. Oracle: `dir` uses the receiver's own prefill and is never deployable. `x1.5` uses no native information (it is
   tau x the map's keys on the 10 global layers) and is deployable as is. It ran through the oracle code path, which
   still prefills the receiver but does not use it.
2. The arms were chosen on the Step-A attention measures of 20 of the same 60 items. No docmath outcome was used in
   choosing them. The tau values were a fixed grid (1.1 / 1.25 / 1.5), and 1.5 is its edge.
3. x1.5 barely clears the bar (lower bound +.033; per bucket n.s.).

**Next (the user decides).**
- (a) Direction: a stage-2 objective or capacity aimed at the global-layer key direction, which no mean-error term has
  fixed. Candidates: a k_g-only MLP adapter (hidden ~256), or a per-(token, head) cosine / top-k attention-CE term on
  the 10 global layers. Step A says the target is centered cosine (median .60 now; dir reaches ~1). The global
  attention mass on native top positions is the proxy to watch.
- (b) Cheap and deployable: extend the tau grid past its edge (e.g. 2.0, 2.5) or use a per-layer tau, on the
  canonical map at eval time (x1.5 gave +.10, still rising in mass8x). This could be stacked onto (a) later.

**GPU hours** (GPUs 2, 3).
- Step-A smoke plus run on GPU 2: 19:57-20:00 and 20:01-20:19 (0.35 GPU h).
- Two eval arms in parallel: 20:20-20:46 and 20:20-20:51 (0.95 GPU h).
- Total about **1.3 GPU h**, about 1.1 h wall. GPUs 2 and 3 are left free with no processes.

**Artifacts (b300, pod-local; rows also in /root/kvt-fixg-durable).**
* Rows: `/root/kvt/results/docmath@on/mapped/gemma-4-e4b__gemma-4-31b/{7c7eed8b750b3eca,fa11df575b5609d4}.jsonl`
  plus `.scores/` (dir / x1.5).
* Step A: `/root/kvt/fixg/r3/stepA.jsonl` (per item, arm and layer: metrics plus audit quantiles),
  `stepA_summary.txt`, `stepA.log`, `smoke.{jsonl,log}`.
* Analysis: `/root/kvt/fixg/r3/{analyze.txt,control_analyze.txt}`; logs `eval_{dir,x1.5}.log`; scripts `*.sh`.
* Code: `kvt/{config,evals,maps,pipeline}` (oracle_op / oracle_tau), `scripts/fixg_r3_attn.py`,
  `scripts/fixg_r3_summarize.py`, `configs/pipelines/fixg-r3-op.toml`, tests in
  `tests/evals/test_oracle_native_keys.py`.

## Round 4: map-side gain on the canonical map's mapped `k_g` rows, decoded on vLLM (P10, steer 21:00)

**Plan.** Take the canonical map `sup1k_tad_nu4_p128_tok` (run key b8437603d47f1de5, digest c9fc4926a5bb48a8) and
multiply its mapped k_g rows on the 31B's 10 global layers (5, 11, ..., 59) by a scalar tau in {1.25, 1.5, 2.0}. The
gain is applied map-side at prefix build, on mapped rows only, before the native head/sink rows are swapped in. No
receiver change, no native prefill, no training. docmath@on on the 60 screen-20 items, decoded on the gemma-4-31b vLLM
server (the pair's engine), against the existing vLLM canonical rows 1990f8c611b643f6 (.117). No baseline rerun.

**Knob.** One map-side knob, the gain tau on the mapped k_g slot (3 settings). Held fixed = the canonical vLLM rows:
map b8437603d47f1de5 bf16; vLLM server gemma-4-31b-b300 (:8102, GPU 3); docmath@on thinking on, budget_first 16384,
no retry, seed 0, loop stop, temp 1.0 / top_p .95 / top_k 64; pinned gemma-4-E4B-it @ ee0ef602, gemma-4-31B-it @
842da379; the same 60 ids; KVT_DURABLE=/root/kvt-fixg-durable.

**Code** (commit 875e9cbb).
- `JobConfig.map_gain` / `map_gain_slots` (valid: gain > 0, slots non-empty iff gain != 1; mutually exclusive with
  `oracle_native`). `ArmId.map_gain` / `map_gain_slots`, keyed (`arm_fields`) only when gain is not None / 1.0. Label
  `map:<name>*k_g@x1.5`. Planned and passed through dag / steps / arms into `MappedPrefix` (build and pieces).
- `kvt.maps.bridge._apply_gain`: `(x.float() * tau).to(x.dtype)` per layer tensor of the named slots, applied right
  after `_kept_mapped` in both build paths (one-shot `mapped_cache`, used by HF and `pieces`; streamed
  `mapped_prefix`, used by the vLLM export), i.e. before `_put_head`. RoPE is a rotation, so scaling RoPE-free k_g
  scales every q.k logit by tau; the derived v = v_norm(k_g / w) is scale-invariant, so values are unchanged.
- CPU tests (tests/evals/test_oracle_native_keys.py, 18 pass): keys unchanged for vLLM canonical 1990f8c611b643f6,
  natg dcfba7d3da504962, R2 mixes 04eb2d80c142d20a / 0e1afe08efa9e6bf, R3 dir 7c7eed8b750b3eca / x1.5
  fa11df575b5609d4; gain keys distinct per tau; on a toy slot the gain scales only the named slot's mapped rows and
  leaves the head rows and other slots bitwise untouched; gain None / 1.0 is bitwise the map. The wider suites
  (tests/evals, config, pipeline) show the same failures as the base commit (unset KVT_HOT, stale golden keys), plus
  the same KVT_HOT layout failure for the three new pipeline files.
- Result keys: x1.25 f20d8c068185c1c5, x1.5 32727446ee0f66c7, x2 1951648356063d80. The plain arm planned from the same
  configs keeps the canonical key (unit-tested).

**GPU smoke** (scripts/fixg_r4_smoke.py, GPU 2, 3 min; items complong-test-1168 T 2270 and complong-test-270 T 78105).
Built plain / gain 1.5 (one-shot) / gain 1.5 streamed in 8192-token ranges (the export path) / R3 oracle scale 1.5,
and read the cached keys and values back from a one-token question forward.
- RMS(k_gain) / RMS(k_plain) on the mapped rows of every global layer: 1.49998-1.49999 (one-shot), 1.4998-1.5002
  (streamed).
- Head rows (11): max |diff| 0 vs plain, in every arm. **R3's oracle scale also left head rows unscaled** (it ran
  in `_put_native`, before `_put_head`), so R3 x1.5 and R4 x1.5 have the same semantics.
- gain 1.5 vs R3 oracle x1.5 keys: bitwise equal (short item), rel diff 2e-5 (long item).
- Values on global layers vs plain: rel diff .003 (bf16 rounding of the scaled key before v_norm).
- Sliding layers: rel diff .013-.019 vs plain, the same value for the gain and the oracle arm; the windowed cache
  includes the question token's own row, whose hidden state changes with the global-layer attention. Streamed vs
  one-shot differs by 1-3% (range-wise build noise), as for every streamed build.

**Eval** (vLLM, GPU 2 export + GPU 3 server; /root/kvt/fixg/r4/eval.sh, x1.5 21:09-21:23, x2 21:23-21:36, x1.25
21:36-21:50). Injection verified for every arm: external_prefix_cache_hits_total 0 -> 2.50M -> 5.00M -> 7.50M.

docmath@on, n=60, all arms vLLM (score, by bucket 0-16k / 16k-64k / 64k+, cap % at 16384 with no loop, loop %,
think closed %, median generated tokens):

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok |
|---|---|---|---|---|---|---|---|---|
| canonical (1990f8c611b643f6) | .117 | .20 | .05 | .10 | 0 | 8 | 92 | 4468 |
| **x1.25** (f20d8c068185c1c5) | **.317** | .30 | .30 | .35 | 0 | 5 | 95 | 4200 |
| x1.5 (32727446ee0f66c7) | .250 | .25 | .30 | .20 | 0 | 5 | 95 | 4962 |
| x2 (1951648356063d80) | .017 | .05 | .00 | .00 | 0 | 7 | 90 | 5332 |
| aoutg R1 (context only) | .100 | .20 | .05 | .05 | 2 | 3 | 95 | 4932 |

Paired 95% bootstrap CIs (10,000 resamples; * excludes 0), won / lost items:
- x1.25 - canonical: **+.200 [+.100, +.317]*** (+13 / -1); by bucket +.10 [-.10, +.30], +.25 [+.10, +.45]*,
  +.25 [+.05, +.45]*
- x1.5 - canonical: **+.133 [+.017, +.250]*** (+11 / -3); by bucket +.05, +.25 [.00, +.50], +.10 (n.s.)
- x2 - canonical: **-.100 [-.183, -.033]*** (+0 / -6)
- x1.5 - x1.25: -.067 [-.183, +.050] (+5 / -9), n.s.
- x2 - x1.5: -.233 [-.350, -.117]*; x2 - x1.25: -.300 [-.417, -.183]*
- Context only (other engines / earlier rows): x1.25 - source (HF rows) -.050 [-.167, +.050]; x1.25 - receiver
  -.133 [-.250, -.017]*; x1.5 - source -.117 [-.250, +.017]. The separate HF set (R3: x1.5 .233 vs HF canonical
  .133) is not compared across engines.

Loop stops in the 64k+ bucket: canonical 20%, x1.25 0%, x1.5 15%, x2 5%. No row reached max_new without a loop.

**Verdict: WIN, robust by the plan's rule.** The best tau, 1.25, scores .317 vs .117 on the same engine, +.200
[+.100, +.317], 13 items won and 1 lost; its neighbour 1.5 also clears the bar (+.133 [+.017, +.250]) with the same
sign. The HF x1.5 signal replicates on vLLM (+.133 here vs +.100 on HF). The dose curve is an inverted U: 1.25 >= 1.5
(n.s. between them) >> 1.0 and 2.0, and 2.0 collapses below canonical (.017, -.100*). x1.25 ties the source (-.050
n.s.) and stays below the receiver (-.133*).

**Reading (P9/P10, GLM question).** H-scale holds in part: the canonical map's global-layer logits are too flat
against the native sink/head rows (R3: sink mass .284 vs native .148), and a uniform gain of 1.25 lifts docmath from .117 to .317 on
vLLM with no native information (natg .450 is an HF row, so no gap share is claimed across engines). The peak sits at or below 1.25:
R3's Step A put x1.25 at only +18% of the mass-on-native-top-8 gap and x1.5 at +54%, yet x1.25 scores at least as well
on docmath, so that proxy overstates the benefit of sharper attention past ~1.25 (x2 over-concentrates on wrong
positions). Direction remains the larger lever (R3 dir .400 HF, gain .317 here), so the gap that is left is the
token-specific key direction. For the GLM question (hypothesis, untested): a missing logit scale on top of a mostly-right direction is a
cheap failure mode for a linear map fit by mean-error terms (MSE shrinks the predicted keys toward the mean, which
flattens the logits); GLM's maps reach k NRMSE .155-.175, where that shrinkage is small.

**Caveats.**
1. Three tau values on one 60-item screen; tau was not selected on held-out generic val loss, so the best-of-three
   (x1.25) carries a mild selection effect. x1.5 was fixed in advance by the HF result and also wins on its own.
2. The optimum may be below 1.25 (1.1 not evaluated); per-layer optima are unknown.
3. Engine: every arm here and the canonical rows are vLLM. Source rows are HF (context only).

**GPU hours** (GPUs 2, 3): smoke 0.05 GPU h; vLLM server on GPU 3 21:05-21:51 plus exports on GPU 2 21:09-21:50,
about 1.5 GPU h; about 1 h wall. The vLLM server is stopped; GPUs 2 and 3 are free with no processes left.

**Artifacts (b300, pod-local; rows also in /root/kvt-fixg-durable).**
* Rows: `/root/kvt/results/docmath@on/mapped/gemma-4-e4b__gemma-4-31b/{f20d8c068185c1c5,32727446ee0f66c7,
  1951648356063d80}.jsonl` plus `.scores/` (x1.25 / x1.5 / x2).
* `/root/kvt/fixg/r4/{smoke.jsonl,smoke.log,smoke.sh,eval.sh,eval.log,vllm_start.log,analyze.txt,context_analyze.txt}`.
* Code: `kvt/{config,evals,maps,pipeline}` (map_gain), `scripts/fixg_r4_smoke.py`,
  `configs/pipelines/fixg-r4-gain{125,150,200}.toml`, tests in `tests/evals/test_oracle_native_keys.py`.

## Round 5 (R5g): residual MLP on the canonical map's `k_g`, trained on generic data only (user override 21:45, hard rule 22:40)

**Plan.** Keep the canonical map `sup1k_tad_nu4_p128_tok` (run key b8437603d47f1de5, digest c9fc4926a5bb48a8) frozen
and add a residual MLP to its `k_g` maps on the 31B's 10 global layers (5, 11, ..., 59): y = W0 x + MLP(x), with the
same input x the canonical map feeds `k_g` (d_in 13312; 14848 at L59). Loss: plain `k_g` MSE on the residual
(native - canonical), no KL. **Training data: only the canonical stage-1 pool `generic-mix-v4-gemma4`**, the exact
DocSet stage 1 used (200 train + 32 select docs of 32,768 tokens, 6 families). Early stopping on held-out NRMSE over the
32 select docs. No DocMath or other benchmark document touches any fitted parameter. The overlay is attached at eval
time through `kvt.maps.overlay` (`JobConfig.map_overlay`). docmath@on on the 60 screen-20 items, decoded on the
gemma-4-31b vLLM server, against the existing vLLM canonical rows 1990f8c611b643f6 (.117). No baseline rerun.

**Knob.** One: a `k_g`-only residual MLP (nonlinearity) on the frozen canonical map, fitted on the generic stage-1 pool.
Relative to the killed in-domain R5 code only the document source changes. Held fixed = the canonical vLLM rows: map
b8437603d47f1de5 bf16, all sliding slots (`k_sw` / `v_sw`) and the W0 of `k_g` unchanged; vLLM server gemma-4-31b-b300
(:8102, GPU 3); docmath@on thinking on, budget_first 16384, no retry, seed 0, loop stop, temp 1.0 / top_p .95 / top_k
64; pinned gemma-4-E4B-it @ ee0ef602 and gemma-4-31B-it @ 842da379; the same 60 ids; KVT_DURABLE=/root/kvt-fixg-durable;
no map_gain (tau 1.0; the R4 x1.25 win is not stacked).

**Deviations.**
1. MLP architecture = the committed `scripts/fixg_r5_mlp.py` (1 hidden layer, width 4096, exact-erf GELU, zero-init
   last layer), not the steer sketch's 2 hidden layers (the override says reuse the committed code).
2. Stride 8 on every doc (train and select). Disk allowed it (877 GB free after the deletion below), so the
   stride-16 fallback was not needed. The canonical stage-1 moments used stride 16 on the train docs.
3. Deleted the killed in-domain R5 **train-split** captures (640 files, 237 GB in /root/kvt/fixg/r5/data). The user
   ruled that run killed and allowed deleting obsolete data. The 8 held-out DocMath docs (80 files) and their
   docs.json were kept for the diagnostic.
4. GPU-first: no GPU work could start before the capture code existed (about 20 min of code after the pre-flight).

**Code** (commit c8f6620f; 4c9c4dcf pushed first). `scripts/fixg_r5_mlp.py`:
- `--root` (default /root/kvt/fixg/r5g) replaces the module ROOT everywhere; `--stride` (default 8) replaces STRIDE.
- `select_pool`: `config_context` -> `fit_inputs` -> `stage1_docs(fi.method.stage1.docs, ...)` plus `raw_prefix`.
  Asserts 200 train / 32 select, every doc opens with the prefix ([2] = BOS), pool generic-mix-v4-gemma4, and
  ds.sha == fi.docs.sha == the stats record's docs_sha (6a6a4d28644c7945: **92677ed4c4ba7464**, equal). Writes
  <root>/docs.json (id, family, T, split, sha, prefix). Families: chat 38, multichat 38, code / dialogue / puzzle / web 39
  each; T = 32,768 for every doc.
- `capture`: a pool branch re-resolves the DocSet in-process and builds
  `MappedPrefix(ids=doc.ids, head=prefix, native=("k_g",)).build(dec, 8192)`; keeps rows idx >= len(prefix) with
  (idx - h0) % stride == 0. Rest unchanged.
- `train --diag-root /root/kvt/fixg/r5`: canonical / ridge linear refit / MLP / folded-bf16 MLP errors (uncentered and
  centered) on the 8 already-captured DocMath held-out docs. Reported only; never used for fitting or selection. The
  ridge Wl is kept alive until the diag is computed. Selection and hyperparameters as committed (lr 1e-3, wd 1e-4, bs
  8192, warmup 200, 30 epochs max, eval every 250 steps, patience 6, center 1).
- `gate --root --diag-root`: realised `k_g` error through the real build, canonical vs overlay, on 2 generic select
  docs and on the mid and longest DocMath diag docs; one-shot vs streamed build on the shortest DocMath diag doc.
- `configs/pipelines/fixg-r5g-kgmlp.toml` = fixg-r5-kgmlp.toml with map_overlay = /root/kvt/overlays/
  gemma-4-e4b__gemma-4-31b/kgmlp_generic.safetensors. Planned from it: the plain arm keys to **1990f8c611b643f6**
  (unchanged), the overlay arm `map:sup1k_tad_nu4_p128_tok+kgmlp@71ede71e` to **7d25357d61425991**.
- CPU: py_compile OK; tests/evals/test_oracle_native_keys.py passes (21 tests, on the pod).

**Capture** (GPUs 2, 3, 22:29-22:51 UTC, 2 shards, 116 docs each; about 8.5 s build per 32k doc after a 2.5 min load):
232 docs x 4,096 kept rows x 10 layers, bf16, 321 GB under /root/kvt/fixg/r5g/data. Canonical subsampled `k_g` error
per doc (mean over the 10 layers): .778 overall; chat .713, puzzle .746, dialogue .766, web .789, multichat .825, code
.832. That is below DocMath's .82-.87, as expected.

**Train** (GPU 2: layers 5/17/29/41/53, GPU 3: 11/23/35/47/59; 22:51-22:55, 33-53 s per layer). 819,200 train rows and
131,072 select rows per layer. Per-layer relative `k_g` error, uncentered / centered:

| layer | best step (epoch) | select: canonical | select: generic linear refit | select: generic MLP | MLP vs canon (rel) | MLP vs linear (rel) | DocMath diag: canonical | diag: linear | diag: MLP |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 2000 (20) | .562 / .586 | .465 / .485 | .430 / .448 | -23% | -7.5% | .605 / .638 | .519 / .548 | .492 / .519 |
| 11 | 2000 (20) | .611 / .659 | .481 / .519 | .459 / .495 | -25% | -4.6% | .690 / .776 | .571 / .642 | .567 / .637 |
| 17 | 1500 (15) | .583 / .619 | .498 / .529 | .488 / .519 | -16% | -1.8% | .641 / .688 | .560 / .601 | .561 / .602 |
| 23 | 500 (5) | .678 / .729 | .601 / .646 | .601 / .646 | -11% | 0% | .725 / .788 | .658 / .715 | .662 / .719 |
| 29 | 500 (5) | .778 / .831 | .692 / .740 | .694 / .741 | -11% | +0.2% | .822 / .891 | .740 / .803 | .744 / .807 |
| 35 | 500 (5) | .898 / .954 | .729 / .775 | .731 / .777 | -19% | +0.3% | .939 / 1.014 | .781 / .844 | .784 / .847 |
| 41 | 500 (5) | .792 / .838 | .671 / .711 | .673 / .713 | -15% | +0.3% | .849 / .909 | .730 / .782 | .733 / .785 |
| 47 | 500 (5) | .985 / 1.062 | .655 / .706 | .654 / .704 | -34% | -0.2% | 1.063 / 1.182 | .717 / .797 | .717 / .798 |
| 53 | 500 (5) | .905 / .992 | .672 / .736 | .673 / .737 | -26% | +0.1% | .946 / 1.056 | .733 / .818 | .736 / .821 |
| 59 | 500 (5) | 1.056 / 1.262 | .529 / .632 | .525 / .627 | -50% | -0.7% | 1.084 / 1.368 | .564 / .712 | .565 / .713 |
| **mean** | | **.785 / .853** | **.599 / .648** | **.593 / .641** | **-24%** | **-1%** | **.836 / .931** | **.657 / .726** | **.656 / .725** |

The folded bf16 overlay (what the eval runs) equals the fp32 MLP to 4 digits on every layer. The DocMath diag covers
the 8 held-out docs, 86,238 rows, T 11.8k-90k; the per-doc MLP error is flat in T (e.g. L5 .501 at 11.8k, .487 at 90k).

**Fold** (`kgmlp_generic.safetensors`, sha **71ede71e79751c4a**): 658.5 M fp32 parameters, 2.63 GB, 10 layers. Copied to
/root/kvt/overlays/gemma-4-e4b__gemma-4-31b/kgmlp_generic.safetensors. MACs per token: MLP 0.659 G vs the whole
canonical map 5.157 G (+12.8%).

**Gate** (GPU 2, 22:56-23:01, 312 s). Realised `k_g` error through the real build, every document row, mean over the 10
global layers, canonical -> overlay:
- generic select docs: web-33~656 .780 -> .607; code-36~96 .822 -> .626
- DocMath diag docs: complong-testmini-201 (T 46k) .844 -> .661; complong-test-464 (T 90k) .821 -> .644. That moves
  toward the R2 knee (~.43-.5) but stops well short of it; in R2, blend alpha .5 = .425 recovered natg.
- Per layer on the 90k doc: canonical .60/.68/.62/.70/.81/.92/.84/1.03/.94/1.07, overlay
  .49/.56/.54/.64/.73/.77/.72/.71/.73/.56.
- Builds (complong-test-248, T 11.8k): head rows (11) bitwise native in the one-shot and streamed overlay builds; all
  50 sliding layers' keys and values bitwise equal to canonical in the one-shot build. Streamed vs one-shot global
  keys rel diff .013-.023, the same range-wise build noise seen in R4 (1-3%); streamed sliding keys also differ by
  build noise, as for every streamed build. Overlay vs canonical global keys differ by .42-.76 relative.
- The skip-eval rule did not trigger: the held-out improvement is >= 11% on every layer and the gate shows no bug.

**Eval** (vLLM; export on GPU 2, server gemma-4-31b-b300 on GPU 3; /root/kvt/fixg/r5g/eval.sh, 23:01-23:17 UTC).
Injection verified: external_prefix_cache_hits_total went from 0 to 2.50M. Result key **7d25357d61425991**.

docmath@on, n=60, all arms vLLM. Columns: score, by bucket 0-16k / 16k-64k / 64k+, cap % (rows at 16384 with no loop),
loop %, think closed %, median generated tokens:

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok |
|---|---|---|---|---|---|---|---|---|
| canonical (1990f8c611b643f6) | .117 | .20 | .05 | .10 | 0 | 8 (64k+: 20) | 92 | 4468 |
| **+kgmlp generic** (7d25357d61425991) | **.117** | .15 | .05 | .15 | 0 | 5 (64k+: 10) | 95 | 6876 |
| R4 x1.25 (context only, same engine) | .317 | .30 | .30 | .35 | 0 | 5 | 95 | 4200 |
| R1 aoutg (context only, same engine) | .100 | .20 | .05 | .05 | 2 | 3 | 95 | 4932 |

Paired 95% bootstrap CIs (10,000 resamples; * excludes 0), won / lost items:
- kgmlp - canonical: **+.000 [-.100, +.083]** (+4 / -4); by bucket -.050 [-.250, +.150], .000 [.000, .000],
  +.050 [-.100, +.200]
- context only: kgmlp - x1.25 -.200 [-.317, -.083]* (+2 / -14); kgmlp - aoutg +.017 [-.067, +.100] (+4 / -3)

**Norm / direction check** (no generation, GPU 2, 1 min; /root/kvt/fixg/r5g/norm_diag.txt). Uses the captured held-out
rows: RMS of the predicted `k_g` over native, centered RMS ratio, and median per-row cosine after centering on the
native mean, canonical -> overlay, mean over the 10 global layers:
- generic select docs: RMS .958 -> .838; centered .903 -> .802; centered cosine .656 -> .799
- DocMath diag docs: RMS .945 -> .801; centered .893 -> .764; centered cosine .574 -> .708. The late layers
  (35-59) move most: cosine .38-.43 -> .56-.73, centered RMS .79-1.12 -> .64-.80.

**Verdict: TIE.** docmath@on .117 vs canonical .117 on the same engine, +.000 [-.100, +.083], 4 items won and 4 lost;
no bucket moves. It is not a win by the plan's rule.

**Secondary readings.**
- Reconstruction: the overlay cuts held-out `k_g` NRMSE on the generic select docs by 24% relative (.785 -> .593),
  >= 11% on every layer. But **the generic linear refit does almost the same (.599)**. The nonlinearity adds about 1%
  on average: 7.5% / 4.6% / 1.8% at L5 / L11 / L17, nothing at L23-L59, where early stopping picked step 500. So the
  "nonlinearity confirmed" reading fails. What the overlay delivers is mostly a linear refit of `k_g` to plain MSE,
  on top of a canonical map whose stage 2 optimised KL, not `k_g` error.
- Transfer: the generic fit does transfer to DocMath prompts. The diag error falls .836 -> .656, realised through the
  real build .82-.84 -> .64-.66. The killed in-domain diagnostic reached .35-.40 at L5/L11; generic reaches .49/.57.
  The diag error stays above the R2 knee: alpha .5 (error .425) recovered natg, and no dose point between .425 and
  .85 was ever evaluated.
- Proxy/eval disagreement: a 22% lower realised `k_g` error on DocMath prompts and a clearly better key direction
  (centered cosine .57 -> .71) leave docmath unchanged. The norm check shows why this need not be a contradiction. The
  MSE fit shrinks the keys (RMS .945 -> .801, centered .893 -> .764), which flattens the global-layer logits. R4 showed
  that logit scale is a large lever in the other direction (x1.25: +.200*). The direction gain and the scale loss
  could cancel. This is a hypothesis; the run does not separate the two.
- Generation: median generated tokens rose (6876 vs 4468) while loop stops fell (5% vs 8%), so the model thinks longer
  without scoring better.

**Next (user decides; one knob each).**
1. Most informative, cheap, generic: the R5g overlay plus a per-layer gain that restores the native key RMS, with the
   gain computed on the generic select docs only (RMS(native) / RMS(overlay), about 1.05-1.3 per layer). Or the
   overlay plus the fixed R4 x1.25. Either one separates direction from scale. No training needed.
2. A dose point between the canonical map and R2 alpha .5 (alpha .25: error about .64, the overlay's level, but along
   the native direction with norms preserved). It shows whether .64 is simply above the knee.
3. If direction has to go further: more source information (R6 context / conv taps) rather than nonlinearity, since
   the MLP adds about 1% over linear on generic data.

**GPU time** (GPUs 2, 3; 22:26-23:20 UTC, about 1 h wall): capture 2 x 22 min, train 2 x 4 min, gate 5 min, vLLM server
plus export 16 min x 2, norm check 1 min. About 1.4 GPU h. The vLLM server is stopped; GPUs 2 and 3 are free with no
processes left.

**Artifacts (b300, pod-local).**
* Rows: `/root/kvt/results/docmath@on/mapped/gemma-4-e4b__gemma-4-31b/7d25357d61425991.jsonl` plus `.scores/` (also in
  /root/kvt-fixg-durable).
* Overlay: `/root/kvt/overlays/gemma-4-e4b__gemma-4-31b/kgmlp_generic.safetensors` (= /root/kvt/fixg/r5g/overlay/
  71ede71e79751c4a.safetensors), plus per-layer `/root/kvt/fixg/r5g/mlp/L*.pt`.
* `/root/kvt/fixg/r5g/{docs.json, capture_*.jsonl/.log, train_g2/g3.jsonl/.log, train_summary.txt, fold.txt,
  gate.jsonl/.log, eval.sh, eval.log, vllm_start.log, analyze.txt, norm_diag.txt, *.sh}`; captures
  `/root/kvt/fixg/r5g/data` (321 GB, recomputable in about 22 min on 2 GPUs).
* Doc list in the repo: `reports/1029_fix_maps_gemma_r5g_docs.json` (232 pool doc ids, splits, sha 92677ed4c4ba7464).
* Code: `scripts/fixg_r5_mlp.py` (select_pool, pool capture, diag, gate), `configs/pipelines/fixg-r5g-kgmlp.toml`.

## Round 6 (fixg R6): the R5g generic overlay at matched per-layer key RMS (vs canonical x1.25)

**Pre-registration (written 23:30 UTC, before any R6 eval row exists).**
- Arm: the R5g generic overlay (kgmlp_generic, sha 71ede71e79751c4a; trained only on the generic-mix-v4-gemma4 stage-1
  pool) on the canonical map sup1k_tad_nu4_p128_tok (b8437603d47f1de5), then a per-layer map-side gain g_l on the
  mapped k_g rows of each global layer. Head/sink rows stay native and unscaled; values are unchanged (k_eq_v scale
  invariance).
- Gains are fixed by construction, measured ONLY on the 32 generic select docs (split heldout of
  /root/kvt/fixg/r5g/docs.json, 131,072 rows per layer, stride 8): g_l = 1.25 * RMS(canon_l) / RMS(overlay_l), with the
  overlay applied as the eval does (bf16 W0 x + res(x, bf16)). No DocMath data touches them.
  `scripts/fixg_r5_mlp.py gains` -> /root/kvt/fixg/r6/gains.json (pipeline values rounded to 4 decimals):

  | layer | 5 | 11 | 17 | 23 | 29 | 35 | 41 | 47 | 53 | 59 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | RMS canon / native | .949 | .969 | .931 | .877 | .819 | .874 | .865 | 1.070 | .973 | 1.251 |
  | RMS overlay / native | .938 | .927 | .912 | .835 | .765 | .744 | .788 | .802 | .789 | .877 |
  | g_l | 1.2640 | 1.3068 | 1.2763 | 1.3124 | 1.3384 | 1.4679 | 1.3721 | 1.6676 | 1.5422 | 1.7830 |

  They match norm_diag.txt's select rows (1.265 / 1.307 / 1.276 / 1.313 / 1.338 / 1.468 / 1.372 / 1.668 / 1.541 / 1.783).
- One-knob control: canonical x1.25 on vLLM (f20d8c068185c1c5, .317). Same key scale per layer on generic data; the arm
  differs only in key direction (generic select centered cosine .66 -> .80).
- Decision rule: WIN = arm - x1.25 >= +.10 with the paired 95% bootstrap CI (10,000 resamples) lower bound > 0, on
  'all' of the 60 docmath@on screen-20 items, vLLM. Clearly above canonical (.117) but n.s. vs x1.25 = TIE vs the
  control (direction refitting adds nothing beyond the gain). Any n.s. difference is a tie. Buckets are description.
- Convention: `map_gain_layers` (JobConfig / ArmId) requires map_gain 1.0 (unset); listed layers are scaled by their
  gain, unlisted layers stay unscaled. The overlay is applied first, then the gain: k_g = g_l * (W0 x + MLP(x)).

**Code** (commits e22d4b12, ba9b7424): `JobConfig.map_gain_layers` / `ArmId.map_gain_layers` (keyed only when set, as
sorted [layer, gain rounded to 4 decimals]; label `map:<name>+kgmlp@<sha8>*k_g@xL<hash6>`, here `@xLd14151`);
overlay and gain now compose (arms.py applies the overlay, then the gain, instead of the old elif chain);
`bridge._apply_gain` takes per-layer gains in the same place as before (after `_kept_mapped`, which already holds
W0 x + MLP(x), before `_put_head`), in both the one-shot and the streamed (vLLM export) build. CPU tests: 25 pass in
tests/evals/test_oracle_native_keys.py, including the 10 old keys unchanged (1990f8c611b643f6, dcfba7d3da504962,
04eb2d80c142d20a, 0e1afe08efa9e6bf, 7c7eed8b750b3eca, fa11df575b5609d4, f20d8c068185c1c5, 32727446ee0f66c7,
1951648356063d80, 7d25357d61425991), a per-layer gain scaling only the named layers / slot with head rows native, and
overlay + gain = g * (W0 x + MLP(x)). The plain arm plans to the same logical key in the r4 / r5g / r6 pipelines.

**GPU smoke** (GPU 2, items T 2270 and 78105; `scripts/fixg_r6_smoke.py`, /root/kvt/fixg/r6/smoke.jsonl):
- RMS(arm) / RMS(overlay) on the mapped rows equals g_l on every global layer (max rel error 3.4e-4), in the one-shot
  and the streamed build.
- Head rows bitwise equal to the overlay arm and to native. Sliding layers bitwise equal to the overlay arm except the
  question token's own row. Global values differ from the overlay arm by .003 rel (bf16; v is scale-invariant).
- Streamed vs one-shot global keys: .009-.022 rel (the usual 1-3% build noise).
- Realised mapped-key RMS vs native on these two DocMath prompts (mean over the 10 global layers): arm 1.136 / 1.159,
  canonical x1.25 1.183 / 1.184, overlay alone .794 / .811. So on DocMath the matched arm sits about 3-4% below the
  control's key scale (per layer arm / x1.25 .915-1.005); the match is exact only on the generic select docs, by
  design.

**Eval** (vLLM gemma-4-31b-b300 on GPU 3, export on GPU 2; 23:36-23:48 UTC; result key 025eeb89a843f935; its header
carries map_overlay 71ede71e79751c4a, map_gain_slots [k_g] and the 10 map_gain_layers). Injection verified:
external_prefix_cache_hits_total 0 -> 2.50M.

docmath@on, n=60, all arms on vLLM. Score (0-16k / 16k-64k / 64k+); cap % (at 16384, no loop); loop %; think closed %;
median generated tokens.

| arm | all | buckets | cap | loop | think closed | median tok |
|---|---|---|---|---|---|---|
| **R6 overlay + matched gains** (025eeb89a843f935) | **.417** | .45 / .40 / .40 | 0 | 0 | 100 | 3706 |
| canonical x1.25 (f20d8c068185c1c5), control | .317 | .30 / .30 / .35 | 0 | 5 | 95 | 4200 |
| canonical (1990f8c611b643f6) | .117 | .20 / .05 / .10 | 0 | 8 | 92 | 4468 |
| R5g overlay, tau 1 (7d25357d61425991) | .117 | .15 / .05 / .15 | 0 | 5 | 95 | 6876 |

Paired 95% bootstrap CIs (10,000 resamples; * = excludes 0), items won / lost:
- **R6 - x1.25 (one-knob control): +.100 [+.017, +.200]* (+7 / -1)**; by bucket +.15 [.00, +.30], +.10 [.00, +.25],
  +.05 [-.10, +.25] (all n.s.)
- R6 - canonical: +.300 [+.183, +.417]* (+18 / -0)
- R6 - R5g overlay at tau 1: +.300 [+.167, +.433]* (+20 / -2)
- Context only (rows from earlier rounds; source and natg are HF rows): source .367, receiver .450, natg .450.
  R6 - source +.050 [-.067, +.167]; R6 - receiver -.033 [-.133, +.067]; R6 - natg -.033 [-.117, +.050] (all n.s.).

**Verdict: WIN by the pre-registered rule, exactly at the bar.** The arm minus the control is +.100 (the bar is
>= +.10) with the CI lower bound +.017 > 0. The R5g hypothesis holds: the generic MSE fit's better key direction was
being cancelled by its key shrink. With the shrink undone to the control's per-layer key scale (measured on generic
data only), the direction gain shows. The arm ties the source and the receiver (both n.s.) and has no loop stops or caps
on any bucket. Caveats:
- The margin over the control is at the threshold, on one 60-item screen (n=60 detects about .15-.19 at paired SE
  about .055). The control x1.25 was the best of three taus picked on these same items, which biases the contrast
  against the arm, not for it. A disjoint-item replication is the user's call.
- On DocMath prompts the matched arm's key RMS sits 3-4% below the control's (smoke: per-layer arm / x1.25
  .915-1.005), because the gains match scale on generic data only. The control is therefore not exactly scale-matched
  on the eval; the arm is slightly smaller, not larger.
- Cost: the overlay MLP adds 0.659 G MACs/token to the map's 5.157 G (+12.8%); the gains are free (fold into the MLP
  output and W0). Training (R5g) and the gain calibration used generic data only; the gain is measured on the specific
  eval.

**GPU time:** gains 0.5 min (GPU 2), smoke 4 min (GPU 2), vLLM server 23:20-23:48 (GPU 3), export 11 min (GPU 2).
About 0.7 GPU h, about 0.5 h wall. The vLLM server is stopped; GPUs 2 and 3 are free with no process of mine left.

**Artifacts (b300).** Rows `/root/kvt/results/docmath@on/mapped/gemma-4-e4b__gemma-4-31b/025eeb89a843f935.jsonl` +
`.scores/` (pushed to /root/kvt-fixg-durable); `/root/kvt/fixg/r6/{gains.json, gains.log, smoke.jsonl, smoke.log,
eval.log, analyze.txt, context_analyze.txt, vllm_start.log, *.sh}`; `/root/kvt/fixg/r5g/gains.jsonl`.
Code: `scripts/fixg_r5_mlp.py gains`, `scripts/fixg_r6_smoke.py`, `configs/pipelines/fixg-r6-kgmlp-match.toml`.

**Next (user decides; one knob each).** (1) Replicate R6 vs x1.25 on disjoint docmath items. (2) Fold the gains into
the overlay (one generic artifact) and check a no-harm eval. (3) Since generic direction refitting now pays off at
the right scale, a stronger generic k_g direction fit (more source information, e.g. context taps) with the same
scale matching.

## Round 7 (fixg R7): replication of the R6 map on fresh items (evaluation only)

**What ran.** The R6 arm was run unchanged: the canonical map sup1k_tad_nu4_p128_tok (b8437603d47f1de5), the generic
kgmlp overlay 71ede71e79751c4a and the 10 per-layer `k_g` gains from R6. Label
`map:sup1k_tad_nu4_p128_tok+kgmlp@71ede71e*k_g@xLd14151`. It was compared with the plain canonical map. Nothing was
fitted or tuned. Every arm decodes on vLLM gemma-4-31b-b300 (:8102, GPU 3); the R6 prefixes were exported on GPU 2.
Held fixed from R6: thinking on, budget_first 16384, no retry, seed 0, loop stop, temp 1.0 / top_p .95 / top_k 64, the
pinned E4B / 31B revisions, KVT_DURABLE=/root/kvt-fixg-durable. Pipeline `configs/pipelines/fixg-r7-rep-docmath.toml`
(docmath screen_n 40, longreason n 20). Steps were run by exact key with `python -m kvt step`
(/root/kvt/fixg/r7/eval.sh). No runner was used.

**Items.**
- **DocMath (disjoint):** items 21-40 per bucket of the same seeded, stratified pair walk that produced screen-20. That
  gives 60 items, 20 each in 0-16k / 16k-64k / 64k+. Checked: walk(20) equals screen20_docmath_ids.txt exactly, and
  walk(20) is a subset of walk(40). The replication set is walk(40) minus screen-20, with 0 overlap
  (/root/kvt/fixg/r7/rep_docmath_ids.txt).
- **LongReason:** set up for this pair on vLLM, so it was used, not gsminf. It uses its own screen-20: 20 per bucket,
  60 items, 0 skipped (/root/kvt/fixg/r7/screen20_longreason_ids.txt).

**Canonical rows reused, not re-decoded.** The canonical arm's step keys resolved to rows that already exist on the
same vLLM server. Its steps added 0 rows.
- DocMath 1990f8c611b643f6: 150 rows (50 per bucket), from the improve session, copied from /root/kvt/fixg/ref into
  results/.
- LongReason 22a8eb768392f181: 150 rows, from the reason4 run on 2026-10-28, served by vllm-0.32.0 gemma-4-31b-b300.

The R6 arm decoded 60 new docmath rows (appended to 025eeb89a843f935) and 60 longreason rows (605ed127b982610e). A
backup of the pre-R7 R6 docmath file is in /root/kvt/fixg/r7/bak/.

**Injection verified.** `external_prefix_cache_hits_total` rose 0 -> 5.51M over the R6 docmath step and 122k -> 5.51M
over the R6 longreason step.

### Results

Column definitions: cap % = rows that hit 16384 tokens with no loop stop; loop % = rows ended by a loop stop. CIs are
paired 95% bootstrap intervals (10,000 resamples, seed 0); * means the CI excludes 0.

**docmath@on, 60 disjoint items**

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok |
|---|---|---|---|---|---|---|---|---|
| R6 overlay + gains (025eeb89a843f935) | **.383** | .60 | .35 | .20 | 2 | 2 | 97 | 3739 |
| canonical (1990f8c611b643f6) | .267 | .50 | .20 | .10 | 0 | 5 | 95 | 4104 |

- **R6 - canonical: +.117 [+.000, +.250], 11 won / 4 lost.** Not significant: the lower bound sits at 0, and 3.6% of
  resamples are <= 0.
- By bucket:

  | bucket | R6 - canonical | won / lost |
  |---|---|---|
  | 0-16k | +.100 [-.150, +.350] | +4 / -2 |
  | 16k-64k | +.150 [.000, +.300] | +3 / -0 |
  | 64k+ | +.100 [-.150, +.350] | +4 / -2 |

- Loops: canonical 15% in the 64k+ bucket, R6 5%. Caps: one R6 row at 64k+.

**longreason@on, screen-20 (60 items)**

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok |
|---|---|---|---|---|---|---|---|---|
| R6 overlay + gains (605ed127b982610e) | .767 | .85 | .85 | .60 | 2 | 8 | 90 | 1350 |
| canonical (22a8eb768392f181) | .750 | .90 | .80 | .55 | 0 | 7 | 93 | 1754 |

- **R6 - canonical: +.017 [-.083, +.117], 5 won / 4 lost.** A tie.
- By bucket:

  | bucket | R6 - canonical | won / lost |
  |---|---|---|
  | 0-16k | -.050 [-.150, .000] | +0 / -1 |
  | 16k-64k | +.050 [.000, +.150] | +1 / -0 |
  | 64k+ | +.050 [-.200, +.300] | +4 / -3 |

- Loops at 64k+: R6 25%, canonical 15%.

**Context: docmath, 120 items = screen-20 + disjoint (description only).** These are not independent evidence: half
are the reused screen items.

| arm | all | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| R6 | .400 | .53 | .38 | .30 |
| canonical | .192 | .35 | .12 | .10 |

R6 - canonical: +.208 [+.125, +.292]*, 29 won / 4 lost.

### Readings (no decision)

- **The size of the gain did not replicate.** On fresh docmath items R6 still leads canonical by +.117, but the CI
  touches 0. On the screen items the lead was +.300 [+.183, +.417]*.
- **Most of the shrink is in the canonical arm, not R6.** Canonical scores .267 on the fresh items against .117 on
  screen-20. R6 is roughly stable: .383 against .417. The screen items were unusually hard for the canonical map,
  which inflated the original contrast.
- **The fresh-item gap is now about the size of R6's old margin over the x1.25 control (+.100).** x1.25 was not
  re-run on the fresh items; that was not in scope.
- **LongReason: no effect.** R6 ties canonical (.767 vs .750). Both arms are near the ceiling at 0-16k and 16k-64k.

**GPU time:** vLLM server 23:54-00:20 UTC on GPU 3; R6 exports 23:56-00:19 on GPU 2. About 0.9 GPU h. Server stopped;
GPUs 2 and 3 are free, with no process of mine left. GPUs 0 and 1 were not touched.

**Artifacts (b300):**
- `/root/kvt/fixg/r7/{eval.sh, eval_*.log, vllm_start.log, rep_docmath_ids.txt, screen20_longreason_ids.txt,
  all120_docmath_ids.txt, analyze_docmath_rep.txt, analyze_longreason.txt, analyze_docmath_all120.txt, bak/}`
- Rows under `/root/kvt/results/{docmath,longreason}@on/mapped/gemma-4-e4b__gemma-4-31b/`

**Code:** `scripts/fixg_analyze.py` gained `--exclude` and `--pipeline/--eval` (buckets from item meta, for longreason,
whose scores carry no bucket).

## Round 8 (fixg R8): canonical x1.25 control on the R7 items (evaluation only)

**What ran.** This is the R4 arm, unchanged: the canonical map sup1k_tad_nu4_p128_tok (b8437603d47f1de5) with a
map-side gain of 1.25 on its mapped `k_g` rows, on the 31B's 10 global layers. There is no overlay and there are no
per-layer gains. Label `map:sup1k_tad_nu4_p128_tok*k_g@x1.25`. It was decoded on the R7 items:
- docmath: the 60 disjoint items, /root/kvt/fixg/r7/rep_docmath_ids.txt
- longreason: screen-20, 60 items, /root/kvt/fixg/r7/screen20_longreason_ids.txt

Nothing was fitted or tuned. Pipeline `configs/pipelines/fixg-r8-x125-rep.toml` is the R7 pipeline with the overlay and
layer gains replaced by `map_gain = 1.25`, `map_gain_slots = ["k_g"]`, exactly as in fixg-r4-gain125. It runs on the
same vLLM server (gemma-4-31b-b300, :8102, GPU 3), with exports on GPU 2. Everything else is held fixed from R6/R7:
thinking on, budget_first 16384, no retry, seed 0, loop stop, temp 1.0 / top_p .95 / top_k 64, the pinned revisions,
and KVT_DURABLE=/root/kvt-fixg-durable. Steps were run by exact key with `python -m kvt step` through
/root/kvt/fixg/r8/eval.sh. No runner was used.

**Rows.**
- **DocMath:** the step key resolved to the R4 result key **f20d8c068185c1c5**. Its 60 screen-20 rows were reused, and
  60 new rows were appended, giving 120. A pre-R8 backup is in /root/kvt/fixg/r8/bak/.
- **LongReason:** new key **44d314fd28caf297**, 60 rows.
- **Comparison arms (rows reused, not re-decoded):** canonical 1990f8c611b643f6 / 22a8eb768392f181, and R6
  025eeb89a843f935 / 605ed127b982610e.

**Injection verified.** `external_prefix_cache_hits_total` rose from 0 to 5.51M over the two steps, which ran side by
side on one server.

### Results

Column definitions are as in R7. CIs are paired 95% bootstrap intervals (10,000 resamples, seed 0). * means the CI
excludes 0.

**docmath@on, 60 disjoint items**

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok |
|---|---|---|---|---|---|---|---|---|
| R6 overlay + gains (025eeb89a843f935) | .383 | .60 | .35 | .20 | 2 | 2 | 97 | 3739 |
| **canonical x1.25 (f20d8c068185c1c5)** | **.333** | .55 | .30 | .15 | 0 | 0 | 100 | 3676 |
| canonical (1990f8c611b643f6) | .267 | .50 | .20 | .10 | 0 | 5 | 95 | 4104 |

| contrast | all | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| x1.25 - canonical | +.067 [-.033, +.167], +7 / -3 | +.050 [-.150, +.250] | +.100 [.000, +.250] | +.050 [-.100, +.200] |
| **R6 - x1.25** (direction at matched scale) | **+.050 [-.033, +.133], +5 / -2** | +.050 [-.100, +.200] | +.050 [.000, +.150] | +.050 [-.100, +.200] |
| R6 - canonical (R7, unchanged) | +.117 [+.000, +.250], +11 / -4 | +.100 | +.150 | +.100 |

- Loop stops: x1.25 0% (canonical 15% at 64k+, R6 5%).
- Caps: x1.25 0%.

**longreason@on, screen-20 (60 items)**

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok |
|---|---|---|---|---|---|---|---|---|
| R6 overlay + gains (605ed127b982610e) | .767 | .85 | .85 | .60 | 2 | 8 | 90 | 1350 |
| **canonical x1.25 (44d314fd28caf297)** | **.750** | .80 | .85 | .60 | 0 | 7 | 93 | 1478 |
| canonical (22a8eb768392f181) | .750 | .90 | .80 | .55 | 0 | 7 | 93 | 1754 |

| contrast | all | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| x1.25 - canonical | +.000 [-.117, +.117], +6 / -6 | -.100 [-.250, .000] | +.050 [.000, +.150] | +.050 [-.250, +.350] |
| **R6 - x1.25** | **+.017 [-.067, +.100], +4 / -3** | +.050 [.000, +.150] | .000 | .000 [-.250, +.250] |

- Loop stops at 64k+: x1.25 15%, canonical 15%, R6 25%. x1.25 also has one loop at 0-16k (5%).

**Context: docmath, 120 items = screen-20 + disjoint (description only).** Half of these items are the reused screen
items that R4/R6 were selected on, so this table is not independent evidence.

| arm | all | 0-16k | 16k-64k | 64k+ |
|---|---|---|---|---|
| R6 | .400 | .53 | .38 | .30 |
| x1.25 | .325 | .42 | .30 | .25 |
| canonical | .192 | .35 | .12 | .10 |

Paired differences on the 120 items:
- x1.25 - canonical: +.133 [+.058, +.208]*, +20 / -4
- R6 - x1.25: +.075 [+.017, +.142]*, +12 / -3
- R6 - canonical: +.208 [+.125, +.292]*

### Readings (no decision)

- **Fresh docmath: neither step is significant on its own.**
  - Scale: x1.25 - canonical is +.067, CI [-.033, +.167].
  - Direction at matched scale: R6 - x1.25 is +.050, CI [-.033, +.133].
  - Both point the same way and roughly split R6's +.117 over canonical.
  - On screen-20, R4/R6 had measured x1.25 - canonical at +.200* and R6 - x1.25 at +.100*. Both shrink on fresh items.
- **x1.25 is stable across item sets:** .317 on screen-20, .333 on fresh. As in R7, most of the shrink comes from
  canonical (.117 to .267).
- **x1.25 removes loop stops on docmath.** It has 0% loops on the fresh items, against canonical 15% at 64k+.
- **LongReason: all three arms tie** (.750 / .767 / .750).

**GPU time:**
- vLLM server on GPU 3, 00:21-00:44 UTC.
- Exports on GPU 2, 00:24-00:43 (docmath and longreason side by side).
- About 0.8 GPU h in total.

The server is stopped. GPUs 2 and 3 are free, with no process of mine left. GPUs 0 and 1 were not touched.

**Artifacts (b300):** `/root/kvt/fixg/r8/{eval.sh, eval_x125_docmath.log, eval_x125_longreason.log, vllm_start.log,
analyze.sh, analyze_docmath_rep.txt, analyze_longreason.txt, analyze_docmath_all120.txt, bak/}`.

## Round 10 (fixg R10): band oracle, native `k_g` on half of the 31B's global layers (diagnostic, decoded on vLLM)

**Question.** Does Gemma's map failure sit in the DEEP global layers, as Qwen's does? On Qwen (fixmaps-qwen round 7),
native k+v on the 8 deep attention layers alone lifted gsminf .167 -> .633 (28 / 0); the 8 shallow layers gave .233.

**Arms (one knob: which half of the 10 global layers gets native `k_g`).** The canonical map sup1k_tad_nu4_p128_tok
(b8437603d47f1de5, digest c9fc4926a5bb48a8, bf16) with native `k_g` on:
- A: layers 5, 11, 17, 23, 29 only (5 shallow globals): `map:sup1k_tad_nu4_p128_tok+natk_g@L5_11_17_23_29`, **7eba0e0159fdf563**;
- B: layers 35, 41, 47, 53, 59 only (5 deep globals): `map:sup1k_tad_nu4_p128_tok+natk_g@L35_41_47_53_59`, **34444d7bdf392582**.
The k_eq_v value is derived from `k_g`, so it follows: native on the band, mapped elsewhere. Every sliding slot and the
other five globals stay mapped. Nothing fitted.

**Held fixed (= the vLLM canonical rows 1990f8c611b643f6).** Decode on vLLM (gemma-4-31b, `--language-model-only`,
gpu util .75), docmath@on, thinking on, budget_first 16384, no retry, seed 0, loop stop, temp 1.0 / top_p .95 / top_k 64,
pinned gemma-4-E4B-it @ ee0ef602, gemma-4-31B-it @ 842da379, the 60 screen-20 ids (0 missing), KVT_DURABLE=/root/kvt-fixg-durable.
Difference from the canonical rows: a second server config `gemma-4-31b-b300g1` (GPU 1, :8107, inflight 16;
serving only, not keyed), and the prefix builds on GPU 0 load the real HF 31B for the native prefill.

**Code** (6243a1a0, a7354d43, 98975adb). Ported the fixmaps-qwen layer filter (c3df0b39 / d025bee2) by hand. It does not
cherry-pick: the branches diverged in the oracle fields (mix/op here, blend/swap there).
- `JobConfig.oracle_layers` -> `ArmId.native_layers`, keyed and labelled (`@L<i>_<j>..`) only when set.
- `mapped_prefix(layers=)` refuses layers that hold no native slot; `_put_native(layers=)` splices only those.
- In `kvt.evals.run._load_vllm`, a vLLM arm with native slots now loads the real receiver on the prefix GPU (it was
  layout-only, which has no forward).
- Pipeline `configs/pipelines/fixg-r10-band.toml`.

Test `test_gemma_native_layers_keys_and_splice`: canonical 1990f8c611b643f6 and natg dcfba7d3da504962 keys unchanged;
both bands get distinct keys; bad layer sets are rejected; the splice touches only the named layers.
tests/evals/test_oracle_native_keys.py: 26 pass on the pod.

**GPU smoke** (`scripts/fixg_band_smoke.py`, GPU 0, shortest item, T 2270). It checks the exported rows themselves
(`cache_rows(MappedPrefix.build)`, the rows the vLLM step ships):
- Inside the band, k and the derived v of every global layer are bit-exact with the all-globals natg build.
- Outside the band they are bit-exact with the plain map.
- Every sliding layer is bit-exact with the plain map.

Realized relative `k_g` error the splice removed (first 6 items, mean over the band): A .69-.75, B .96-1.00.

**Eval** (/root/kvt/fixg/r10/eval.sh): B 01:20-01:42 UTC, A 01:42-02:07 UTC, direct `python -m kvt step` by exact key.
Injection verified: `external_prefix_cache_hits_total` went 0 -> 2.50M (B) -> 5.00M (A).

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok | acc finished |
|---|---|---|---|---|---|---|---|---|---|
| **B: native k_g L35-59** (34444d7bdf392582, vLLM) | **.383** | .45 | .35 | .35 | 0 | 0 | 100 | 2332 | .38 (60) |
| **A: native k_g L5-29** (7eba0e0159fdf563, vLLM) | **.183** | .20 | .05 | .30 | 0 | 7 | 93 | 5850 | .20 (56) |
| canonical (1990f8c611b643f6, vLLM) | .117 | .20 | .05 | .10 | 0 | 8 | 92 | 4468 | .13 (55) |
| natg, all 10 globals (dcfba7d3da504962, **HF**) | .450 | .45 | .45 | .45 | 0 | 0 | 100 | 1942 | .45 (60) |

Paired 95% bootstrap CIs (10,000 resamples, seed 0; * excludes 0), won / lost items, n = 60:
- **B - canonical: +.267 [+.167, +.383]*, +16 / -0.** By bucket: +.25* / +.30* / +.25*.
- **A - canonical: +.067 [-.017, +.167] n.s., +6 / -2.** By bucket: .00 / .00 / +.20 [+.05, +.40]*.
- **B - A: +.200 [+.083, +.317]*, +14 / -2.** By bucket: +.25* / +.30* / +.05 n.s.
- Context, across engines (HF natg vs vLLM rows; the R3 engine control put HF canonical - vLLM canonical at
  +.017 n.s.): natg - canonical +.333*; B - natg -.067 [-.167, +.017] (+2 / -6); A - natg -.267 [-.400, -.133]*.
- Loop stops: B 0% in every bucket. A 5 / 10 / 5%. Canonical 0 / 5 / 20%.

### Readings (no decision)

- **The deep half carries most of the oracle gain on Gemma too.** B recovers +.267 of natg's +.333 over canonical
  (cross-engine share, about 80%) with 16 items won and 0 lost. A's +.067 is a tie overall. B beats A by +.200*.
- **The split is less lopsided than on Qwen.** Shallow A still gains in the 64k+ bucket (+.20*). There, B - A is
  +.05 n.s.
- **The map's `k_g` error is larger on the deep globals.** Realized relative error is .96-1.00 on the deep band vs
  .69-.75 on the shallow band (R2 per layer: L35-59 .86-1.09, L5-29 .62-.84). So "deep layers matter" and "the deep
  layers are where the map is worst" are confounded here.
- B finishes every item (no loops, no caps, median 2.3k generated tokens), like natg. A loops like canonical.

**GPU time.** GPU 0: prefix builds (E4B + HF 31B), 01:20-02:07. GPU 1: the vLLM server, 01:14-02:08. Smoke about
5 min. About 1.7 GPU h in total. The server is stopped; GPUs 0 and 1 are free with no process of mine. GPUs 2-3 and the
R9 job were not touched.

**Artifacts (b300).**
- Rows: `/root/kvt/results/docmath@on/mapped/gemma-4-e4b__gemma-4-31b/{34444d7bdf392582,7eba0e0159fdf563}.jsonl`
  and their `.scores/`, also in /root/kvt-fixg-durable.
- `/root/kvt/fixg/r10/{smoke.sh,smoke.log,eval.sh,eval.log,analyze.sh,analyze.txt,vllm_start.log}`.
- Checkout: /root/kvc-fixg-band (worktree of /root/kvc-fixg at fixmaps-gemma).

## Round 9 (fixg R9): the fixed eval grid (dev + confirm x 3 evals) for canonical, x1.25, R6 and R6n (evaluation only)

**Protocol** (~/kvwp/EVAL_PROTOCOL.md). Every row was decoded on vLLM 0.32.0, server gemma-4-31b-b300 (:8102), on an
NVIDIA B300; all rows are stage 2. Settings: thinking on, budget_first 16384, no retry, seed 0, loop stop,
temp 1.0 / top_p .95 / top_k 64, pinned E4B ee0ef602 / 31B 842da379. KVT_DURABLE=/root/kvt-fixg-durable.
Steps were run by exact key with `python -m kvt step` (/root/kvt/fixg/r9/eval.sh). Pipeline:
`configs/pipelines/fixg-r9-grid.toml`, screen_n 40 per bucket. No runner. Nothing was fitted on eval items.

**Item sets.** All three evals use the same seeded, stratified pair walk:
- dev = items 1-20 per bucket (60);
- confirm = items 21-40 per bucket (60).

Lists are in /root/kvt/items/ and ~/kvwp/items/ as `<eval>_{dev,confirm}.txt`. Checks:
- walk(20) is nested in walk(40) for all three evals.
- docmath dev equals screen20_docmath_ids.txt, and docmath confirm equals the R7 replication set.
- longreason dev equals the R7 screen-20.
- gsminf and longreason skip 0 items; docmath skips 17 (over the pair's window).

**Arms.** Each differs from canonical by the knob named:
- **canonical** sup1k_tad_nu4_p128_tok (b8437603d47f1de5). Existing rows were reused; the step keys resolve to them
  and added 0 rows. They were decoded on the same server and hardware on 2026-10-28:
  - gsminf 6bbcb6cace6c9304
  - docmath 1990f8c611b643f6
  - longreason 22a8eb768392f181
- **x1.25**: map-side gain 1.25 on mapped `k_g` (the R4 arm). **Diagnostic reference only:** 1.25 was picked on
  docmath screen-20 = dev.
- **R6**: generic kgmlp overlay 71ede71e plus per-layer gains g_l = 1.25 * RMS(canon) / RMS(overlay). Label
  `...*k_g@xLd14151`.
- **R6n** (new, coordinator request): the same overlay plus per-layer gains g_l = RMS(native k_g) / RMS(overlay k_g).
  - Measured on the 32 generic select docs of the canonical pool generic-mix-v4-gemma4 (docs sha 92677ed4c4ba7464).
  - Uses the R6 machinery (`scripts/fixg_r9_gains_native.py`), with no constant.
  - Label `...+kgmlp@71ede71e*k_g@xL756a0e`. R6n differs from R6 only in the gain values.

**R6n gains** (/root/kvt/fixg/r9/gains_native.json). The plain gains were evaluated. The centered gains match the RMS
about the per-channel row mean; they were computed and reported only, not evaluated. "R6 keys / native" is R6's
resulting key RMS over native, so R6n = 1.000 by construction.

| layer | 5 | 11 | 17 | 23 | 29 | 35 | 41 | 47 | 53 | 59 |
|---|---|---|---|---|---|---|---|---|---|---|
| R6n plain g_l | 1.066 | 1.079 | 1.097 | 1.198 | 1.307 | 1.343 | 1.269 | 1.247 | 1.268 | 1.141 |
| centered g_l (not run) | 1.072 | 1.095 | 1.115 | 1.248 | 1.383 | 1.438 | 1.328 | 1.318 | 1.364 | 1.225 |
| R6 g_l | 1.264 | 1.307 | 1.276 | 1.312 | 1.338 | 1.468 | 1.372 | 1.668 | 1.542 | 1.783 |
| canonical RMS / native | .949 | .969 | .931 | .877 | .819 | .874 | .865 | 1.070 | .973 | 1.251 |
| R6 keys / native | 1.186 | 1.211 | 1.164 | 1.096 | 1.024 | 1.093 | 1.081 | 1.337 | 1.216 | 1.563 |

**Rows.**
- New, 120 each: gsminf x1.25 619542ca794cc46f, R6 fd4b5c03d04dae1c, R6n 12e82e4d6c489c9b; docmath R6n
  a2e5ffb5508292d7; longreason R6n 55215fc84f51b905.
- Appended confirm (60 to 120): longreason x1.25 44d314fd28caf297, R6 605ed127b982610e.
- docmath x1.25 / R6 were already complete (f20d8c068185c1c5 / 025eeb89a843f935).
- Pre-R9 backups are in /root/kvt/fixg/r9/bak/.
- **Injection verified:** `external_prefix_cache_hits_total` rose from 0 to 27.2M over the run.

**References.** Same items; native rows with their engines:

| set | 31B native (vLLM, B300) | 31B no-context (vLLM, B300) | E4B native (HF, B300) |
|---|---|---|---|
| gsminf dev / confirm | .633 / .683 | .000 / .017 | .217 / .167 |
| docmath dev / confirm | .450 / .500 | .050 / .067 | .367 / .317 |
| longreason dev / confirm | .933 / .917 | .333 / .683 | .700 / .750 |

### Results

Column notes:
- CIs are paired 95% bootstrap over items (10,000 resamples, seed 0); * = CI excludes 0.
- won/lost = items the first arm gets right and the second wrong, and vice versa.
- cap % = hit max_new without a loop stop; loop % = loop stop.
- Analyzer output: /root/kvt/fixg/r9/analyze_<eval>_<set>.txt.

**Arm scores**

| eval / set | canonical | x1.25 (diag) | R6 | R6n |
|---|---|---|---|---|
| gsminf dev | .017 | .067 | .283 | .250 |
| **gsminf confirm** | .033 | .083 | .167 | **.267** |
| docmath dev | .117 | .317 | .417 | .333 |
| **docmath confirm** | .267 | .333 | .383 | **.367** |
| longreason dev | .750 | .750 | .767 | .783 |
| **longreason confirm** | .667 | .733 | .767 | **.783** |

**Paired contrasts**

| eval / set | x1.25 - canon | R6 - x1.25 | R6 - canon | R6n - canon | R6n - R6 |
|---|---|---|---|---|---|
| gsminf dev | +.050 [-.017, +.117] 4/1 | +.217 [+.100, +.333]* 14/1 | +.267 [+.167, +.383]* 16/0 | +.233 [+.117, +.350]* 15/1 | -.033 [-.167, +.100] 8/10 |
| **gsminf confirm** | +.050 [-.017, +.117] 4/1 | +.083 [-.033, +.200] 9/4 | +.133 [+.050, +.217]* 8/0 | **+.233 [+.133, +.350]* 14/0** | **+.100 [-.017, +.217] 10/4** |
| docmath dev | +.200 [+.100, +.317]* 13/1 | +.100 [+.017, +.200]* 7/1 | +.300 [+.183, +.417]* 18/0 | +.217 [+.117, +.333]* 13/0 | -.083 [-.150, -.017]* 0/5 |
| **docmath confirm** | +.067 [-.033, +.167] 7/3 | +.050 [-.033, +.133] 5/2 | +.117 [.000, +.250] 11/4 | **+.100 [.000, +.217] 9/3** | **-.017 [-.100, +.067] 3/4** |
| longreason dev | .000 [-.117, +.117] 6/6 | +.017 [-.067, +.100] 4/3 | +.017 [-.083, +.117] 5/4 | +.033 [-.083, +.150] 7/5 | +.017 [-.033, +.083] 2/1 |
| **longreason confirm** | +.067 [-.067, +.200] 10/6 | +.033 [-.083, +.150] 8/6 | +.100 [-.033, +.233] 12/6 | **+.117 [-.017, +.250] 13/6** | **+.017 [-.083, +.117] 5/4** |

R6n - x1.25 (diagnostic):
- gsminf: dev +.183*, confirm +.183 [+.050, +.317]*
- docmath: dev +.017, confirm +.033 [-.067, +.133]
- longreason: dev +.033, confirm +.050 [-.083, +.183]

**Generation diagnostics, cap % / loop %**

| eval / set | canonical | x1.25 | R6 | R6n |
|---|---|---|---|---|
| gsminf dev | 0 / 17 | 7 / 20 | 15 / 37 | 12 / 28 |
| gsminf confirm | 2 / 15 | 5 / 23 | 20 / 27 | 12 / 18 |
| docmath dev | 0 / 8 | 0 / 5 | 0 / 0 | 0 / 0 |
| docmath confirm | 0 / 5 | 0 / 0 | 2 / 2 | 2 / 2 |
| longreason dev | 0 / 7 | 0 / 7 | 2 / 8 | 5 / 3 |
| longreason confirm | 0 / 15 | 0 / 18 | 2 / 10 | 12 / 5 |

Where the caps and loops sit:
- gsminf confirm, think closed %: canonical 83, x1.25 72, R6 55, R6n 72.
- longreason confirm 64k+: canonical loops 40%, R6n caps 35% / loops 15%, R6 caps 5% / loops 30%.

Per-bucket accuracy (0-16k / 16k-64k / 64k+), confirm:
- gsminf: canonical .10/.00/.00, x1.25 .15/.00/.10, R6 .30/.05/.15, R6n .35/.25/.20
- docmath: canonical .50/.20/.10, x1.25 .55/.30/.15, R6 .60/.35/.20, R6n .60/.25/.25
- longreason: canonical .95/.80/.25, x1.25 .95/.80/.45, R6 .90/.95/.45, R6n .95/.95/.45

### Readings (no decision)

**Confirm sets (the claim sets).**
- **R6n - canonical** has the same sign on all three evals:
  - gsminf +.233*
  - docmath +.100, CI touches 0
  - longreason +.117, CI [-.017, +.250]
- **R6 - canonical:** gsminf +.133*, docmath +.117 (touches 0), longreason +.100 (n.s.).
- **R6n vs R6** is a tie on docmath (-.017) and longreason (+.017). On gsminf it is +.100 [-.017, +.217] (n.s.).
- On docmath dev, R6n is below R6: -.083*, 0/5. Dev is the set on which R6's 1.25 target and design were chosen.

**gsminf.** The canonical map is near the no-context floor (.017 / .033, against 31B no-context .000 / .017).
- R6 and R6n reach .283 / .250 on dev and .167 / .267 on confirm. The E4B source scores .217 / .167 and the 31B
  native .633 / .683.
- Their long generations end more often in caps and loops. R6n has fewer of these than R6 on confirm (cap 12% vs 20%,
  loop 18% vs 27%).

**x1.25 (diagnostic only)** is within +.067 of canonical on every confirm set (all n.s.). On docmath dev it is
+.200*; that is the set the 1.25 was picked on.

**Map bar (mapped vs E4B source native), confirm:**
- gsminf (E4B .167): canonical .033 and x1.25 .083 are below. R6 ties at .167. R6n is above at .267.
- docmath (E4B .317): canonical .267 is below. x1.25 .333, R6 .383 and R6n .367 are above.
- longreason (E4B .750): canonical .667 and x1.25 .733 are below. R6 .767 and R6n .783 are above.

**GPU time:**
- vLLM server on GPU 3, 00:49-03:42 UTC. The server was KV-cache bound (about 99% KV usage, about 700 gen tok/s).
- Prefix exports on GPU 2, 00:53-03:40, 6 steps side by side. The R6n longreason export ran on GPU 3, beside the
  server.
- R6n gains: GPU 2, under 1 min.
- About 6 GPU h in total.

The server is stopped. GPUs 2 and 3 are free, with no process of mine left. GPUs 0 and 1 (the Qwen job),
/root/kvc-fixq and the Qwen files were not touched.

**Artifacts (b300):** `/root/kvt/fixg/r9/`:
- `items.py`, `gains_native.{py,json,log}`, `keys.py`, `eval.sh`, `eval_*.log`, `analyze.sh`,
  `analyze_<eval>_<set>.txt`, `refs.{py,txt}`, `vllm_start.log`, `bak/`
- Item lists: `/root/kvt/items/`.

## Round 9z (fixg zebra): R6n vs canonical on the 4th reason4 eval, zebralogic_r@on (evaluation only)

**Protocol** (~/kvwp/EVAL_PROTOCOL.md), held fixed from R9:
- vLLM 0.32.0, server gemma-4-31b-b300 (:8102, GPU 3), NVIDIA B300; R6n prefixes exported on GPU 2.
- All rows are stage 2.
- Thinking on, budget_first 16384, no retry, seed 0, loop stop, temp 1.0 / top_p .95 / top_k 64.
- Pinned E4B ee0ef602 / 31B 842da379. KVT_DURABLE=/root/kvt-fixg-durable.

Pipeline `configs/pipelines/fixg-zebra.toml`. It is the R6n job of fixg-r9-grid.toml with
`evals = ["zebralogic_r"]` and screen_n 40. Steps were run by exact key with `python -m kvt step`
(/root/kvt/fixg/zebra/eval.sh). No runner was used, and nothing was fitted or selected on eval items.

**Item sets.** zebralogic_r has no length buckets. Its strata, which are also its plot_split, are `meta.bucket` =
small / medium / large / xlarge, by search space. The sets come from the same seeded, stratified pair walk:
- dev = items 1-20 per bucket;
- confirm = items 21-40 per bucket.

That gives **80 items per set** (4 buckets x 20), not 60. The walk skips 0 items, and walk(20) ⊂ walk(40) ⊂ walk(50).
The lists are /root/kvt/items/zebralogic_r_{dev,confirm}.txt and ~/kvwp/items/ (/root/kvt/fixg/zebra/items.py).

**Arms.**
- **canonical** sup1k_tad_nu4_p128_tok, rows **683cc3d216ead902**. These are the reason4 rows from 2026-10-28
  (n = 50 per bucket, 200 rows, code 4de9d2ac), on the same server name, vLLM 0.32.0 and B300.
  - The step key resolves to them: the canonical step added 0 rows and the file is unchanged (mtime 2026-10-28).
  - They cover all 160 dev + confirm items, so nothing was decoded for canonical.
- **R6n** `map:sup1k_tad_nu4_p128_tok+kgmlp@71ede71e*k_g@xL756a0e`, rows **fbc843ff2bc2e300** (160 new rows, dev +
  confirm). It uses the gains from /root/kvt/fixg/r9/gains_native.json, as in R9.
- **Injection verified:** `external_prefix_cache_hits_total` rose from 0 to 57,205 over the R6n step. That equals the
  summed context tokens of the 160 items (57,205).

**References** (same items):
- source: E4B native 85bb1fd777f50c21, HF on B300;
- receiver: 31B native 683a4a70e68b3db6, served by vLLM 0.32.0 on B300.

Both are reason4 rows. There is no 31B no-context row for zebralogic_r.

### Results

CIs are paired 95% bootstrap intervals over items (10,000 resamples, seed 0); * means the CI excludes 0. won/lost
counts the items the first arm gets right and the second wrong, and the reverse. cap % = reached 16384 tokens without a
loop stop; loop % = ended by a loop stop. Analyzer output: /root/kvt/fixg/zebra/analyze_zebralogic_r_{dev,confirm}.txt.

| set | arm | all | small | medium | large | xlarge | cap % | loop % | think closed % | median gen tok |
|---|---|---|---|---|---|---|---|---|---|---|
| **confirm (80)** | canonical | .812 | 1.00 | 1.00 | .80 | .45 | 1 | 1 | 98 | 4573 |
| | **R6n** | **.950** | 1.00 | 1.00 | .95 | .85 | 2 | 0 | 99 | 4278 |
| | E4B native (HF) | .838 | 1.00 | .95 | .75 | .65 | 0 | 0 | 100 | 4050 |
| | 31B native (vLLM) | .975 | 1.00 | .95 | 1.00 | .95 | 0 | 1 | 100 | 3996 |
| dev (80) | canonical | .725 | 1.00 | .85 | .65 | .40 | 1 | 0 | 99 | 4377 |
| | R6n | .950 | 1.00 | 1.00 | .95 | .85 | 0 | 0 | 100 | 3690 |
| | E4B native (HF) | .900 | 1.00 | 1.00 | .90 | .70 | 1 | 1 | 99 | 3926 |
| | 31B native (vLLM) | .912 | .95 | 1.00 | .90 | .80 | 2 | 1 | 99 | 3849 |

**Paired contrasts**

| contrast | confirm | dev |
|---|---|---|
| **R6n - canonical** | **+.138 [+.050, +.225]* 13/2** | +.225 [+.138, +.325]* 19/1 |
| R6n - E4B source | +.113 [+.025, +.200]* 11/2 | +.050 [-.025, +.125] 7/3 |
| canonical - E4B source | -.025 [-.113, +.062] 6/8 | -.175 [-.275, -.075]* 3/17 |
| 31B receiver - R6n | +.025 [-.037, +.087] 4/2 | -.037 [-.100, +.025] 2/5 |

R6n - canonical by bucket:

| bucket | confirm | dev |
|---|---|---|
| small | .000, 0/0 | .000, 0/0 |
| medium | .000, 0/0 | +.150 [.000, +.300] 3/0 |
| large | +.150 [.000, +.300] 3/0 | +.300 [+.050, +.550]* 7/1 |
| xlarge | +.400 [+.100, +.650]* 10/2 | +.450 [+.250, +.650]* 9/0 |

Caps and loops are rare in both arms. On confirm, canonical has 1 cap and 1 loop (both xlarge); R6n has 2 caps (one
large, one xlarge) and no loops.

### Readings (no decision)

- **Confirm:** R6n .950 vs canonical .812, +.138 [+.050, +.225]*, 13 won / 2 lost.
  - The gain sits in the large and xlarge buckets. Small and medium are at ceiling for both arms.
- **Map bar:** R6n is above the E4B source on confirm (+.113*). It is within .025 of the 31B native (n.s.).
  Canonical ties the source on confirm (-.025) and is below it on dev (-.175*).
- **Across the 4 reason4 confirm sets,** R6n - canonical:
  - gsminf +.233*
  - docmath +.100, CI touches 0
  - longreason +.117, n.s.
  - zebralogic_r +.138*
- **Caveats:**
  - n = 80 per set, one seed.
  - Canonical rows are from the 10-28 reason4 run, with the same key, engine and hardware but a different session; the
    R6n rows are from today.
  - Dev and confirm are both fresh for zebralogic_r: no arm or parameter was chosen on them.

**GPU time:**
- vLLM server on GPU 3, 07:37-07:53 UTC.
- R6n exports on GPU 2, 07:42-07:52.
- About 0.4 GPU h in total.

The server is stopped. GPUs 2 and 3 are free, with no process of mine left. GPUs 0 and 1, /root/kvc-fixq and the Qwen
files were not touched.

**Artifacts:**
- b300: `/root/kvt/fixg/zebra/{items.py, eval.sh, eval_{canon,r6n}.log, analyze.sh, fixg_analyze.py,
  analyze_zebralogic_r_{dev,confirm}.txt, vllm_start.log}`.
- Rows: `/root/kvt/results/zebralogic_r@on/mapped/gemma-4-e4b__gemma-4-31b/fbc843ff2bc2e300.{jsonl,scores}`.
- Copies: `/workspace/kvt/fixmaps_20261030/gemma/zebralogic/`.

**Code:** `scripts/fixg_analyze.py` gained `--buckets`, for evals whose strata are not the length buckets.

## Round 9s (fixg screen9): R6n vs canonical on non-reasoning retrieval evals, screen9chat ruler / mrcr / locomo (evaluation only)

Gemma-4-E4B -> Gemma-4-31B. Question: does R6n hurt, or help, the non-reasoning long-context evals?

**Engine.** vLLM 0.32.0, server gemma-4-31b-b300 (:8102, GPU 3), on an NVIDIA B300. Prefixes were exported on GPU 2. Code
is /root/kvc-fixg @ 1cd822bc. The pipeline is configs/pipelines/fixg-screen9.toml on fixmaps-gemma.

**Items.** These are the suite's own screen sets: n = 100 per eval, `pass = "screen"`, think off, budget_first 2048. All
arms share the same 100 ids.
- MRCR: the pair walk skipped 55 items over the 32k context cap, as it did for the screen9chat rows.
- LoCoMo: the 100 items come from 10 conversations.

### Arms

- **canonical** `map:sup1k_tad_nu4_p128_tok`. The screen9chat canonical rows on disk were HF on H200 (2026-10-25). Their
  keys are 44e91aee / dd61f1e3 / 1c6658d6, and vLLM rows share the HF key. So canonical was **re-decoded on vLLM/B300**
  under the same keys, in a separate hot root, /root/kvt-s9 (symlinks to /root/kvt except `results/`). The HF rows
  are untouched.
- **R6n** `map:sup1k_tad_nu4_p128_tok+kgmlp@71ede71e*k_g@xL756a0e`. This is the generic kgmlp overlay plus per-layer
  native-RMS gains (/root/kvt/fixg/r9/gains_native.json), identical to fixg-zebra / fixg-r9-grid. Row keys:
  - ruler eab370041ea898ab
  - mrcr b467e1d2b5c891ab
  - locomo 1bc0e4a5a7917abf
- **References**, on the same 100 items, all from the 10-25 screen9chat run with budget 2048:
  - canonical HF/H200, the same map on a different engine;
  - E4B native (source), HF/H200;
  - 31B native (receiver), OpenRouter;
  - 31B no-context (qonly), OpenRouter.

**Injection was verified.** `external_prefix_cache_hits_total` rose by exactly the summed context tokens of each arm's
100 items. The increase was the same for both arms:
- ruler: +893,656
- mrcr: +3,352,756
- locomo: +2,277,320

### Results

The metric is the suite scorer's per-item `score`, as in the plots:
- ruler: fraction of needles recalled;
- mrcr: sequence-match ratio;
- locomo: token F1.

CIs are paired 95% bootstrap intervals (10,000 resamples, seed 0) over clusters = docs. For ruler and mrcr, each item
is its own doc. For LoCoMo there are 10 conversations, so the item-level CI is also given. * means the CI excludes 0.
won/lost counts the items where the first arm scores higher, and lower.

| eval | canonical (vLLM) | **R6n (vLLM)** | canonical (HF) | E4B source | 31B receiver | 31B no-ctx |
|---|---|---|---|---|---|---|
| RULER | .640 | **.840** | .618 | .907 | .960 | .010 |
| MRCR | .061 | **.147** | .050 | .283 | .760 | .014 |
| LoCoMo | .336 | **.487** | .330 | .476 | .651 | .235 |

| contrast | RULER | MRCR | LoCoMo (conv clusters) | LoCoMo (items) |
|---|---|---|---|---|
| **R6n - canonical** | **+.199 [+.125, +.277]* 30/2** | **+.087 [+.053, +.123]* 71/25** | **+.152 [+.067, +.248]* 47/18** | +.152 [+.072, +.234]* |
| R6n - E4B source | -.068 [-.141, +.001] 10/16 | -.136 [-.205, -.067]* 33/66 | +.011 [-.063, +.081] 28/33 | +.011 [-.067, +.094] |
| canonical - E4B source | -.267 [-.366, -.171]* 8/37 | -.222 [-.286, -.161]* 17/82 | -.140 [-.206, -.071]* 13/40 | -.140 [-.209, -.071]* |
| 31B receiver - R6n | +.120 [+.065, +.184]* 17/0 | +.613 [+.534, +.689]* 89/11 | +.164 [+.092, +.234]* 42/12 | +.164 [+.095, +.234]* |
| canonical vLLM - HF (engine) | +.022 [-.040, +.087] 12/11 | +.011 [-.006, +.030] 44/46 | +.005 [-.040, +.057] 26/22 | +.005 [-.047, +.058] |

### R6n - canonical by stratum

**RULER, by length:**
- 4k: +.127*, 8/0
- 8k: +.262*, 14/1
- 16k: +.223*, 8/1

**RULER, by task.** The gains are in:
- niah_single_3: +.571*
- niah_multikey_2: +.500*
- niah_multikey_3: +.375*
- cwe: +.362*
- vt: +.229*
- fwe: +.208*

qa_2 is the only negative task, at -.143 (0/1).

**MRCR, by needles.** The gain sits mostly in the easiest setting. R6n also ends fewer items by the length stop (11% vs 23%).
- 2 needles: +.191*, 31/4
- 4 needles: +.033 [-.002, +.064]
- 8 needles: +.022*, 18/12

**LoCoMo, by category:**
- single-hop: +.177*, 23/6
- adversarial: +.381*, 8/0. This category scores abstention; the no-context 31B scores .762 here.
- temporal: +.087*, 8/4
- multi-hop: -.110 [-.270, +.003], 7/7. This is the one negative point estimate; n = 16 and the CI touches 0.
- open-domain: +.023, n = 4.

### Readings (no decision)

- **No eval got worse.** R6n is above canonical on all three retrieval evals, and every CI excludes 0:
  - RULER: +.199, 30 won / 2 lost
  - MRCR: +.087, 71 / 25
  - LoCoMo: +.152, 47 / 18
- **Within-eval negatives.** Two subgroups have negative point estimates, both small n and n.s.:
  - LoCoMo multi-hop: -.110, n = 16
  - RULER qa_2: -.143, n = 7, one item
- **Map bar (beat the source).**
  - LoCoMo: R6n ties the E4B source (+.011).
  - RULER: R6n is just below the source (-.068), with the CI touching 0.
  - MRCR: R6n is still below the source (-.136*).
  - Canonical is below the source on all three (*).
- **Engine check.** Canonical on vLLM matches canonical on HF on all three evals (+.022 / +.011 / +.005, all n.s.).
  The comparison is therefore not an engine artifact.
- **Caveats:**
  - n = 100 screen sets, one seed.
  - The references are the 10-25 rows (HF/H200 for the source, OpenRouter for the receiver), not re-decoded.
  - The screen items were seen in earlier screen9 rounds, but nothing in R6n was fitted or selected on them.

**GPU time.**
- vLLM server on GPU 3: 07:57-08:42 UTC.
- Exports on GPU 2: 07:58-08:41.
- About 1.5 GPU-hours in total.

The server is stopped, and GPUs 2 and 3 are free. GPUs 0 and 1, /root/kvc-fixq and the Qwen files were not touched.

### Artifacts

- On the b300:
  - Scripts, logs and analyses: `/root/kvt/fixg/screen9/{eval.sh, chain.sh, analyze.sh, analyze2.sh, fixg_s9_analyze.py, eval_*.log, analyze_*.txt}`.
  - New rows: `/root/kvt-s9/results/{ruler,mrcr,locomo}@off/mapped/gemma-4-e4b__gemma-4-31b/`. These hold the canonical vLLM
    rows under the HF keys, plus R6n.
  - The R6n rows are also copied into /root/kvt/results; their keys are distinct.
- Copies: `/workspace/kvt/fixmaps_20261030/gemma/screen9/` (rows/, scripts/, analyses, logs).
- Code: `scripts/fixg_s9_analyze.py` and `configs/pipelines/fixg-screen9.toml` on fixmaps-gemma.

## Round 9s-mc (fixg screen9, MC half): R6n vs canonical on screen9chat quality_chat / longbench2_chat (evaluation only)

The same R6n vs canonical comparison on the suite's two multiple-choice long-context evals, quality_chat and
longbench2_chat (think off, n = 100 screen sets, budget_first 2048, scorer `letter@v1`, score = accuracy).

**Setup.** Same arms, server, GPUs, code (/root/kvc-fixg @ 1cd822bc), and separate hot root /root/kvt-s9 as Round 9s.
The pipeline is configs/pipelines/fixg-screen9-mc.toml (only `evals` differs from fixg-screen9.toml).
- canonical re-decoded on vLLM under its HF keys: quality 04fa823210c976b3, longbench2 81b3396116ce791b.
- R6n row keys: quality c4dcfc9e07877dfb, longbench2 a92db261a28ab944.
- QuALITY: the 100 items come from 10 articles, so CIs cluster by article (item-level CIs also given).
- LongBench v2: 100 items from 90 docs. Contexts run 10k-125k tokens. The pair walk skipped 70 items beyond the
  window, as for the screen9chat rows; the receiver/source/q-only references cover the same 100 ids.
- The HF canonical longbench2 row has only 91 of the 100 items, so the engine check uses those 91.

**Injection verified.** `external_prefix_cache_hits_total` rose by exactly the summed context tokens of each arm's rows:
- quality: +634,170 for each arm;
- longbench2: canonical +6,042,035 (102 rows, incl. 2 budget retries), R6n +6,598,540 (108 rows, incl. 8 retries).

### Results (9s-mc)

First-pass scores, as in Round 9s. Scoring retries the kvt way (a retry row replaces an out-of-budget first pass)
leaves every vLLM-arm number unchanged; only the E4B source on longbench2 moves (.340 -> .350).

| eval | canonical (vLLM) | **R6n (vLLM)** | canonical (HF) | E4B source | 31B receiver | 31B no-ctx |
|---|---|---|---|---|---|---|
| QuALITY | .640 | **.810** | .640 | .810 | .910 | .290 |
| LongBench v2 | .430 | **.450** | .429 (n = 91) | .340 | .570 | .310 |

| contrast | QuALITY (article clusters) | QuALITY (items) | LongBench v2 (90 doc clusters) |
|---|---|---|---|
| **R6n - canonical** | **+.170 [+.030, +.310]* 23/6** | +.170 [+.070, +.270]* | **+.020 [-.090, +.127] 15/13** |
| R6n - E4B source | +.000 [-.060, +.060] 11/11 | +.000 [-.090, +.090] | +.110 [+.011, +.210]* 19/8 (retry-merged: +.100 [+.000, +.200] 19/9) |
| canonical - E4B source | -.170 [-.260, -.080]* 8/25 | -.170 [-.280, -.060]* | +.090 [-.030, +.210] 21/12 |
| 31B receiver - R6n | +.100 [+.030, +.170]* 13/3 | +.100 [+.030, +.180]* | +.120 [+.011, +.220]* 22/10 |
| R6n - 31B no-ctx | +.520 [+.390, +.650]* 56/4 | | +.140 [+.020, +.260]* 28/14 |
| canonical vLLM - HF (engine) | +.000 [-.090, +.090] 7/7 | +.000 [-.070, +.070] | +.022 [-.062, +.099] 9/7 (91 items) |

**LongBench v2, R6n - canonical by context length** (all n.s.):
- < 32k (n = 35): -.029, 4/5
- 32-64k (n = 22): +.045, 4/3
- >= 64k (n = 43): +.047, 7/5

**Output behaviour.**
- QuALITY: canonical answers bare ("Answer: B") on 61 of 100 items, R6n on 33; median generated tokens 4 vs 85. R6n mostly explains first,
  as the E4B source and the 31B receiver do (median 88 and 104 tokens).
- LongBench v2, degeneration: 8 R6n first passes end in "l / la / de" token garbage (heuristic: > 60% of the words in
  the last 300 characters; `degen_lb.py`). One more, at 71k, slips into "la l l l" mid-answer.
  - Their contexts: 35,768, then 94,639-122,462 tokens. Seven of the eight sit among the 28 items with >= 90k context.
  - Canonical shows none of this on the same items.
  - On these 8 items R6n scores 0/8 and canonical 1/8. On the other 92 items, R6n .489 vs canonical .457.
  - First-pass length stops: R6n 13%, canonical 2%. The 4096-token retries do not recover the degenerate items.

### Readings, 9s-mc (no decision)

- **QuALITY:** R6n is above canonical, +.170, 23 won / 6 lost; the CI excludes 0 with article clusters (10) and
  with items. R6n ties the E4B source exactly (.810 vs .810, 11/11), where canonical sits -.170* below it.
  The receiver is still +.100* above R6n.
- **LongBench v2:** R6n ties canonical, +.020 [-.090, +.127], 15/13. Both maps score above the E4B source; R6n's
  margin, +.110, has a CI just above 0 (+.100 with the CI touching 0 when retries are merged). Canonical's margin, +.090,
  is n.s. The receiver is +.120* above R6n.
- **New failure mode:** R6n degenerates into token garbage on 8-9 of the longest LongBench v2 contexts (mostly >= 90k).
  Canonical does not. These are longer than anything in RULER / MRCR / LoCoMo (32k cap) or QuALITY (< 8k).
- **Engine check:** canonical on vLLM matches HF on both evals (+.000, +.022, n.s.).
- **Caveats:**
  - n = 100, one seed, first pass.
  - QuALITY has only 10 articles, hence the wide clustered CI.
  - The references are the 10-25 rows, not re-decoded.

**GPU time (MC half).**
- vLLM server on GPU 3: 08:44-09:23 UTC.
- Exports on GPU 2: 08:47-09:22.
- About 1.3 GPU-hours in total.

The server is stopped, and GPUs 2 and 3 are free. GPUs 0 and 1 were not touched.

**Artifacts (MC half).**
- On the b300, in /root/kvt/fixg/screen9/:
  - `{eval_mc.sh, chain_mc.sh, analyze_mc.sh, degen_lb.py}`, `eval_{quality_chat,longbench2_chat}_*.log`;
  - `analyze_quality_chat{,_byitem,_merged}.txt` and `analyze_longbench2_chat{,_ctx,_merged,_degenerate}.txt`.
- Rows: `/root/kvt-s9/results/{quality_chat,longbench2_chat}@off/mapped/gemma-4-e4b__gemma-4-31b/`. The R6n rows are also
  copied into /root/kvt/results.
- Copies: `/workspace/kvt/fixmaps_20261030/gemma/screen9/` (rows/, scripts/, analyses, logs).
- Code: `scripts/fixg_s9_analyze.py` (new `--merged`, `--ctx-edges`; default output unchanged) and
  `configs/pipelines/fixg-screen9-mc.toml` on fixmaps-gemma.

## Round 10b (fixg R10b): finer band oracle, native `k_g` on 2 or 3 of the deep globals (diagnostic, decoded on vLLM)

**Question.** R10's deep band (native `k_g` on globals 35-59) gave .383 against canonical .117. On Qwen, native k+v on
just the 4 middle-deep attention layers (35-47) recovered everything (.767 vs .117), and the last 4 layers did nothing.
Does Gemma also localise to a few middle-deep globals?

**Arms (one knob vs R10's deep band: which deep globals get native `k_g`).** The canonical map sup1k_tad_nu4_p128_tok
(b8437603d47f1de5) with native `k_g` on:
- A: globals 35 and 41 only: `map:sup1k_tad_nu4_p128_tok+natk_g@L35_41`, **7a7d47faf5a7a684**;
- B: globals 47, 53 and 59 only: `map:sup1k_tad_nu4_p128_tok+natk_g@L47_53_59`, **3aa4bc04725f176b**.
A and B split R10's deep band in two. The k_eq_v value is derived from `k_g`, so it follows. The other globals and every
sliding slot stay mapped. Nothing was fitted.

**Held fixed (= R10 and the vLLM canonical rows 1990f8c611b643f6).** Everything except `oracle_layers`:
- vLLM decode (gemma-4-31b, `--language-model-only`, server gemma-4-31b-b300g1 on GPU 1 :8107, gpu util .75);
- prefixes built on GPU 0 with the real HF 31B for the native slots;
- docmath@on, thinking on, budget_first 16384, no retry, seed 0, loop stop, temp 1.0 / top_p .95 / top_k 64;
- pinned E4B ee0ef602 / 31B 842da379;
- the 60 screen-20 ids (= docmath dev; 0 missing), KVT_DURABLE=/root/kvt-fixg-durable.

No code change: R10's checkout /root/kvc-fixg-band (98975adb). The new pipeline is
`configs/pipelines/fixg-r10b-band-fine.toml`. Steps were run by exact key with `python -m kvt step`
(/root/kvt/fixg/r10b/eval.sh). R10's GPU smoke already covers the splice (bit-exact inside and outside the band). The
step's own log confirms that only the named layers were spliced (`[oracle_mix] ... k_g L35 / L41 ... layers 2`; B: L47 /
L53 / L59, layers 3).

**Injection verified.** `external_prefix_cache_hits_total` went 0 -> 2.50M (A) -> 5.00M (B). That is the same 2.50M per
arm as R10.

**Realized relative `k_g` error the splice removed** (the first 6 items, mean per layer):
- A: L35 .95, L41 .86 (mean .90);
- B: L47 1.09, L53 .95, L59 1.08 (mean 1.04).

| arm | all | 0-16k | 16k-64k | 64k+ | cap % | loop % | think closed % | median gen tok | acc finished |
|---|---|---|---|---|---|---|---|---|---|
| **A: native k_g L35, L41** (7a7d47faf5a7a684, vLLM) | **.400** | .50 | .40 | .30 | 0 | 0 | 100 | 2712 | .40 (60) |
| **B: native k_g L47, L53, L59** (3aa4bc04725f176b, vLLM) | **.300** | .35 | .25 | .30 | 0 | 2 | 98 | 2114 | .31 (59) |
| R10 deep band L35-59 (34444d7bdf392582, vLLM) | .383 | .45 | .35 | .35 | 0 | 0 | 100 | 2332 | .38 (60) |
| canonical (1990f8c611b643f6, vLLM) | .117 | .20 | .05 | .10 | 0 | 8 | 92 | 4468 | .13 (55) |
| natg, all 10 globals (dcfba7d3da504962, **HF**) | .450 | .45 | .45 | .45 | 0 | 0 | 100 | 1942 | .45 (60) |

Paired 95% bootstrap CIs (10,000 resamples, seed 0; * excludes 0), won / lost items, n = 60:
- **A - canonical: +.283 [+.167, +.400]*, +17 / -0.** By bucket: +.30* / +.35* / +.20*.
- **B - canonical: +.183 [+.083, +.283]*, +11 / -0.** By bucket: +.15 [.00, +.30] / +.20* / +.20*.
- **A - B: +.100 [-.017, +.217] n.s., +9 / -3.** By bucket: +.15 [.00, +.30] / +.15 n.s. / .00.
- **deep band (R10) - A: -.017 [-.067, +.033] n.s., +1 / -2.**
- **deep band (R10) - B: +.083 [-.000, +.183], +7 / -2** (the CI just touches 0).
- Across engines (HF natg vs vLLM rows; the R3 engine control measured HF canonical - vLLM canonical at +.017 n.s.):
  - A - natg: -.050 [-.150, +.050] n.s. (+3 / -6);
  - B - natg: -.150 [-.250, -.050]* (+1 / -10).
- Loop stops: A 0% in every bucket. B 0 / 0 / 5% (1 item at 64k+). Canonical 0 / 5 / 20%.

### Readings (no decision)

- **Two middle-deep globals carry R10's whole deep-band gain.** Native `k_g` on only 35 and 41 scores .400. That ties the
  5-layer deep band (.383; -.017 n.s., 1 / 2) and is within -.050 n.s. of natg on all 10 globals (cross-engine). It wins
  17 items and loses 0 against canonical, in every bucket. This matches Qwen, where the middle-deep layers carried it.
- **Unlike Qwen, the last globals are not inert.** 47, 53 and 59 alone give +.183* (11 / 0). Their score sits below natg
  (-.150*). A - B is +.100, but n.s. (9 / 3), and at 64k+ the two tie (.30 each).
- **The gains are not additive.** A's +.283 plus B's +.183 is .467, but the union (R10 deep band) gives +.267. Once 35
  and 41 are native, 47-59 add nothing measurable.
- **Error size does not order the effect within the deep band.** The map's `k_g` error is lower on 35 and 41 (.90) than on
  47-59 (1.04), yet 35 and 41 give the larger gain. This partly loosens R10's depth-versus-error confound, though A also
  splices 2 layers against B's 3.
- One seed, n = 60, on the docmath dev items (the screen-20 set). Diagnostic only; no confirm-set run.

**GPU time.**
- GPU 1: the vLLM server, 08:41-09:31 UTC.
- GPU 0: prefix builds (E4B + HF 31B), 08:43-09:31.
- A ran 08:43-09:07, then B ran 09:07-09:31.
- About 1.7 GPU h in total.

The server is stopped, and GPUs 0 and 1 are free with no process of mine. GPUs 2-3 and /root/kvt/fixg/screen9 were not
touched.

**Artifacts (b300).**
- Rows: `/root/kvt/results/docmath@on/mapped/gemma-4-e4b__gemma-4-31b/{7a7d47faf5a7a684,3aa4bc04725f176b}.jsonl` and their
  `.scores/`, also in /root/kvt-fixg-durable.
- `/root/kvt/fixg/r10b/{eval.sh,eval.log,analyze.sh,analyze.txt,vllm_start.log}`.
- Copies: `/workspace/kvt/fixmaps_20261030/gemma/band_fine/` (rows/, scripts, the pipeline, logs, analysis).
