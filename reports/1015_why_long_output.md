# 1015 — Why do generic KV maps fail on long outputs? (1.7B → 8B, KVLingo)

Status 2026-10-16 ~02:00 UTC. Claim → controlled evidence → verdict, then the training changes each supported finding
implies (ranked, **untested**). Numbers from `tools/why_long_output.py` (data), `tools/why_long_p0.py` /
`tools/why_long_p1.py` (baselines, controls), `tools/why_long_summary.py` (tables); raw tables on the pod in
`/root/why_long/{tables,p0,p1}.md`, copies in `/workspace/lambda_OT/kvt/analysis/why_long/`. Plan of the baselines:
`scratchpads/1015_why_baselines_plan.md`. Items marked *not run* are built and tested but did not get GPU time (GPU 2
was handed to round 2, §7); their exact commands are in `/root/why_long/queue2.other_session.txt` on the pod.

## 0. TL;DR

**Update 2026-10-16 (rounds 3–4): see §10.** Generic maps G1n8 / G2n8 (8 source layers, broad generic base, converged
generic stage 2) beat 1.7B on DevEval (+.05, CI excludes 0) and still lose on ZebraLogic (G2n8 −.085). The why: a
source-layer capacity + coverage problem for the read; exposure-amplification drift for long reasoning.

| hypothesis | verdict | the deciding evidence (n) |
|---|---|---|
| **H1 compounding** (errors accumulate along a long output) | **supported, as exposure amplification** — not as accumulation in the cache (the cache is fixed) | on its OWN trajectory a generic map's per-token KL is 2.2–2.7× its teacher-forced KL by tokens 256–2k (task map ≈ 1.0–1.3; ZebraLogic, 50 items); the sampler hazard ratio rises to 1.8–3.2×; swapping in 8B's native cache at the first divergence (~token 32) rescues ~100% of failed ZebraLogic items, at token 1,024 only 34% [22, 46] (pooled generic, 64 items) |
| **H2 recall** (exact look-ups from the context fail) | **not supported** as the mechanism (a DevEval-only partial effect) | normalised by context dependence, copy tokens lose LESS context information than other tokens on all 4 benches; on-policy events at "8B wants to copy" positions are ~2× more likely for generic than for the task map only on DevEval (OR 8.5–9.4 vs 4.8) |
| **H3 query mismatch** (map fine for web queries, wrong for reasoning queries) | **not supported** | generic ÷ task ratio of the context-only attention error, reasoning vs web queries = 1.11–1.17 on ZebraLogic, but a query-agnostic isotropic noise cache gives 1.20 (≈ 1.0 on the other benches) |
| "front-loaded error" / "values are the problem" (preliminary readings) | **retracted** | per unit of context dependence the loss RISES with position; generic KEYS cost more KL than generic values (K effect .071 vs V effect .040, ZebraLogic, 50 items) and keys are far more sensitive per unit of error |
| linear map family too weak? | **no (ZebraLogic)**; DevEval *not run* | the in-sample oracle linear map reaches 8B: .785 vs 8B .79 / task .79 (200 items) |

**Mechanism in one paragraph.** A generic map reconstructs non-web contexts (puzzles, code, meeting transcripts) much
worse than an in-domain map (centred R² of keys .35–.60 vs .61–.88; values .15–.47 vs .47–.90). Where the task map's
advantage comes from depends on the bench: on ZebraLogic its stage-1 ridge base on in-domain documents alone closes 95%
of the gap; on DevEval the base closes none of it and the in-domain trace distillation closes all of it. The resulting per-token error is small
(teacher-forced KL .06–.13 nats on ZebraLogic / DevEval, smaller than 1.7B's), but under the eval sampler it emits a
token 8B would essentially never produce (p < .01) every ~100–200 tokens, from the first sentence on. With a single
answer token that is one small draw; with a thousands-token response the model is pushed onto its own off-distribution
prefix, where its error grows 2–3× (exposure amplification) and, after ~1k tokens, the trajectory is mostly
unrecoverable even with the correct cache. Errors are not concentrated on exact look-ups, not specific to reasoning
queries, and come more from keys than values.

## 1. Setup

* Maps (1.7B → 8B, KVLingo): generic **old** `rc-a11b3dc31fd7` (FineWeb, L1024), generic **reasoning chat**
  `rc-3ba4e6d11ff0` (best generic), generic **FineWeb 1k** `rc-ba298e701117`, per-bench **task** maps
  (`rc-d20f4e599ee7` ZebraLogic, `rc-15cdc8b30cb2` QuALITY, `rc-90962817986b` DevEval, `rc-4b3e9ddea946` QMSum).
  Each loaded explicitly from its own store (`$LOT/kvt` or `$LOT/kvt_dc_h200`), digests checked against the eval rows.
* References: **8B split** (8B prefills the context itself through the same split path: numerical floor), **1.7B
  native**, **8B question-only** (context removed), **mean predictor / token-shuffled** K-V floors.
* Controls built for this report (diagnostic only, local store, never results): **oracle** = the task recipe fit
  IN-SAMPLE on the scored eval contexts + 8B's own eval responses (`kvt/taskdata.py` `<eval>_evalctx`;
  `rc-363f884710b4` ZebraLogic, `rc-a196c7ba002c` DevEval); **null map** = `rc-a11b3dc31fd7` with the new control field
  `learned.pair_shuffle="cross_doc"` (`rc-a0df95f05330`: stage-1 rows and stage-2 source prefixes from the NEXT
  document, so the map carries no token information given position; `kvt/distill.py`, `kvt/learn.py`,
  tests `tests/kvt/test_pair_shuffle.py`, default path bitwise unchanged).
* Teacher-forced (TF) analyses: first 50 eval items per bench, 8B's own eval response (first ≤ 2,048 tokens; KL =
  `TraceKL` exactly: verified equal to 6 digits). On-policy: every arm's own eval trajectories (ZebraLogic 200, DevEval
  500, QMSum 274, QuALITY-think 200), scored by 8B.
* CIs: 95% bootstrap over **clusters** (ZebraLogic puzzle, DevEval repository, QMSum meeting, QuALITY article; never
  tokens), paired for every contrast. Small / n.s. differences are ties.

## 2. The phenomenon, measured

| bench (TF, 50 items) | tokens / item | old generic | reasoning chat | FineWeb 1k | task | 1.7B | 8B q-only |
|---|---|---|---|---|---|---|---|
| QuALITY, reasoning OFF (the answer letter) | 1 | .615 | .750 | .598 | .386 | 2.587 | 1.518 |
| ZebraLogic | 2,048 | .100 | .058 | .085 | **.012** | .220 | .265 |
| QuALITY, reasoning on | 852 | .320 | .264 | .306 | .175 | .866 | .713 |
| DevEval | 449 | .131 | .098 | .129 | **.047** | .457 | .303 |
| QMSum | 82 | 1.055 | .875 | 1.047 | .558 | 1.686 | 2.627 |

Token-mean KL(8B ‖ arm), CIs ±5–15% relative (tables). Per token, generic maps are much closer to 8B than 1.7B is,
on short AND long outputs — so per-token KL to 8B does not predict long-output accuracy across model types (1.7B is
self-consistent: .595 on ZebraLogic). The failure must come from what happens on the arm's own trajectory (§3).

## 3. Claims, controls, verdicts

### C1 — H1 compounding: supported as exposure amplification

*Control 1: normalise by context dependence.* F = Σ(KL_map − KL_split) / Σ(KL_q-only − KL_split) = the fraction of the
context's information the map loses, by response position (`plots/1015_why_F_position.png`):

| F (ZebraLogic, 50 items, balanced panel) | 0–64 | 64–256 | 256–1k | 1k–2k | early − late |
|---|---|---|---|---|---|
| old generic | .14 | .28 | .59 | .67 | −.43 [−.54, −.35] |
| reasoning chat | .09 | .15 | .36 | .37 | −.24 [−.30, −.19] |
| task | .007 | .013 | .10 | .11 | −.09 |

The raw KL is highest early only because early tokens depend most on the context; per unit of dependence the loss
RISES (also on DevEval .26 → .50 and QMSum .39 → .48; QuALITY flat). The same holds on context-dependent tokens only and
after entropy standardisation. **"Front-loaded" is retracted.**

*Control 2: own trajectory vs 8B's (same items, teacher-forced both ways).* KL along the arm's own eval trajectory ÷
KL on 8B's response, by position (`plots/1015_why_exposure.png`):

| ratio (50 items) | 0–64 | 64–256 | 256–1k | 1k–2k |
|---|---|---|---|---|
| ZebraLogic old generic | 1.15 [1.01, 1.29] | 1.69 [1.46, 1.96] | 2.55 [2.09, 3.02] | 2.20 [1.80, 2.68] |
| ZebraLogic reasoning chat | 1.11 | 1.70 | 2.43 | 2.74 [2.11, 3.43] |
| ZebraLogic task | 0.97 | 1.26 | 1.07 | 1.04 [0.93, 1.17] |
| QuALITY-think generic (3 maps) | 0.94–1.05 | 1.10–1.22 | 1.51–1.64 | 1.5–2.0 (n 8–13) |
| QuALITY-think task | 1.02 | 1.00 | 1.33 | 1.27 |
| DevEval generic / task | 0.9–1.3 | 1.0–1.2 | 1.35–1.56 / 1.31 | — |

The sampler-based hazard tells the same story (ZebraLogic, 50 items): the chance that the eval sampler emits a token
8B gives p < .01 is 1.1–2.7 per 1k tokens at 1k–2k under teacher forcing but 3.6–4.9 observed on the own trajectory
(ratio 1.8–3.2, CIs exclude 1; at 0–64 tokens the ratio is 1.0–1.2); the task map's ratio stays ≈ 1. Exposure amplification grows with position for generic maps only.

*Control 3: causal re-anchoring (ZebraLogic).* Take FAILED generic trajectories, keep their first k tokens, continue
with 8B's native cache vs (control) the generic cache — same item seed stream, same 8,192 budget:

| hand-over | n items | native cache | mapped cache | 8B from scratch on these items | rescued share of the gap |
|---|---|---|---|---|---|
| first divergence (median token 32) | 51 (2 maps pooled) | .82 | .10 | .77 | 1.09 [0.97, 1.26] |
| token 1,024 | 57 | .28 | .04 | .74 | **0.35 [0.22, 0.49]** |

At the first divergence the trajectory is still fully recoverable; after 1,024 generic tokens only a third of the
failures can be rescued even with the correct cache. The damage is in the trajectory, accumulated early-to-mid
response.

*Calibration of "divergence".* 8B's own sampler practically never emits p < .01 tokens, so a p < .01 "onset" is
guaranteed for any imperfect arm (task map: 49% of trajectories, still .73 correct). A calibrated definition (first
64-token window whose NLL under 8B exceeds the 99th percentile of 8B's own trajectories at that position) gives the same
picture: every generic trajectory crosses in its FIRST window (median token 64; ZebraLogic, QuALITY), the task map at
median token 734 (94%), 8B itself at 1,436 (86%: long trajectories have many windows).

**Verdict: H1 supported** in the exposure-bias sense: per-token error on the map's own prefix grows to 2–3× its
teacher-forced level, and long trajectories become unrecoverable. Not supported in the "uniform small error" sense
(the loss grows with position even under teacher forcing, and its scale differs by token type).

### C2 — H2 recall: not supported as the mechanism

| F by token class (fraction of context information lost, 50 items) | context copy | self copy | other | copy − other |
|---|---|---|---|---|
| ZebraLogic old generic | .12 | .65 | .41 | −.29 [−.32, −.25] |
| QuALITY-think old generic | .11 | .59 | .50 | −.39 |
| DevEval old generic | .39 | .53 | .44 | −.05 [−.17, .02] |
| QMSum old generic | .21 | .07 | .41 | −.20 |

(context copy = completes a context 4-gram not earlier in the output; 2–4% of tokens.) Copy tokens are recovered as
well as or better than other tokens per unit of context dependence; DevEval's raw 5× copy-token excess was their 5×
higher context dependence. On-policy, events at positions where 8B's argmax would copy from the context are more likely
for every map (adjusted for position and 8B entropy): odds ratio generic vs task — ZebraLogic 1.5–4.8 vs 2.5 [1.1, 5.4];
QuALITY 1.8–3.1 vs 1.8; QMSum ≈ 1 vs 1.0; **DevEval 8.5–9.4 vs 4.8 [3.5, 6.3]**. **Verdict: not supported**, except
that on DevEval copy positions are ~2× more error-prone for generic maps than for the task map.

### C3 — H3 query mismatch: not supported

The earlier "ratio < 1" was a context-mass effect (response queries put less mass on the context). With the
CONTEXT-renormalised attention-output error (Σ_ctx p v / Σ_ctx p; native queries on the mapped context K/V):

| ZebraLogic (50 items) | web → response ctx-error | ratio | ÷ task-map ratio (DiD) |
|---|---|---|---|
| old generic | .98 → 1.03 | 1.06 | 1.17 [1.15, 1.18] |
| reasoning chat | 1.09 → 1.10 | 1.01 | 1.11 |
| task map | .30 → .28 | 0.91 | — |
| **isotropic K+V noise at generic's error norms (query-agnostic)** | 1.04 → 1.13 | 1.09 | **1.20** |

A cache error that cannot depend on the query shows the same (larger) DiD, so the generic map's DiD is mechanical
(reasoning queries spread attention over more of the context). Full-error DiD ≈ 0.9–1.03 on QuALITY / DevEval / QMSum
(P0). **Verdict: not supported.**

### C4 — Where the error is: keys (more), values (structured), stage-1 domain

*K/V reconstruction with floors* (RoPE-free keys, first token excluded, centred R² = 1 − ‖Δ‖² / ‖X − mean‖²;
raw key cosine is high even for the mean predictor, .80, so it is not used):

| centred R², K / V (50 docs) | ZebraLogic | DevEval | QuALITY | QMSum |
|---|---|---|---|---|
| old generic | .52 / .36 | .35 / .15 | .60 / .47 | see tables |
| reasoning chat | .47 / .34 | .30 / .14 | .56 / .46 | |
| generic stage-1 base (no distillation) | .57 / .39 | .40 / .18 | .65 / .49 | |
| task map | .88 / .90 | .61 / .47 | .66 / .53 | |
| task stage-1 base | .90 / .92 | .67 / .51 | .72 / .57 | |
| mean predictor / token-shuffled (floors) | 0 / 0, −.76 / −.64 | 0 / 0 | 0 / 0 | |
| null map / FineWeb held-out | *not run* | | | |

The in-domain stage-1 base already has all of the task map's reconstruction advantage (distillation lowers R² for
both families while lowering KL). The three generic maps share one base and have nearly identical K/V errors yet
differ in accuracy (.185 / .395 / .35), so reconstruction explains generic-vs-task, not differences among generics.

*Teacher-forced K/V factorial (ZebraLogic, 50 items; generic = reasoning chat; `plots/1015_why_kv.png`):*

| cache | KL | sampler hazard / 1k |
|---|---|---|
| 8B K + 8B V | .001 | 0.0 |
| **generic K** + 8B V | **.072** | 8.3 |
| 8B K + **generic V** | **.041** | 2.6 |
| generic K + generic V | .058 | 6.4 |
| task K + generic V / generic K + task V | .042 / .048 | 3.0 / 5.2 |
| task K + task V | .012 | 0.4 |

K effect .071 vs V effect .040 (paired difference .031 [.026, .036]); the effects are strongly sub-additive
(interaction −.054). *Matched-magnitude perturbations of the native cache:* isotropic noise at the generic map's
per-head K-error norm → KL .16, at its V-error norm → .010; noise at the OTHER kind's relative error → K 4.7, V .007; the
generic residual token-shuffled → K .32, V .031. Keys are orders of magnitude more sensitive per unit of error; the
generic map's actual key error is less harmful than random error of the same size (.072 vs .16: its errors lie in
low-impact directions), its value error MORE harmful than random (.041 vs .010: structured, aligned with what the
queries read). DevEval factorial: *not run*. **Verdict: correction 7 confirmed — "the task map fixes values" retracted;
generic keys carry the larger share of the damage; the task map's gain sits in its in-domain stage-1 base.**

### C5 — Is the linear map family the bottleneck? (oracle capacity)

| ZebraLogic, 200 items | accuracy |
|---|---|
| ORACLE (task recipe fit in-sample on the eval contexts + 8B's eval responses) | **.785** (157 correct / 1 wrong / 42 out of budget) |
| task map (other puzzles) | .79 |
| 8B | .79 |
| best generic / 1.7B | .395 / .595 |

The oracle's in-sample val trace KL went .033 (its stage-1 base) → .005. On ZebraLogic an out-of-sample in-domain
linear map is already at 8B: **the linear per-token family is not the bottleneck.** DevEval (task .306 vs 8B .380):
*not run*. Caveat: stage 2 of the oracle is the task recipe (trace KL), not the generic FineWeb continuation recipe —
corpus-mode distillation always draws FineWeb, so the generic recipe cannot be fit to these contexts without new code;
stage 1 (ridge on the eval contexts) is the generic recipe.

### C6 — What the task map changes vs the generic map

* **Where (data): the stage-1 base on in-domain documents.**
  - The task base is ≥ the task map in centred R² on every bench.
  - End-to-end, the same 50 items and the same teacher, 95% CIs over puzzles (F = share of the context's
    information lost; 1.0 = as bad as question-only):

    | ZebraLogic, 50 puzzles | TF KL | F | top-1 |
    |---|---|---|---|
    | generic stage-1 base alone (shared by the 3 generic maps) | .279 [.263, .294] | 1.05 [1.03, 1.08] | .882 |
    | old generic map (base + FineWeb distill) | .100 [.093, .107] | .38 [.36, .39] | .928 |
    | reasoning-chat generic map (base + chat distill) | .058 [.053, .063] | .22 [.21, .23] | .945 |
    | **task stage-1 base alone** (ridge on unlabeled task documents) | **.027 [.023, .030]** | **.099 [.088, .109]** | .968 |
    | task map (task base + trace distill) | .012 [.011, .014] | .044 [.040, .048] | .974 |

  - Paired decomposition of the task map's gain over the generic base:
    - stage 1 (generic base → task base): .252 [.238, .266];
    - stage 2 (task base → task map): .014 [.012, .017];
    - **stage 1's share: .95 [.94, .95]**.
  - The generic ridge base alone carries no usable context on ZebraLogic (F ≈ 1, the question-only level). Its
    distillation recovers part of it; a ridge fit on unlabeled in-domain documents recovers almost all of it, with
    no labels, queries or traces.
  - On ZebraLogic **this agrees with the K/V reconstruction result** (task base R² .90/.92 ≥ task map .88/.90;
    generic base .57/.39).
  - **DevEval is different** (32 items / 9 repositories; the bases pass covered 32 of the 50 items):

    | DevEval | TF KL | F | KL on context-copy tokens |
    |---|---|---|---|
    | generic stage-1 base | .244 [.206, .290] | .89 [.84, .92] | 1.40 |
    | task stage-1 base | .244 [.197, .292] | .89 [.79, .94] | 1.34 |
    | old / reasoning-chat generic maps | .125 / .092 | .45 / .34 | .66 / .50 |
    | task map | .042 [.038, .046] | .15 [.14, .16] | .11 |

    Paired: stage 1 gives .000 [−.006, .011] and stage 2 gives .202 [.157, .245], so stage 1's share is 0.

    On code, the in-domain ridge base reconstructs K/V much better (R² .67/.51 vs .40/.18), yet end-to-end it is
    exactly as useless as the generic base: both lose ~90% of the context. The whole task gain there comes from the
    trace-distillation stage. **So the K/V R² result and the KL result agree on ZebraLogic but NOT on DevEval:**
    reconstruction fidelity is not sufficient, and the "stage-1 domain is the lever" reading holds for ZebraLogic only.
  - Zero-training accuracy of the task base alone (M3a): §7.
* **Where (layers):** generic V R² is worst in layers 9–17 (.24–.25 on ZebraLogic vs .89 task); the task map lifts every
  band (tables §K/V reconstruction).
* **Where (tokens / positions):** 79–99% of the generic − task KL mass is on "other" tokens (ZebraLogic 87%, DevEval 80%;
  context copies 1–6%, DevEval 17–19%); by position 70–90% sits in tokens 64–1,024 (QMSum: the first 64).
* **Not where:** query-specific attention (C3), copy tokens (C2).

### C7 — Why short outputs survive

The answer letter of reasoning-off QuALITY has generic KL .60–.75 and top-1 agreement .58–.72 (task .74, 1.7B .42): the
single token is no better reproduced than a long-output token — it is just ONE draw, with no own-prefix to amplify the
error (C1). Generic maps tie 1.7B there because 1.7B is far worse on that token (KL 2.6), not because the map is
good.

## 4. Implied training changes (ranked; **untested** — proposals only)

| rank | change (one knob) | evidence | predicted effect | test (one knob, paired) | cost | refuted if |
|---|---|---|---|---|---|---|
| 1 | **Context-type coverage, in BOTH stages:** (1a) stage-1 `base.corpus` = FineWeb + non-web context types (code files, structured puzzles / tables, transcripts); (1b) stage-2 distillation documents of the same types (continuations / chat answers ON such contexts) — two separate one-knob runs off the best generic | ZebraLogic: an in-domain ridge base alone closes 95% of the generic-base → task-map KL gap (.279 → .027, beating the best distilled generic .058); DevEval: the base closes ~0% and in-domain stage-2 supervision closes all of it (.244 → .042); the oracle shows the linear family suffices (ZebraLogic) | (1a) ZebraLogic TF KL toward ~.03 and accuracy clearly above .395, little change on DevEval; (1b) DevEval TF KL toward ~.05 and pass@1 above .224 | each arm vs `rc-3ba4e6d11ff0`, same shape / steps; held-out FineWeb KL and R² must not drop; ZebraLogic 200 + DevEval 500, paired, decontaminated (13-gram) against both evals | ~1 GPU-h per fit + ~1.5 h evals | (1a) R² rises but KL / accuracy do not on ZebraLogic; (1b) no DevEval gain — then the task maps' advantage needs task-specific QUERIES / answers, not just context types |
| 2 | **On-policy (student-rollout) distillation:** stage-2 continuations sampled by 8B ON THE MAPPED CACHE, teacher = 8B native on the same prefix | exposure ratio 2–3× by 1k tokens (generic only); re-anchoring at 1,024 rescues only 35% | own/teacher-forced KL ratio → ~1; fewer out-of-budget rambles; accuracy up on long outputs, no change on letters | `continuation_source` student vs next on the best generic recipe (another session has just added `continuation_source='student'`, `kvt/distill.py` caed631f / `tools/onpolicy_distill.py` — test there) | ~1.5 GPU-h | the exposure ratio stays > 1.5 at 1k–2k, or accuracy is a tie |
| 3 | **Key-focused objective:** add the attention-logit term on 8B's queries (`loss_attn_map` > 0, or a q·Δk loss), or extra rank for K only | K effect > V effect; keys ~100× more sensitive per unit error | K effect (KgVn − KnVn) drops; TF KL down 20–40% | `loss_attn_map` 0 → w on the best generic, everything else fixed | ~1 GPU-h | KgVn − KnVn unchanged, or overall KL unchanged |
| 4 | **Context-dependence-weighted KL** (weight a token's KL by 8B's KL with vs without context) | F rises with position (late tokens lose more of the context per unit dependence) | late-position F down | weight knob only | ~1 GPU-h | F curve unchanged |
| 5 | Query-matched (reasoning-query) training of a generic map | H3 not supported (DiD = noise level) | none expected | — | — | — |

Ranks 1 and 2 address different stages of the same failure (1: the per-token error on non-web contexts; 2: its
amplification on the own trajectory); they should be tested separately, then combined.

## 5. What each number rests on / limitations

* TF: 50 items per bench (ZebraLogic 50 puzzles; DevEval 50 items in 9 repositories — repository CIs are wide; QMSum 26
  meetings; QuALITY 50 articles). On-policy: 200 / 500 / 274 / 200 trajectories. Re-anchoring: 32 failed items per map
  (2 maps; 64 pooled). Oracle: 200 ZebraLogic items. K/V factorial and perturbations: ZebraLogic 50 items (DevEval
  *not run*). H3: query-agnostic noise arm on ZebraLogic only.
* Not run (no GPU time): the trained **null map** (`rc-a0df95f05330`, `pair_shuffle="cross_doc"` — code, CPU tests and
  config ready) and every null-normalised number (null-map TF / K-V / on-policy rows); the **DevEval oracle**
  (`rc-a196c7ba002c`, task data `deveval_evalctx` built); the DevEval K/V factorial (`tf2 --controls`); the 1.7B
  on-policy rows; K/V reconstruction on held-out FineWeb; the QuALITY / QMSum stage-1 bases; the generation K/V swap;
  the secondary matched-error task map (partially shuffled training). Normalisations therefore use question-only
  (not the null map) as the no-context reference.
* K/V perturbations keep position 0 (the attention-sink token) at the generic map's own error.
* Swap arms use the reasoning-chat generic map; re-anchoring the old and the reasoning-chat maps.

## 6. Files

Code: `tools/why_long_output.py`, `tools/why_long_summary.py`, `tools/why_long_p0.py`, `tools/why_long_p1.py`,
`tools/why_long_plots.py`, `kvt/distill.py` + `kvt/learn.py` + `kvt/runconfig.py` (`pair_shuffle` control),
`kvt/taskdata.py` (`<eval>_evalctx` oracle data); tests `tests/kvt/test_why_long_output.py`,
`tests/kvt/test_pair_shuffle.py`. Plots (gitignored): `plots/1015_why_F_position.png`, `plots/1015_why_exposure.png`,
`plots/1015_why_kv.png` (+ the earlier `1015_why_{kl_position,copy,onpolicy}.png`).

## 7. Round 2: training against wandering

Plan and reviews: `scratchpads/1015_why_round2_review.md`, `scratchpads/1015_long_output_robustness_plan.md`. Single GPU
(GPU 2). Every new map is generic: no task labels, no eval data.

### 7.1 Pre-registered (written before any round-2 result)

* **M1 round 1 (on-policy rollouts)** vs **C (matched off-policy control)** share almost everything:
  - the init: rc-3ba4e6d11ff0's final map is the stage-2 base, and a fresh rank-16 adapter starts exactly at it;
  - the data: the same 1,280 + 100 AM reasoning prompts (rc-3ba4's rows, prompt cap 8,192, responses ≥ 1,024), a
    rollout cap of 2,048 (natural stop), seed 0, steps / lr / early stopping as rc-3ba4;
  - the **identical held-out selection set**: rc-3ba4's own rollouts on the 100 held-out prompts, generated once and
    cached; selection is always by forward KL.
* **The only knob is who samples the supervised turn.** In M1 it is 8B on the init map's cache (the eval path); in C it
  is 8B native. Loops are kept and counted in both.
* **Primary contrast: M1 − C on ZebraLogic 200**, paired, puzzle-clustered CIs.
  - *Success* = ≥ +.10 with the CI excluding 0, **and** the late (1–2k token) own-trajectory ÷ teacher-forced KL ratio
    moves toward ≈ 1 (task map 1.04) while C's does not.
  - Anything smaller is a tie.
  - M1 − rc-3ba4 is reported but is not causal (it adds steps and new supervision).
  - DevEval and QMSum are no-harm checks only.
* **M2** (reverse KL on M1's identical rollouts) runs only after the temperature check (§7.2), and must beat it.
* **Round 2 of M1 runs only if M1 − C ≥ +.05.** In that case, rollouts are aggregated across rounds (DAgger).
* **M3** (domain-adapted generic, no labels) has two arms:
  - (a) the task's stage-1 base alone, no stage 2 (zero training);
  - (b) that base + a fresh rc-3ba4 stage 2 (only if (a) is promising).
  - Shape confound: the task base is stride-1 at natural length. This is noted, not yet controlled.
* Precision: rollouts run on the bf16 eval path (CUDA graphs, as kvt.reason); the map trains in fp32.

### 7.2 Tier 0 — zero-training checks

**Context attention by output position** (teacher-forced on 8B's responses, sampled layers, each map's own run ÷ native
8B):

| ZebraLogic, 50 puzzles | 0–64 | 64–256 | 256–1k | 1–2k |
|---|---|---|---|---|
| old generic ÷ native | .93 | .91 | .91 | .90 |
| reasoning-chat generic ÷ native | .94 | .92 | .84 | .80 |
| FineWeb-1k generic ÷ native | .92 | .89 | .86 | .84 |
| task map ÷ native | .99 | .99 | .98 | .98 |

The mapped context gets 6–8% less attention from the first token. For the reasoning-chat map the deficit grows to 20% by
1–2k tokens, consistent with the key-scale / flat-attention idea. The QuALITY task map also falls (.89 → .77) and still
performs well, so this is suggestive, not decisive. The causal test is the `key_renorm` eval (*queued*).

**Reflection markers and stopping** (each arm's own 200 ZebraLogic trajectories, thinking part):

| arm | closed </think> | "wait" / "hmm" / re-check per 1k tokens | same, correct vs out-of-budget |
|---|---|---|---|
| 8B native | .83 | 6.3 [6.0, 6.7] | 6.6 / 5.8 |
| 1.7B native | .66 | 5.7 [5.4, 6.0] | 4.7 / 6.3 |
| old generic | .22 | 8.4 [7.8, 9.1] | 8.3 / 7.6 |
| reasoning-chat generic | .43 | 7.3 [6.9, 7.7] | 7.0 / 7.2 |
| FineWeb-1k generic | .38 | 9.4 [8.8, 9.9] | 8.9 / 9.0 |
| task map | .82 | 6.1 [5.8, 6.4] | 6.2 / 5.9 |

* Generic maps reflect 15–50% more often and rarely close the thinking.
* The marker rate is the same in their correct and their out-of-budget trajectories, so "re-check loops" are a mild
  symptom, not the failure itself.
* **Ignored stops:** along every generic trajectory, native 8B's argmax is never </think> before the arm stops
  (0 per 1k thinking tokens). The map does not override 8B's wish to stop; it never reaches a state where 8B would
  conclude.
* **Verdict:** a termination fix (stop supervision) is **not** supported. The trajectory never converges.

### 7.3 Zero-training accuracy (ZebraLogic 200, eval protocol, paired puzzle-clustered CIs)

| arm | accuracy | correct / wrong / out-of-budget / looped | Δ vs best generic rc-3ba4 | Δ vs 1.7B | Δ vs task map |
|---|---|---|---|---|---|
| 8B native | .790 [.735, .845] | 158/1/41/0 | +.395 | +.195 | .000 |
| task map | .790 [.735, .845] | 158/3/39/0 | +.395 | +.195 | — |
| ORACLE (in-sample, diagnostic) | .785 | 157/1/42/0 | +.390 | +.190 | −.005 |
| 1.7B native | .595 [.530, .670] | 119/6/75/0 | +.200 | — | −.195 |
| **M3 (a): task stage-1 base alone** (unlabeled in-domain documents, no stage 2) | **.605 [.535, .670]** | 121/1/73/5 | **+.210 [.140, .290]** | +.010 [−.050, .070] | −.185 [−.245, −.130] |
| best generic rc-3ba4 | .395 [.325, .465] | 79/4/114/3 | — | −.200 | −.395 |

A ridge base fit only on unlabeled in-domain contexts, with no labels, traces or distillation, closes ~53% of the
generic → task gap on ZebraLogic and ties 1.7B. Trace distillation (the task map) adds the remaining .185. This matches
the teacher-forced decomposition (C6). On DevEval the base carries no gain (stage-1 share 0), so arm (a) is expected to
tie the generic base there.

**Temperature check (partial):** rc-3ba4 at sampling temperature .3, same seeds, first pass (4096 tokens):
.130 vs .145 at the canonical .6 (n=200; paired −.015 [−.060, .030], a tie). Outcomes 26 correct / 166 out of budget /
8 looped, vs 29 / 170 / 0. A colder sampler does not help and loops more. The 8192-token retry was interrupted by the
pod move.

**Hardware note:** from ~03:30 UTC all four H200s ran power-brake-throttled (SM ~480 MHz of 1980; reasons 0x88/0x8C).
The temperature run and the first, aborted M1 rollouts were throttled. This affects timing only, not results. The pod
was stopped at ~05:00; resume state is in `instructions/1015_why_resume.md`.

*Pending:*
- the temperature-0.3 retry;
- `key_renorm` eval;
- M3 (a) on DevEval / QMSum;
- M1 / C fits and their ZebraLogic 200 evals.

## 8. Round 3: refocus (why) — new pod 2×H200, 2026-10-16

Plan: `scratchpads/1015_why_refocus.md`. Tool: `tools/why_round3.py` (outputs `/root/why_long/round3/`, summaries
`round3/summary.md`). Goal update from the user (2026-10-16 ~05:15): the why-steps exist to decide how to train ONE
GENERIC map that beats 1.7B native on long outputs (Round 4, §9). (b) is demoted to what is cheap (b0 on CPU, hybrid
and attention-weighted arms riding along in the DevEval teacher-forced pass).

### 8.1 Pre-registered readouts and decision rules (written before any round-3 result)

* **(d1) Compounding at a good read.** `why_long_output.py readout`, ZebraLogic 200, each arm's own eval trajectory vs
  8B's response, first 2,048 tokens: own ÷ teacher-forced KL ratio by position (balanced bins, puzzle-clustered CIs).
  Arms: task stage-1 base (M3a trajectories, TF F .099), task map, rc-3ba4. **Late (1–2k) ratio of the task base
  ≤ 1.3 → compounding is a symptom of the poor read, on-policy training is not needed (G3 skipped); ≥ 1.8 → drift
  persists at a good read, on-policy (G3 / M1 vs C) is justified; in between → ambiguous, G3 only as a filler.**
* **(a2) Matched-R² control on ZebraLogic, zero training.** Exact output-space interpolation W = α_K/α_V · task base +
  (1 − α) · generic base (both "base nu2 uncentered": same source layers). α_K, α_V chosen on the first 50 ZebraLogic
  contexts so that mean centred K/V R² = .67 / .51 (DevEval's task base). TF F on the 50 tf puzzles, plus a same-α
  grid {0, .25, .5, .75, 1} for the F(R²) curve. The interpolated error is generic-shaped by construction (declared).
  **F ≥ .7 → the R² → F cliff is domain-general (code's ridge just sits below it); F ≤ .4 → code is special at equal
  R²; in between → partial.**
* **(a1) DevEval in-sample oracle** `rc-a196c7ba002c` (ridge + trace stage 2 fit on the eval contexts + 8B's eval
  responses): uniform centred K/V R² of its stage-1 base and TF F of base and full oracle, DevEval items (repo-
  clustered). **Oracle base R² ≥ .85 with F ≤ .3 → threshold; R² ≥ .85 with F ≥ .7 → ridge's uniform MSE misses what
  code needs (code needs a learned objective); oracle base R² < .85 → the threshold test is inconclusive (reported
  as such).** The full oracle's F is DevEval's linear-family ceiling.
* **(a0, CPU)** DevEval tf_base per-item F vs context length (terciles, Spearman). Rising F with length → length is a
  confound of "code".
* **(b, cheap only)** b0: per-layer ‖W_map − W_base‖/‖W_base‖, K vs V. In the DevEval TF pass: hybrids K-base/V-map,
  K-map/V-base and map-only-in-layer-thirds (gain share each), and the attention-weighted K/V R² (weights = native
  response-query attention) vs uniform R². Only read as a hint for a generic loss (key- or read-weighted).

### 8.2 Results (filled in as they land)

**(d1) Compounding at a good read — drift persists; only stage-2 supervision removes it.** `readout`, ZebraLogic 200,
each arm's own eval trajectory vs 8B's response (first 2,048 tokens), balanced bins, puzzle-clustered 95% CIs. F proxy
= Σ KL_TF / Σ KL_q-only (the split floor .001 ignored).

| arm (n = 200) | F proxy | own ÷ TF 0–64 | 64–256 | 256–1k | **1k–2k** (own / TF KL) | own p<.01 events / 1k, 1k–2k |
|---|---|---|---|---|---|---|
| rc-3ba4 (best generic) | .225 [.218, .232] | 1.08 [1.01, 1.16] | 1.75 [1.61, 1.91] | 2.42 [2.23, 2.66] | **2.48 [2.21, 2.79]** (.067 / .027) | 3.6 |
| task stage-1 base (M3a) | .104 [.099, .110] | 1.18 [0.99, 1.40] | 1.93 [1.71, 2.16] | 2.51 [2.22, 2.82] | **3.40 [2.89, 3.94]** (.041 / .012) | 2.1 |
| task map | .046 [.044, .048] | 1.04 [0.95, 1.14] | 1.25 [1.09, 1.43] | 1.10 [0.98, 1.26] | **1.07 [0.98, 1.17]** (.008 / .008) | 0.2 |

Pre-registered rule: ≥ 1.8 → on-policy justified. **Verdict: compounding is NOT only a symptom of a poor read.** Halving
F (rc-3ba4 .22 → task base .10) leaves the late ratio at 3.4. The task map (task base + trace distillation on 8B's own
long responses, off-policy) removes it entirely (1.07). The amplification is removed by stage-2 supervision on long
responses over the right contexts. Better reconstruction alone does not remove it, and on-policy sampling may not be
needed (its added value over off-policy in-domain trace distillation is untested). This is why M3a (.605) stays far below the
task map (.79) despite F .10.

**(a2) Matched-R² control — the fidelity cliff is domain-general.** ZebraLogic, 50 tf puzzles. Exact output-space
interpolation of the task base (α = 1) and the generic base (α = 0); R² = mean centred per-head R² on the first 50
contexts (reproduces kvrecon: .567/.392 at α 0, .899/.916 at α 1).

| arm | α_K / α_V | K / V R² | TF KL | **F** | F ctx-copy |
|---|---|---|---|---|---|
| generic base | 0 / 0 | .57 / .39 | .279 [.263, .294] | 1.054 [1.030, 1.078] | .89 |
| **matched to DevEval's task base** | .15 / .12 | **.67 / .51** | .240 [.225, .254] | **.905 [.876, .936]** | .68 |
| α .25 | .25 | .73 / .62 | .196 | .741 [.711, .775] | .46 |
| α .5 | .5 | .84 / .79 | .107 | .402 [.381, .426] | .16 |
| α .75 | .75 | .89 / .88 | .053 | .200 [.185, .217] | .07 |
| α .9 | .9 | .90 / .91 | .034 | .125 [.114, .137] | .05 |
| task base | 1 / 1 | .90 / .92 | .027 [.023, .030] | .099 [.088, .109] | .04 |
| K matched, V task base | .15 / 1 | .67 / .92 | .170 | .641 [.612, .673] | .47 |
| K task base, V matched | 1 / .12 | .90 / .51 | .101 | .379 [.364, .396] | .09 |

Pre-registered: F ≥ .7 → domain-general cliff. **Verdict: at DevEval's task-base fidelity a ZebraLogic map is as
useless as on code (F .905 vs DevEval's .89).** F falls steeply between R² ≈ .7 and ≈ .9 (F .74 → .20), on puzzles as on
code. Code's in-domain ridge is not special; it sits below the cliff. Keys degrade more than values at equal
interpolation (.64 vs .38), as in C4. Caveat: interpolation makes the error generic-shaped by construction.

**(a0) Length is not the confound.** DevEval tf_base items (n 32, 9 repos) have short contexts (19–1,545 tokens, median
662; ZebraLogic median 305). The task base's F does not rise with length (Spearman −.34; terciles .96 / .91 / .84).

**(b0) Stage 2 changes values, not keys.** ‖W_map − W_base‖ / ‖W_base‖, mean over layers: DevEval K .001, V .037 (V
rises with depth: .026 / .038 / .046 by layer thirds). ZebraLogic K .000, V .014. So the trace distillation that closes
DevEval's whole gap (§C6) acts through the value maps, although keys carry more of the generic damage (C4). The keys of
the task map ARE its in-domain base's.

**(b, cheap) What stage 2 changes on code — both K and V, mid layers; not "fidelity moved to read tokens".** DevEval
first 100 items (16 repos), TF on 8B's responses, repo-clustered CIs. tb = task stage-1 base, tm = task map (tb +
trace distillation). Hybrids/layer arms combine tb and tm per head map. R² = mean centred per-head R² of the context
K/V (RoPE-free keys, token 0 excluded); attn-w = weighted by native 8B response-query attention on each context token.

| arm | TF KL | F | F ctx-copy | gain share of tb → tm | K R² unif / attn-w | V R² unif / attn-w |
|---|---|---|---|---|---|---|
| generic base | .241 | .900 [.870, .929] | .97 | — | .40 / .32 | .18 / .01 |
| rc-3ba4 (generic, chat-distilled) | .086 | .322 [.296, .342] | .28 | — | .31 / .26 | .15 / −.04 |
| task base tb | .242 [.207, .276] | .902 [.852, .948] | .90 | 0 | .66 / .57 | .50 / .36 |
| K tb + V tm | .093 | .346 | .28 | .746 [.723, .774] | .66 / .57 | .46 / .32 |
| K tm + V tb | .097 | .361 | .21 | .727 [.709, .742] | .60 / .52 | .50 / .36 |
| tm only in layers 0–11 | .176 | .656 | .64 | .331 [.313, .347] | | |
| tm only in layers 12–23 | .082 | .305 | .21 | **.801 [.779, .821]** | | |
| tm only in layers 24–35 | .163 | .606 | .52 | .397 [.377, .417] | | |
| task map tm | .042 [.037, .047] | .157 [.145, .170] | .07 | 1 | .60 / .52 | .46 / .32 |

* Stage 2's K change is tiny in weight norm (b0: .001) yet worth as much as its V change (.73 vs .75 of the gain):
  keys are that sensitive (C4). The two are strongly sub-additive (each alone ≈ ¾ of the whole).
* The gain concentrates in the middle third of layers (12–23: .80 of it on its own).
* Attention-weighted R² is LOWER than uniform for every map: the context tokens 8B's response queries read are
  reconstructed worse than average (DevEval keys .57 vs .66, values .36 vs .50 for tb; generic values ≈ 0). The task
  map does not raise it (.52/.32 < tb's .57/.36). **Stage 2 does not "move fidelity to the read tokens" in R² terms; it
  lowers every R² while cutting KL 6×.** What it learns is output-relevant, not reconstruction. A read-weighted ridge
  would target a real deficit (read tokens are the worst reconstructed), but this pass gives no evidence it would help.
* A generic chat-distilled map (rc-3ba4) already gets F .32 on code with R² .31/.15. On code, supervision through the
  decoder matters far more than reconstruction fidelity at the reachable R².

## 9. Round 4: fixing GENERIC training (one generic map that beats 1.7B on long outputs)

### 9.1 Pre-registered (written before any round-4 result)

**Eval set (long outputs):** ZebraLogic 200 (puzzle-clustered), DevEval 500 (canonical eval set, 76 repos,
repo-clustered; pass@1 via the local harness), QMSum 274 (meeting-clustered, judge). References on the same items and
seeds: 1.7B native .595 / .274 / .322; rc-3ba4 .395 / .224 / .280; FineWeb-1k rc-ba298 — / .216 / .312.
**"Beats 1.7B" = paired difference vs 1.7B with the clustered 95% CI excluding 0 (above). Small or n.s. differences are
ties.** Screening: every arm on ZebraLogic 200 first. DevEval + QMSum for arms with ZebraLogic ≥ .55 or targeting code
(G2 always). Mechanism readouts per arm: tfx F + K/V R² (ZebraLogic 50, DevEval 100), readout late own/TF ratio (ZebraLogic).

**Arms (one knob each; all data GENERIC: no eval train sets, no benchmark pooling; decontaminated against ZebraLogic
(strict 13-gram), DevEval (refined + repo-name exclusion), QMSum (refined + AMI/ICSI/parliament sources excluded)):**
* **G1 = rc-3ba4 with base.corpus FineWeb → `domain:generic-mix`** (web + permissive code + non-AMI/ICSI dialogue +
  puzzle/reasoning text + AM-Qwen3 chat, equal strata, same-source docs packed to 32k; declared coupling: extra_pool
  cleared). Held fixed: n200+32, L32768, s16, nu2 uncentered, λ .01, k grid, and the whole learned stage (am-qwen3/
  reasoning natural cont4096, L12288, resp ≥ 1024, n1280+100, 160 steps, rank 16, constant lr, early stop p4/5, seed 0).
  *Prediction (from a2 / d1):* ZebraLogic F falls toward the task base's level only if the mix pushes puzzle-context R²
  past ~.85. Accuracy gains over rc-3ba4 if so. DevEval changes little (its F is decoder-supervision-bound).
  *Refuted if* the generic-mix base's ZebraLogic R² rises but F / accuracy do not.
* **G2 = G1 with learned.data am-qwen3 → generic self-study** (contexts from the same families, docs disjoint from the
  pool, templated generic instructions: implement / complete / explain / test code; summarize / what was decided in
  dialogues; summarize / answer for web; solve for puzzles; AM-Qwen3 prompts; 8B writes natural-length responses in
  the fit (`continuation_source="policy"`), thinking ON for puzzle + AM-Qwen3 rows, OFF for code/dialogue/web).
  Declared couplings: continuation_source policy, min_response 0.
  *Prediction (b1, d1):* DevEval F moves from rc-3ba4's .32 toward the task map's .16. The late own/TF ratio on
  ZebraLogic falls toward 1 (the task map's in-domain trace distillation removed the drift). *Refuted if* DevEval F and
  pass@1 tie G1's.
* **G3 = on-policy M1 vs matched control C on top of the best of G1/G2** (d1 ≥ 1.8 justified it). Runs only after
  G1/G2 screen, with the round-2 rules (§7.1: success = M1 − C ≥ +.10, CI excluding 0, and the late ratio → ~1).
* Fillers: key_renorm at eval (rc-3ba4 now, the best G arm later), temperature 0.3 retry.

### 8.3 (a1) DevEval in-sample oracle — ridge cannot reach the cliff on code even in-sample

`rc-a196c7ba002c` (task recipe fit on all 500 DevEval eval contexts + 8B's eval responses; diagnostic only), fitted on
this pod (local store, 17 min; trace stage 2 early-stopped at step 120, best val trace KL .0243 at step 100). TF on the
first 100 DevEval items (16 repos):

| arm | K / V R² unif | K / V R² attn-w | TF KL | **F** |
|---|---|---|---|---|
| task base (other DevEval-repo docs) | .66 / .50 | .57 / .36 | .242 | .902 [.852, .948] |
| **oracle base (ridge IN-SAMPLE on these contexts)** | **.69 / .54** | .59 / .40 | .207 | **.773 [.736, .808]** |
| task map | .60 / .46 | .52 / .32 | .042 | .157 [.145, .170] |
| oracle map (in-sample base + trace distill) | .65 / .52 | .56 / .37 | .026 | .096 [.086, .108] |

Pre-registered: oracle base R² < .85 → the threshold test is inconclusive on code itself. But the number answers a
more useful question. **The relative-depth ridge family (nu 2, k = 2 source layers per target layer) tops out at R²
≈ .69 / .54 on code even when fit on the very contexts it is scored on.** Code is not "special" in how R² maps to F
(a2: the same cliff on puzzles), but it is far harder to reconstruct linearly per token: ZebraLogic's
out-of-sample in-domain base reaches .90/.92. So, for a generic map:
* **More data alone cannot lift code's stage-1 read past ~.7** with this feature set (the in-sample fit is an upper
  bound for any data). The stage-1 lever on code is capacity (more source layers / heads, neighbour tokens, mixtures,
  non-linearity). Round 4 tests this with in-sample capacity ceilings first (cheap), then generic data.
* On code, the decoder-side supervision (trace distillation) is what works: in-sample oracle map F .096, task map .157,
  generic chat-distilled rc-3ba4 .32 (b1). The DevEval linear-family ceiling (F .096 with an in-sample map) is well
  below every current generic map, so better generic stage-2 supervision has room.

### 9.2 Arms as built (definitions fixed before their results)

* **Capacity of the stage-2 adapter / budget (no new data):**
  - **R1** `rc-5a0d273048a6` = rc-3ba4 with `learned.adapter = "mlp"` (gelu residual, hidden 16; cheap at inference).
  - **R2** `rc-49ca5d588ea4` = rc-3ba4 with `learned.steps` 160 → 640 (4 passes/doc, early stop p4/every 5 kept). This is the
    under-training check behind 1014's "rank 16 → 256: no effect", which ran at the same 1-pass budget. It was preempted
    at 06:10 for G2', and requeued.
* **G2'** `rc-93692fe95298` = rc-0e5719c23993 (rc-3ba4's FineWeb base + 8B's OWN natural-length policy responses on
  AM-Qwen3 prompts, n1280+100, 160 steps, cont 4096) with ONLY the prompt corpus changed:
  - Corpus: `learned.data` = `generic-selfstudy` v1 (sha256 41ee9cde; `kvt/selfstudy.py`, pinned in
    `kvt/reasoning_corpus.py`).
  - Declared coupling: min_response 1024 → 0, because the policy responses do not exist before the fit.
  - 1,380 rows, 276 per family; held-out = 100 rows, 20 per family.
  - Families (prompt tokens median / max) and thinking mode:

    | family | median / max | thinking |
    |---|---|---|
    | code (permissive GitHub Python, whole repos, DevEval repos and 13-gram hits removed: 168 + 18 files) | 1,496 / 7,536 | OFF |
    | dialogue (MeetingBank council meetings; no AMI/ICSI) | 5,696 / 7,534 | OFF |
    | web (FineWeb) | 7,463 / 7,529 | OFF |
    | puzzle / science (OpenThoughts; grid puzzles excluded; ZebraLogic strict 13-gram: 0 hits) | 146 / 690 | ON |
    | AM-Qwen3 chat | 80 / 742 | ON |

    The instruction templates are implement / complete / explain / write tests (code), summarize / decisions / action
    items (dialogue), summarize / answer / continue (web), and solve step by step.
  - The contrast with rc-0e5719 isolates context/prompt-domain coverage. Response author (8B), length cap, steps and
    base are held.
* G1 / G2 (generic-mix base) and the data-scaling ladder: being built; defined in 9.1.

**Filler result: sampling temperature .3 on rc-3ba4 (ZebraLogic 200):** .370 vs .395 at the canonical .6, paired
−.025 [−.085, .025]. A tie, with more loops (21 vs 3 of 200). A colder sampler is not a fix.
**key_renorm at eval: the arm is broken.** rc-3ba4 + `--key-renorm` emits only "." (0/200, 169 looped). Rows are
archived in `/root/why_long/broken/keyrenorm_1016`; not debugged (demoted).

### 9.3 Training curves (held-out selection KL, logged every 5 steps; the best so far is kept)

| run | step 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | at the end |
|---|---|---|---|---|---|---|---|---|---|
| R1 (rc-3ba4 + MLP adapter), held-out AM-chat KL | .0423 | .0293 | .0252 | .0236 | .0222 | .0211 | .0208 | **.0202 (@154)** | **still improving at the budget** (−4% over the last 40 steps) → extension queued |

The 160-step (1 pass/doc) KVLingo budget used by every generic run since 10-13 does not converge, at least with the MLP
adapter. This is the same budget as the 1014 "rank 16 → 256: no effect" round. So that null result was measured on
under-trained adapters and is not trusted as a capacity verdict (R2 = rc-3ba4 at 640 steps answers it for rank 16).

### 9.4 Proxy results per arm (tfx F on ZebraLogic 50 / DevEval 100 with rc-3ba4 in the same pass; ZebraLogic first-50 generation with the eval protocol; late own/TF ratio on those 50)

| arm | hypothesis tested | ZebraLogic-50 TF F (arm / rc-3ba4) | DevEval-100 TF F (arm / rc-3ba4) | late own/TF (arm / rc-3ba4, first 50) | ZebraLogic first-50 acc (Δ vs rc-3ba4; 1.7B .58, rc-3ba4 .36) | verdict |
|---|---|---|---|---|---|---|
| R1 (MLP adapter, 160 steps) | a non-linear (cheap) correction adds needed capacity | .213 [.202, .224] / .216 | .309 [.286, .328] / .322 | 2.69 [2.20, 3.24] / 2.74 | .42 (+.06 [−.06, .18]) | **flat at 160 steps (unconverged) → paused**. A non-linear adapter adds nothing at the 1-pass budget (KL deltas −.001 / −.003); not a capacity verdict |

**Pre-registered convergence rule (added 07:30, before R2 / G2' / G1 / G2 results):** every generic stage-2 arm so far
uses the 1-pass (160-step) budget, which did not converge for R1. R2 (rc-3ba4 at 640 steps, early stop p4 every 5 steps)
sets the budget: its held-out curve is read for where it plateaus. **If R2 beats rc-3ba4 on the proxies (TF F clearly
lower on ZebraLogic 50 or DevEval 100, CI-separated), R1 and the best G2 arm are re-run at R2's converged budget before
any capacity or data conclusion is drawn.** If R2 ties, the 160-step comparisons stand.

### 9.5 Is a larger / more expressive LINEAR generic map possible? Capacity ceilings first (in-sample, diagnostic)

Tool `tools/why_scale.py`: one streamed fp64 sufficient-statistics pass over both models' content caches (all 28 source
× 36 target layers, all KV heads), from which every rung is solved (uncentered, λ .01, as the ridge_distill base).
Exactness: on rc-3ba4's 200 × 32k base docs the k2 rung equals the stored rc-3ba4 / a11b base **to 0.0 max relative
weight difference**. Rungs: `k<ν>` = the relative-depth base with ν source layers (ν = 2 is every current map; k28 =
all 28 layers, 28,672 features per target head); `ph<ν>` = per-head (target head h sees only source head h). The current
base is all-heads-as-features.

**In-sample ceiling on code** (fit on all 500 DevEval eval contexts, 0.90M rows at stride 1; centred R² on the first 100
of those same items; diagnostic only, never a candidate):

| map | K R² | V R² |
|---|---|---|
| generic base (FineWeb, rc-3ba4's) | .402 | .183 |
| task base (other DevEval-repo docs) | .664 | .499 |
| in-sample k1 | .646 | .476 |
| in-sample k2 (= the oracle base, a1) | .694 | .542 |
| in-sample k4 | .731 | .596 |
| in-sample k8 | .764 | .645 |
| **in-sample k28 (all source layers)** | **.810** | **.719** |
| in-sample ph2 / ph28 (per-head) | .511 / .705 | .290 / .552 |

* Capacity (more source layers) helps monotonically: +.12 K / +.18 V from ν 2 → 28. But even 28 layers × all heads,
  fit on the very contexts scored, stays below the ~.85–.9 R² where F gets good (a2). A per-token linear map from 1.7B's
  cache cannot reconstruct 8B's code K/V to cliff level, even with unlimited in-domain data. In-sample R² with 28.7k
  features is optimistic, so this is an upper bound.
* Cross-head mixing is essential (per-head maps lose .18 K at ν 2).
* Readout pending: TF F of the in-sample k2/k8/k28 maps on DevEval 100 (does .81/.72 buy a usable F?), the same
  ceilings on ZebraLogic, and the generic-data scaling ladder (0.65M → 6.5M → 65M tokens × the same rungs).

**G2' proxies (teacher-forced; same pass holds rc-3ba4 and G2''s control rc-0e5719 = same base + 8B policy responses
on AM prompts):**

| map | DevEval-100 F | DevEval F ctx-copy | DevEval K/V R² | ZebraLogic-50 F | ZebraLogic F ctx-copy |
|---|---|---|---|---|---|
| rc-3ba4 (235B AM responses) | .322 [.296, .342] | .277 | .31 / .15 | .216 [.205, .228] | .055 |
| rc-0e5719 (8B policy on AM prompts; control) | .303 [.281, .323] | .249 | .32 / .14 | .204 [.193, .215] | .064 |
| **G2' (8B policy on generic self-study prompts)** | **.274 [.253, .296]** | **.115** | .35 / .15 | .227 [.217, .238] | .051 |

Paired KL, G2' − control: DevEval −.008 [−.013, −.003], ZebraLogic +.006 [+.005, +.007]. **Covering code / dialogue / web
contexts in the stage-2 prompts buys a real but small per-token gain on code** (F .303 → .274, and context-copy F
halves: .249 → .115). It costs a little on puzzles. This is far from the task map (DevEval F .157). Held-out
self-study KL was nearly flat at the end (best .1260 at step 144 of 160), so the budget was roughly converged.
* **Caveat (found 07:50): these ceiling fits excluded token 0 (the `<|im_start|>` attention sink) from the fit rows
  (`--skip-first 1`).** R² excludes token 0 too, so the R² table stands. But the maps' sink K/V is unconstrained and their
  TF F is meaningless: in-sample k2 F 2.17 vs the kvt oracle base's .77 at the same R². They are being refit with token 0
  included (`ctx0_*` jobs) before any F is read. Lesson: R² excluding the sink cannot validate a map; F must be checked.

### 9.6 Budget (R2) and broad-domain base (G1): teacher-forced proxies

R2's held-out curve (rc-3ba4 recipe, budget 640, early stop p4/every 5): .0223 @105, .0215 @130, .0205 @155, .0201
@180, .0195 @205, .0193 @225, .0189 @255, **.0185 @280**, early stop at 300. **The generic KVLingo stage 2 converges at
≈ 280 steps (1.75 passes/doc); the canonical 160 is ~10% short in held-out KL.** G1 (generic-mix base, 160 steps):
.0303 @25, .0225 @50, .0204 @75, .0190 @100, … **.0176 @154** (best at the last check, i.e. still improving). Its held-out
AM-chat KL at every step is below rc-3ba4's/R2's at equal steps (.0190 vs .0223 at 100).

| arm (one knob vs rc-3ba4) | ZebraLogic-50 F | ΔKL vs rc-3ba4 | DevEval-100 F | ΔKL vs rc-3ba4 | DevEval K/V R² |
|---|---|---|---|---|---|
| rc-3ba4 | .216 [.205, .228] | — | .322 [.296, .342] | — | .31 / .15 |
| R2: budget 160 → 640 (stopped 300) | .196 [.186, .205] | −.005 [−.007, −.004] | .305 [.281, .326] | −.004 [−.006, −.003] | .29 / .12 |
| **G1: base FineWeb → generic-mix** (160 steps) | **.185 [.175, .195]** | **−.008 [−.010, −.007]** | **.231 [.215, .247]** | **−.024 [−.029, −.019]** | **.53 / .39** |
| G2': stage-2 AM 235B → self-study 8B (FineWeb base) | .227 [.217, .238] | +.003 [.002, .004] | .274 [.253, .296] | −.013 [−.019, −.007] | .35 / .15 |
| (task map, per-bench, reference) | .044 | | .157 | | .60 / .46 |

* **Broad generic base coverage is the biggest generic lever so far.** G1 cuts DevEval F by 28% (.322 → .231) and
  ZebraLogic F by 14%, with code K/V R² up .22/.24, without any eval data.
* The R2 gain is small but CI-separated, so per the pre-registered rule R1 and G2 are re-run at the converged budget:
  **G1b** `rc-5978e4d587dc`, **G2b** `rc-bb33d856ce3e`, **R1b** `rc-b1347258b6cf` (each = its 160-step config with
  steps 640 + early stop). Clean one-knob pairs: R2 vs G1b (base corpus), G1b vs G2b (stage-2 data), R2 vs R1b (adapter).

### 9.7 Capacity of the stage-1 linear map: MORE SOURCE LAYERS cut F sharply (R² understates it)

Teacher-forced F of stage-1 ridge bases alone (no stage 2), every rung solved from one moment pass (`why_scale.py`),
sink token included. "in-sample" = fit on all 500 DevEval eval contexts (diagnostic ceiling); "generic FineWeb" = rc-3ba4's
own 200 × 32k FineWeb base docs (6.5M tokens, 410k rows; out-of-sample for both evals).

| source layers per target layer (ν) | 2 (every current map) | 4 | 8 | 28 (all) | 28 per-head |
|---|---|---|---|---|---|
| DevEval-100 F, **in-sample** | .773 [.736, .807] | .512 [.477, .548] | .322 [.293, .351] | **.170 [.152, .185]** | .529 |
| DevEval-100 K/V R², in-sample | .69 / .54 | .73 / .60 | .76 / .65 | .81 / .72 | .71 / .55 |
| DevEval-100 F, generic FineWeb base | .900 [.870, .929] | .768 [.731, .796] | **.667 [.630, .695]** | .900 [.855, .960] | .987 |
| ZebraLogic-50 F, generic FineWeb base | 1.054 [1.030, 1.078] | .798 [.771, .827] | **.547 [.524, .570]** | .864 [.825, .908] | 1.124 |
| (task map / rc-3ba4 / G1, with stage 2: DevEval F) | .157 / .322 / .231 | | | | |

* **The linear per-token family is far more expressive than the ν = 2 band every map uses.** Fit in-sample, an all-layer
  ridge reaches DevEval F .17, the level of the task map (.157), with no stage 2 at all. R² rises only .69 → .81, so
  R² understates what extra source layers buy for the decoder (the a2 R² → F curve holds within one band only).
* **It generalizes, up to the data it is fit on.** A generic FineWeb base at ν 8 halves ZebraLogic F (1.05 → .55) and
  cuts DevEval F by a quarter (.90 → .67) out-of-sample, base-only. At ν 28 (28,672 features, 410k rows) it overfits
  (F back to .86–.90 while context-copy F keeps falling). Whether more generic data rescues ν 28 is the scaling run
  (65M tokens, §9.8).
* Cross-head mixing is essential (per-head ν 28 ≈ useless).
* Inference cost of ν 8 / 28: the map is applied once per context token: 36 layers × K,V × (ν·1,024 × 1,024) multiply-adds ≈ 1.2 /
  4.2 GFLOP per token, vs ≈ 3.4 for 1.7B's own prefill and ≈ 16 for 8B's. Cheap enough: still a one-pass linear map.
* **Next (queued):** G1n8 `rc-1a6a3cbe1089` = G1 at the converged budget with kv_nu 2 → 8 (one knob vs G1b).

**Generation proxies (ZebraLogic first 50, eval protocol; 1.7B .58, rc-3ba4 .36 on the same 50):** G1 .46 (+.10 [.00,
.22] vs rc-3ba4; −.12 [−.26, .04] vs 1.7B), G2' .44 (+.08 [−.06, .22]), R1 .42 (+.06). The late own/TF drift ratio is
≈ 2.7 for every generic arm (rc-3ba4 2.74 on the same items). Neither a broad base nor generic self-study removes the
compounding; only the task map's in-domain trace distillation did (§8.2).

**R2 generation proxy:** ZebraLogic first 50 .32 (−.04 [−.18, .10] vs rc-3ba4, tie), late drift 2.69. The converged
budget's small TF gain does not show up in accuracy.

**Inference cost per rung** (`why_round3.py maptime`, H200, 8,192-token context, bf16, median of 5; eval path =
`kvt.arm.bridge_cache`, the unpacked per-head implementation every eval uses). Shapes: per target layer and K/V,
(ν·1,024 inputs) → 1,024 outputs, × 72.

| map | params | GFLOP / token (share of 8B prefill's 16) | measured ms / 1k tokens, eval path (share of 8B prefill 37.1 ms) |
|---|---|---|---|
| 1.7B prefill (always paid) | — | 3.4 | 12.0 |
| ν 2 (k2, every current map) | 0.15 B | 0.30 (1.9%) | 7.3 (20%) |
| ν 4 | 0.30 B | 0.60 (3.8%) | 13.0 (35%) |
| ν 8 | 0.60 B | 1.21 (7.5%) | 24.4 (66%) |
| ν 28 | 2.11 B (4.2 GB bf16) | 4.23 (26%) | 81.1 (219%) |

The eval path is ~10× slower than its FLOPs allow (small per-head matmuls). On it, ν 8 + 1.7B prefill (36 ms) is no
faster than 8B prefill (37 ms). At the FLOP bound, ν 8 adds 7.5% of an 8B prefill. The packed runtime
(`kvt.mapper.pack_linear_mapper`) timing is queued. A fused one-GEMM-per-layer apply is an engineering task, not a
research one. ν 28 is out on cost unless factorized (shared low-rank input projection `pca<r>`; spread band `sp<ν>`:
rungs being added).

### 9.8 Data × capacity ladder of the GENERIC stage-1 base (base only, no stage 2; TF F on DevEval 100 / ZebraLogic 50)

Generic stream (`/root/gen_raw/generic_stream/stream.jsonl`, 90M tokens, five strata round-robin: permissive GitHub
Python, MeetingBank, FineWeb, OpenThoughts/FLD/K&K, AM-Qwen3 chat; disjoint from the pool and self-study, decontaminated)
cut into 4,096-token windows, stride 16. Snapshots are prefixes of one stream (nested data). Reference: rc-3ba4's FineWeb
base docs (200 × 32k).

| base data | tokens (rows) | DevEval F: ν 2 / 8 / 28 | ZebraLogic F: ν 2 / 8 / 28 |
|---|---|---|---|
| generic mix | 0.65M (41k) | .733 / .518 / 5.07 (overfit) | .955 / .638 / 4.40 (overfit) |
| generic mix | 6.5M (406k) | .730 [.687, .764] / **.504 [.464, .537]** / .568 [.535, .605] | .952 / **.550 [.527, .576]** / .658 [.632, .686] |
| FineWeb 32k docs (rc-3ba4 base) | 6.5M (410k) | .900 / .667 / .900 | 1.054 / .547 / .864 |
| generic mix | **65M (4.1M)** | .737 [.693, .770] / .511 [.471, .543] / .547 [.514, .584] | .956 / .550 [.527, .574] / .524 [.504, .548] |

* ν 2 (every current map) is saturated at 0.65M tokens: more data does nothing for the narrow band.
* ν 8 is nearly saturated by 6.5M. The generic mix beats FineWeb on code at equal tokens (.50 vs .67), and they tie on
  puzzles (.55).
* ν 28 is strongly data-limited: F 5.1 → .57 (DevEval) from 0.65M to 6.5M tokens, still behind ν 8. The 65M snapshot
  shows whether it keeps falling below ν 8 (the user's "large expressive map + data" hypothesis).
* Context-copy F improves monotonically with ν at every data size (ZebraLogic .83 → .24 → .12 at 6.5M).

### 9.9 G1n8: a GENERIC map at task-map level on code (teacher-forced)

**G1n8** `rc-1a6a3cbe1089` = G1 (generic-mix base + rc-3ba4's AM-chat stage 2) with kv_nu 2 → 8, at the converged
budget (640 cap, early stop at 175; held-out AM-chat KL .0191 @25, .0161 @50, .0147 @100, .0139 @150, best **.0138 @155**;
G1 at 154: .0176, R2 at 155: .0205). Pair for the ν knob: G1b (ν 2, same budget; queued).

| map | ZebraLogic-50 F | ΔKL vs rc-3ba4 | DevEval-100 F | ΔKL vs rc-3ba4 | DevEval F ctx-copy | DevEval K/V R² |
|---|---|---|---|---|---|---|
| rc-3ba4 | .216 [.205, .228] | — | .322 [.296, .342] | — | .28 | .31 / .15 |
| G1 (ν 2, 160 steps) | .185 [.175, .195] | −.008 | .231 [.215, .247] | −.024 | — | .53 / .39 |
| **G1n8 (ν 8, converged)** | **.147 [.139, .156]** | **−.018 [−.020, −.016]** | **.163 [.151, .173]** | **−.043 [−.049, −.035]** | .11 | .60 / .44 |
| task map, per bench (reference) | .044 | | .157 | | .07 | .60 / .46 |
| task base, per bench | .099 | | .902 | | | .66 / .50 |

Teacher-forced, **one generic map matches the DevEval task map** (F .163 vs .157) and halves ZebraLogic's gap to the
ZebraLogic task base. Cost: 0.6 B map parameters, 1.2 GFLOP / token (7.5% of an 8B prefill).
Full ZebraLogic 200 and DevEval 500 generation evals are running (§9.10). The DevEval scorer was rebuilt on local disk
and validated: re-scoring rc-3ba4's 500 rows reproduces 500/500 stored outcomes (112 passes).

### 9.10 Full evaluation of the candidate (pre-registered before any G1n8 generation result)

* Candidate: **G1n8**, chosen on teacher-forced proxies. **Declared selection effect:** the proxies were computed on the
  first 50 ZebraLogic / 100 DevEval eval items (teacher-forced on 8B's responses, no accuracy), and the full evals include
  those items. With ~6 arms screened, the bias is small but not zero. A clean confirmation would use held-out items
  (ZebraLogic items 200+, DevEval items outside the 500-item eval set), noted as a follow-up.
* Readout: ZebraLogic 200 accuracy and DevEval 500 pass@1 (local harness), paired vs 1.7B native (.595 / .274) and vs
  rc-3ba4 (.395 / .224); puzzle / repository-clustered 95% CIs. **"Beats 1.7B" = CI excludes 0 above; otherwise a tie
  (or a loss).** Also the late own/TF drift ratio on all 200 ZebraLogic trajectories (rule of §8.1 / d1).

**G1n8 ZebraLogic first-50 proxy:** .42 (+.06 [−.06, .18] vs rc-3ba4; −.16 [−.30, .00] vs 1.7B .58). Late own/TF drift
2.68 (rc-3ba4 2.74). The teacher-forced gain on puzzles (F .216 → .147) does not show up in accuracy: generic maps
still drift and run out of budget (29 of 50). The (d1) finding binds. **Drift, not the per-token read, is now the
ZebraLogic bottleneck for the best generic map.**

### 9.11 G3: on-policy stage 2 on the best generic map (pre-registered; round-2 rules of §7.1)

* **G3_M1** = a fresh rank-16 KVLingo adapter on top of G1n8 (`tools/onpolicy_distill.py --init-file G1n8 --k 8`), supervised
  turns = the MAPPED model's own thinking rollouts on the AM-Qwen3 prompts (8B decoding on G1n8's cache), teacher = 8B
  native on those tokens. **G3_C** = identical with 8B-native rollouts (the matched off-policy control; only knob = who
  samples). Both: rollout cap 2,048, held-out selection = G1n8's own rollouts on the 100 held-out prompts (shared,
  cached), budget 640 with early stop p4/every 5 (converged-budget rule), seed 0. GPU smoke (2 steps) before each.
* Primary readout: M1 − C on ZebraLogic 200, paired, puzzle-clustered. **Success = ≥ +.10 with the CI excluding 0 AND
  the late own/TF ratio moving toward ≈ 1 while C's does not.** Smaller = tie. DevEval no-harm check if time allows.

**65M-token result (§9.8 table completed) — data alone does not do it.** Base-only F is flat from 6.5M to 65M tokens
for ν 2 and ν 8 (DevEval .73 → .74, .50 → .51; ZebraLogic .95 → .96, .55 → .55). ν 28 keeps improving slowly (DevEval .57 →
.55, ZebraLogic .66 → .52) and only reaches ν 8's level at 65M tokens, at 3.5× ν 8's cost. Uniform K/V R² of the same
bases (DevEval / ZebraLogic, K): ν 2 .57 → .61 → .61 / .60 → .64 → .64; ν 8 .56 → .67 → .68 / .58 → .69 → .70; ν 28 −.17 → .68 →
.71 / → .69 → .72 (0.65M → 6.5M → 65M). That is about +.03 per decade for ν 28, nowhere near the in-sample .81, and its in-sample
F of .17 is far below the generic .55. **What separates a generic base from the in-sample ceiling is coverage of the
eval contexts' distribution, not data volume or linear capacity (beyond ν 8).** Extrapolating ν 28's slope (−.02
DevEval / −.13 ZebraLogic F per decade) does not reach the in-sample level within any feasible data budget. Belief
change on the user's hypothesis: a larger linear map helps up to ν ≈ 8 (and that gain is real, cheap and kept by stage
2, §9.9). Beyond that, more generic data buys little; the ν 28 rung pays only with ≫ 65M tokens.

**G1n8 full ZebraLogic 200 (eval protocol, paired puzzle-clustered CIs):**

| arm | accuracy | correct / wrong / out-of-budget | Δ vs 1.7B | Δ vs rc-3ba4 | late own/TF (n 200) | F proxy |
|---|---|---|---|---|---|---|
| 8B native | .790 | 158/1/41 | +.195 [.130, .260] | | | |
| 1.7B native | .595 [.530, .670] | 119/6/75 | — | +.200 | | |
| task map (per bench) | .790 | 158/3/39 | +.195 | +.395 | 1.07 [.98, 1.17] | .046 |
| M3a task base alone | .605 | 121/1/73 | +.010 [−.050, .070] | +.210 | 3.40 | .104 |
| rc-3ba4 (old best generic) | .395 [.325, .465] | 79/4/114 | −.200 [−.280, −.135] | — | 2.48 [2.21, 2.79] | .225 |
| **G1n8 (new best generic, ν 8)** | **.425 [.355, .490]** | 85/2/113 | **−.170 [−.255, −.095]** | +.030 [−.045, .095] | **2.75 [2.43, 3.14]** | .154 |

**Verdict (ZebraLogic): G1n8 does NOT beat 1.7B** (−.17, CI excludes 0). It ties rc-3ba4 although its teacher-forced
loss is a third lower. The failures are out-of-budget rambles (113/200) with unchanged exposure amplification (2.75).
On long reasoning outputs the generic map's remaining problem is the drift, which a better per-token read did not fix
(F .225 → .154, accuracy +.03). M3a at F .10 reaches .605 because its read is in-domain; G1n8 at F .15 does not.

**Map apply cost, fixed (`kvt/map_fused.py`, commit ef809a87; opt-in `KVT_MAP_FUSED=1`, so existing results are
unchanged).** It packs each map once and runs one `index_select` + one `bmm` per K/V (ν ≤ 8, "gather"), or a single
[T, 28,672] × [28,672, 36,864] GEMM (all-layer maps, "shared"), in bf16, chunked over tokens. GPU closeness check on
2 ZebraLogic + 2 DevEval contexts: k2 / k8 / G1n8 bitwise identical to the old path (max rel error 0, KL 0). k28 is at
bf16 rounding (max rel 4e-4, teacher-forced KL(old ‖ fused) 3e-4). H200, 8,192-token context, ms per 1k tokens:

| map | old eval path | packed | **fused** | fused share of 8B prefill (37.3) | GFLOP/token share |
|---|---|---|---|---|---|
| k2 | 7.35 | 6.71 | **2.08** | 5.6% | 1.9% |
| k8 (= G1n8) | 24.4 | 23.5 | **4.57** | 12% | 7.5% |
| k28 | 81.1 | 79.8 | **7.21** | 19% | 26% |

End to end (1.7B prefill 12.0 + map) vs 8B prefill 37.3: k2 14.1 ms (2.6× faster than 8B prefill), **G1n8 16.6 ms
(2.2×)**, k28 19.2 ms (1.9×), all per 1k context tokens.

**G1n8 full DevEval 500 (pass@1, local harness, paired repository-clustered 95% CIs):**

| arm | pass@1 | Δ vs 1.7B | Δ vs rc-3ba4 | Δ vs task map |
|---|---|---|---|---|
| 8B native | .380 [.324, .443] | +.106 [.063, .149] | +.156 | +.074 |
| task map (per bench, DevEval) | .306 [.257, .363] | +.032 [−.006, .073] | +.082 | — |
| 1.7B native | .274 [.235, .315] | — | +.050 [.006, .097] | −.032 |
| rc-3ba4 (old best generic) | .224 [.177, .269] | −.050 [−.097, −.006] | — | −.082 |
| **G1n8 (generic)** | **.326 [.278, .377]** | **+.052 [+.018, +.084]** | **+.102 [.069, .139]** | +.020 [−.005, .046] |
| G1n8, items 100–499 only (never used by any proxy; 400 items, 60 repos) | .330 [.274, .387] | **+.060 [+.021, +.096]** | +.105 [.064, .146] | +.018 [−.015, .047] |

**Verdict (DevEval): a single GENERIC map beats 1.7B native** (+.052, CI excludes 0; +.060 on the items untouched by
selection). It ties the DevEval-specific task map, which itself only ties 1.7B. It uses no DevEval data: broad
generic base data (permissive GitHub Python, DevEval repos excluded and 13-gram decontaminated, plus web, dialogue,
puzzles and chat), 8 source layers per target layer, and rc-3ba4's AM-chat stage 2 at the converged budget.
* **Contamination check (CPU; `/root/dc/dc_report.json` on the pod): CLEAN.** Training data = the 232 pool docs used (47
  of 48 code docs: 1,001 permissive GitHub Python files from 833 repos) + the 1,380 AM-chat stage-2 rows. The AM rows were
  never decontaminated against DevEval (`kvt/reasoning_corpus.py` DECONTAM = ZebraLogic + 5 long-QA); the pool was (repo-name
  filter: 168 files; refined 13-gram rule: 18 files).
  - Names: 0 of the 76 eval repos (basenames and package names) among the pool's 833 code repos (also 0 in self-study).
    Substring hits are unrelated projects (django-* apps, oauthlib). Vendored Django / DRF copies in two pool docs share 0
    13-grams with the Django / DRF eval contexts.
  - Exact files (whitespace-normalised hash): 1 of 1,035 pool files matches any of the 61,251 DevEval .py files (vendored
    boto/sqs/message.py; boto is not an eval repo).
  - Word 13-gram coverage of the 500 eval contexts:
    - pool code docs: mean .038, median 0, p95 .224;
    - matched-size reference sample of other GitHub Python (the 4k stream): .039 / 0 / .212;
    - AM-chat rows: 0;
    - FineWeb: 0.
    The pool's excess over the GitHub reference is +0.34% (13-grams), +0.04% for word-only 13-grams, and +0.44% for
    50-char shingles. With comment lines removed it is .0057 vs .0056.
  - Every long shared span checked by hand is license text (longest: 180 words of the MIT licence).
  - The DevEval gain is therefore not memorised eval code. No refit is needed.

**G3 so far.** G3_C (8B-native rollouts on the AM prompts, fresh adapter on G1n8) early-stopped at step 20 with its
best held-out KL at **step 0** (.0226 on G1n8's own held-out rollouts). The control cannot improve G1n8 on its own
trajectories, and the saved map is **bit-identical to G1n8** (max weight difference 0). So C's ZebraLogic score is
G1n8's (.425; same weights, same seeds), and M1 − C = M1 − G1n8. G3_M1 (the mapped model's own rollouts) does
improve the same held-out set (.0226 → .0216 by step 20; still training).

**G3 result (ZebraLogic 200, paired puzzle-clustered).** G3_M1 trained 50 steps (early stop; best held-out own-rollout
KL .0213 at step 30 vs G1n8's .0226).

| arm | accuracy | Δ vs 1.7B | Δ vs C (= G1n8) | late own/TF | TF F proxy |
|---|---|---|---|---|---|
| G1n8 = G3_C | .425 [.355, .490] | −.170 [−.255, −.095] | — | 2.75 [2.43, 3.14] | .154 |
| **G3_M1 (on-policy)** | **.445 [.375, .510]** | **−.150 [−.230, −.080]** | **+.020 [−.030, .075]** | **2.39 [2.06, 2.76]** | .152 |

Pre-registered success (M1 − C ≥ +.10, CI excluding 0, ratio → ≈ 1): **not met, a tie.** One round of on-policy
distillation on generic AM prompts moves the drift ratio a little (2.75 → 2.39, CIs overlap) and the accuracy not at
all. Belief change: the exposure amplification of generic maps is not removed by a generic on-policy round at this
scale (1,280 rollouts of ≤ 2k tokens, 50 effective steps). The only intervention seen to remove it is in-domain trace
distillation (task map, 1.07). Round 2 of M1 is not run (rule: only if M1 − C ≥ +.05).

**Cheaper high-capacity rungs (FineWeb 6.5M base, base-only TF F; same moments as §9.7):**

| rung | params / multiply-adds per token | DevEval-100 F | ZebraLogic-50 F |
|---|---|---|---|
| k4 (contiguous band, 4 nearest layers) | 0.30 B | .768 | .798 |
| sp4 (nearest + 3 spread over depth) | 0.30 B | .796 [.765, .821] | .789 [.766, .811] |
| k8 (contiguous band) | 0.60 B | **.667** | **.547** |
| sp8 (nearest + 7 spread) | 0.60 B | .903 [.860, .948] | .780 [.750, .811] |
| pca1024 / 2048 / 4096 (shared top-r projection of all 28 layers, then ridge) | 0.13 / 0.27 / 0.54 B | 1.44 / 1.37 / 1.09 | 1.44 / 1.32 / .97 |

**Killed: both cheap alternatives are worse than the contiguous band at equal cost.** Neighbouring source layers carry
the information. A variance-ranked shared projection (99.8% / 98.7% of the source K / V energy at r 4096) throws away
the predictive directions. Ridge on the top-variance subspace is not reduced-rank regression; a predictive
(RRR / CCA) projection would be the right factorization (not built).

## 10. Verdict (2026-10-16 morning): Round 3 (why) + Round 4 (fixing generic training)

> **Summary (final, 2026-10-17 04:40 UTC; round 5 closed).**
> - **sup1k vs G2n8 on all evals: equivalent.**
>   - G2n8-sup1k (8B turns cut to 1k) ties G2n8 on 17 of 18 plot evals. The one CI excluding 0 is ContractNLI-off,
>     −.040; about one is expected by chance in 18.
>   - It also ties on the 474 / 500 confirmation runs: ZebraLogic fresh −.007, DevEval +.012.
>   - vs 1.7B: sup1k beats on 12, ties 5, loses ZebraLogic; G2n8 beats on 13, ties 4, loses ZebraLogic (fresh 274: a tie).
>   - sup1k is better on long generic validation at both fit seeds (−.0034 ± .0009, −.0025 ± .0006; §10.11, §10.18).
> - **q38 verdict: 8B-authored supervision matters** (§10.9). The same prompts answered by Qwen3.8 2.4T give a clearly
>   worse map (long-val +.0042 ± .0009, 4.8 SE). Its lower ZebraLogic drift ratio is a denominator effect.
> - **Round-5 diagnostics (§10.14):**
>   - drift predicts failure within a puzzle (hazard −.09 accuracy per SD);
>   - it scales with puzzle size, not context length;
>   - the ν16 / 65M base's "drift cut" is not established in absolute terms, so **H1 was skipped**.
> - **Round-5 arms, all one knob:**
>   - **LOGO-KK** (§10.15): refuted for generator novelty. K&K never amplifies, with or without K&K in stage 2.
>   - **H2** (thinking on for long-context rows, §10.17): ties sup1k on LongHealth / BAMBOO / QuALITY-think. Not adopted.
>   - **sup1k+ctab** (eval-informed constraint-table family, §10.16): **refuted.** Fresh 274 +.018 [−.033, +.066], drift
>     unchanged.
> - **Bottom line:**
>   - The generic map wins broadly.
>   - ZebraLogic-type long grid reasoning ties to narrowly loses vs 1.7B (best fresh-274 point: ctab −.051; G2n8
>     −.062). Every generic knob tried moves it by ≤ .02 on fresh items.
>   - **The only demonstrated fix is task-specific** (task map .79). The question is closed.
> - **Recommended canonical generic map: G2n8-sup1k** (`rc-8660e1807241`). It is selected by the pre-registered generic
>   rule (§10.6) at two seeds, ties G2n8 on the evals, and uses 44% of the stage-2 supervised tokens. **G2n8 stays the
>   reference**; re-titling 1016 is the user's call.

**Headline (final, 20:30 UTC).** The canonical generic map v2 is **G2n8**, selected on generic validation only
(long generic validation §10.5; recipe and justification: `reports/1016_canonical_generic_map.md`). On every eval of
`plots/1013_p1_accuracy.png`, with the plot's exact protocol, **it beats 1.7B on 11 of 16 evals** (CI excludes 0):
- short QA (HellaSwag / PIQA / ARC-C);
- long-context QA reasoning-off: QuALITY, ContractNLI, BAMBOO, LongBench v2;
- reasoning-on: QuALITY, ContractNLI, LongBench v2;
- DevEval.
It **ties on 4** (LongHealth off / on, BAMBOO-think, QMSum) and **loses only on ZebraLogic**: −.085 on the 200 eval items,
a tie (−.062 [−.128, .007]) on 274 fresh puzzles. G4 (a 50%-logic stage 2, chosen earlier partly on eval-subset
proxies) is equivalent on the clean evals and is reported as a secondary row below.

**Per-benchmark verdict for the best single generic map (G4; G2n8 is equivalent on every confirmation run), paired
clustered 95% CIs vs 1.7B native:**

| benchmark (output length) | G4 | 1.7B | Δ | verdict |
|---|---|---|---|---|
| DevEval 500, pass@1 (code, ~450 tokens) | .336 | .274 | **+.062 [+.020, +.097]**; selection-free 400: +.068 [+.027, +.108] | **beats 1.7B** |
| ZebraLogic, 274 fresh puzzles (reasoning, 5–8k tokens) | .551 | .609 | −.058 [−.120, +.011] | **tie, leaning toward a loss** |
| ZebraLogic, 200 eval items (used for screening) | .580 | .595 | −.015 [−.085, +.055] | tie |
| **QuALITY-think, 200 (long context + ~1k-token reasoning output)** | **.755** | .665 | **+.090 [+.030, +.150]** | **beats 1.7B** (pre-registered) |
| QuALITY letters, 200 (1 token, reasoning off) | .685 | .570 | **+.115 [+.040, +.195]** | **beats 1.7B** (short-output win kept) |

| map (generic unless noted) | DevEval 500 pass@1 (Δ vs 1.7B) | ZebraLogic 200 acc (Δ vs 1.7B) | late drift | apply cost |
|---|---|---|---|---|
| 1.7B native | .274 | .595 | — | — |
| rc-3ba4 (old best generic) | .224 (−.050 [−.097, −.006]) | .395 (−.200 [−.280, −.135]) | 2.48 | ν 2 |
| G1n8 (ν 8 broad base + AM-chat stage 2) | .326 (**+.052 [+.018, +.084]**) | .425 (−.170 [−.255, −.095]) | 2.75 | ν 8 |
| G2n8 (ν 8 broad base + generic self-study stage 2) | .324 (**+.050 [+.014, +.084]**) | .510 (−.085 [−.155, −.015]) | 2.02 | ν 8 |
| **G4 (ν 8 broad base + logic-heavy generic self-study stage 2)** | **.336 (+.062 [+.020, +.097])** | **.580 (−.015 [−.085, .055]: tie); fresh 274: .551 vs .609 (−.058 [−.120, .011])** | 2.19 | ν 8 |
| task maps (one per bench, reference) | .306 | .790 | 1.07 | ν 2 |
| 8B native | .380 | .790 | — | — |

* G4's ZebraLogic 200 run is **exploratory**: its pre-registered gate (drift ≤ 1.8 on the first 50) was not met
  (2.24), and the full eval was run because GPUs were idle and the 50-item accuracy rose. G4 was also chosen among ~10
  arms using proxies on the first 50 ZebraLogic / 100 DevEval items. Confirmation on held-out ZebraLogic items (200+)
  and a second fit seed is the first follow-up.
* DevEval: contamination check clean; on the 400 items no proxy touched G1n8 is +.060 [+.021, +.096] vs 1.7B. Both ν 8
  maps tie the DevEval task map.
* **Recipe (G4; G2n8 is the same with the non-logic self-study mix):** the stage-1 base is a ridge on a broad generic mix: web, permissive GitHub Python (DevEval repos
  excluded), council-meeting transcripts, logic/science puzzles and AM chat; 240 × 32k-token docs, decontaminated.
  It uses **8 source layers per target layer** (kv_nu 8, not 2). Stage 2 is KVLingo distillation on 8B's own natural-
  length responses to generic instructions over contexts of the same five families (code: implement / complete /
  explain / test; meetings: summarize / decisions; web; AM chat), with half the rows Knights & Knaves + FLD deduction
  (thinking on), at the converged budget (early stop).
* **Cost:** 0.6 B map parameters, 1.2 GFLOP / token (7.5% of an 8B prefill). With the fused apply (`KVT_MAP_FUSED=1`)
  it runs at 4.6 ms per 1k context tokens: 1.7B prefill + map = 16.6 ms vs 8B prefill 37.3 ms, i.e. 2.2× faster.

**Why generic maps fail on long outputs, and what each fix did** (the hypothesis "ZebraLogic just needs the context,
code needs supervision" vs the "fidelity cliff"):
1. *The read:* uniform-R² fidelity has one steep cliff for every domain. At DevEval's in-domain R², puzzles are as
   unreadable as code (F .905, §8.2 a2). Code is not special in how R² maps to F. It is harder to reconstruct
   linearly with 2 source layers: even in-sample, ridge tops out at R² .69/.54 (§8.3).
2. *The lever for the read is source-layer capacity, then coverage:* more source layers cut F far more than R² suggests
   (in-sample DevEval F .77 → .17 from 2 → 28 layers; generic ν 8 base-only .90 → .50 on code, 1.05 → .55 on puzzles,
   §9.7). Broad generic data coverage helps code a lot (FineWeb → generic mix: base F .67 → .50 at ν 8). Data VOLUME
   beyond ~6.5M tokens does nothing for ν ≤ 8, and ν 28 only catches ν 8 at 65M tokens (§9.8). The remaining gap to the
   in-sample ceiling is coverage of the eval distribution, not volume.
3. *Code needs supervision, which can be generic:* on code, decoder-side distillation does most of the work.
   rc-3ba4's generic AM-chat stage 2 alone takes the base's F .90 → .32. On G1n8's ν 8 broad base the same stage 2 reaches
   the task map's F (.163 vs .157) and the task map's pass@1. The user's "code needs supervision" holds, but
   task-specific supervision is not needed.
4. *Long reasoning outputs fail by exposure amplification; generic stage-2 data over diverse contexts reduces but
   does not remove it:* every generic map's own-trajectory KL is 2–2.8× its teacher-forced KL by 1–2k tokens. This holds
   even at a good read (task base F .10: 3.4×; G1n8 F .15: 2.75×). The task map's in-domain trace distillation removes
   it (1.07×). On ZebraLogic, a better read alone (G1n8: F .225 → .154) bought +.03 and one on-policy round (G3) +.02.
   Replacing the AM-chat stage 2 with 8B's own long responses to generic instructions over code / meetings / web /
   puzzle contexts (G2n8) cut the drift to 2.02 and bought +.085. Making half of those responses constraint-logic
   reasoning (G4) looked like another +.070 on the 200 eval items, but on 274 fresh puzzles G4 − G2n8 = +.004. Both tie
   1.7B there (−.06, CI touching 0). **ZebraLogic is bound by drift, not by the read.** The remaining drift (2.0–2.2
   vs the task map's 1.07) is the gap to the task map (.79).

**Tried and killed (one knob each, proxies first):**
- non-linear MLP adapter (R1: flat at 160 steps);
- 4× stage-2 budget alone (R2: converges at ~280 steps, small TF gain, no accuracy gain);
- more generic data for the base (flat beyond 6.5M tokens);
- an all-28-layer map (data-limited, ≈ ν 8 at 65M tokens, 3.5× the cost);
- spread-layer and PCA-factorized maps (worse than the contiguous band);
- generic self-study stage 2 on the FineWeb ν 2 base (G2': small code gain, no drift change);
- one on-policy round on the best map (G3: tie; its off-policy control cannot even improve the init);
- a higher constraint-logic share in stage 2 (G4 vs G2n8: +.004 on fresh puzzles);
- sampling temperature .3 (tie);
- eval-time key renormalisation (arm numerically broken; the premise is also false, since mapped key norms equal native);
- stage-2 data volume ×3–4 (not run: G4's stage 2 stops before one pass over its data).

### 10.1 Late additions: G2n8 and G4 (H-dom: drift falls with long reasoning over constraint contexts)

**G2n8** `rc-55454b9da9ab` = G1n8's base with stage 2 swapped to the generic self-study corpus (8B responses on code /
dialogue / web / AM chat / puzzle contexts; the puzzle family is 92 Knights & Knaves + 92 FLD + 92 OpenThoughts, so
13% constraint-logic rows), converged (early stop at 115, best held-out self-study KL .1004 vs G2' .1260 on the ν 2
FineWeb base).

| proxy (same items) | rc-3ba4 | G1n8 | **G2n8** | task map |
|---|---|---|---|---|
| DevEval-100 TF F | .322 | .163 | **.139 [.127, .150]** | .157 |
| ZebraLogic-50 TF F | .216 | .147 | **.141 [.132, .149]** | .044 |
| ZebraLogic first-50 accuracy (1.7B .58) | .36 | .42 | **.48** (−.10 [−.26, .06] vs 1.7B) | .82 |
| late own/TF drift, first 50 | 2.74 | 2.68 | **2.20 [1.67, 2.89]** | 1.07 (n 200) |

Teacher-forced on code, G2n8 is below the DevEval task map. Its drift is lower than G1n8's (CIs overlap). Full DevEval 500
and ZebraLogic 200 for G2n8 are running.

**G4** `rc-5b5b6b1655f9` = G2n8 with ONLY the stage-2 corpus changed to `generic-selfstudy-logic` v1 (sha 2580e9c0):
692 logic rows (346 Knights & Knaves of 2–8 people + 346 FLD.v2 deductions, thinking ON) + 172 each of code /
dialogue / web / AM chat (the first rows of each v1 family). Pre-registered screen: TF F + late drift on ZebraLogic 50
and DevEval TF F (code regression check). Full ZebraLogic 200 only if drift ≤ 1.8.
*Why G4 is not eval-matched:* its logic half comes from two other generators and task families: truth-teller / liar
puzzles and formal deduction ("proved / disproved / unknown" from listed facts). There are no grid / assignment puzzles,
no houses, attributes or positional clues and no multiple-choice options. A regex removed every grid / zebra-style
item; no ZebraLogic data, kvt.zebra_synth outputs, LogiQA2 or GSM-Infinite were used; every unit was checked strictly
against all ZebraLogic test puzzles and questions (any shared word 13-gram drops it; none dropped). No other ungated
logic / state-tracking set was available offline (bAbI / vartrack exist only as registered kvt evals and were excluded).

**G2n8 DevEval 500:** pass@1 .324 [.275, .376]: **+.050 [+.014, +.084] vs 1.7B** (also beats it), +.100 vs rc-3ba4,
−.002 [−.026, .023] vs G1n8 (tie). The self-study stage 2 lowers DevEval TF F further (.163 → .139) without moving
pass@1. Two different generic stage-2 corpora on the same ν 8 broad base both beat 1.7B on code, so the DevEval win is
robust to the stage-2 data choice.

**G2n8 ZebraLogic 200 (paired, puzzle-clustered):** **.510 [.440, .575]**, −.085 [−.155, −.015] vs 1.7B (still a
loss), +.115 [.045, .185] vs rc-3ba4, **+.085 [+.030, +.145] vs G1n8** (one knob: stage-2 data AM chat → generic
self-study), +.065 [.005, .125] vs G3_M1. Late own/TF drift **2.02 [1.73, 2.35]** (G1n8 2.75 [2.43, 3.14]; task map
1.07); TF F proxy .148. **H-dom gets partial support:** a stage 2 of 8B's own long responses over diverse contexts, 13%
of them constraint-logic, lowers the drift and gives the largest ZebraLogic gain of any generic change, but does not
remove the drift. G4 (50% logic) tests the dose.

**Next steps (recommendation).**
1. *Default generic recipe:* G2n8 / G4 (ν 8 broad generic base + generic self-study stage 2 at the converged budget),
   applied with `KVT_MAP_FUSED=1`. It beats 1.7B on code (DevEval) and on short-output QA (QuALITY), ties on long
   reasoning (ZebraLogic), and is 2.2× faster than an 8B prefill.
2. *The open problem is drift on long reasoning outputs* (own-trajectory KL 2.0–2.2× teacher-forced, vs 1.07× for the
   task map). Every generic lever tried leaves it there: better read, more logic, one on-policy round, data volume.
   The only thing that removed it is trace distillation on the target task's own contexts. The honest next steps are:
   - (a) an in-domain-but-not-eval-matched test: trace distillation on 8B's long reasoning over STRUCTURED-context
     puzzles of other generators at task-map scale (465 items × 8 views, not 1,280 mixed rows × <1 pass), to find
     how close to the task map's drift a generic puzzle corpus gets;
   - (b) a longer stage-2 response cap (the eval runs 4–8k tokens; stage 2 sees ≤ 4k);
   - (c) multi-round on-policy distillation on the self-study prompts (one round on AM prompts was a tie).
3. *Capacity:* ν 8 is the sweet spot. The untested cheap route to ν 28's in-sample gain (code F .17) is a predictive
   reduced-rank (RRR / CCA) factorization; a variance (PCA) projection does not work.
4. *Confirmation still owed:* a second fit seed of G4 (running: proxies) and DevEval on items outside the 500-item
   eval set (other repositories).

### 10.3 QuALITY with reasoning ON (long context + long output) — pre-registered 14:50 UTC, before the run

* G4 on the first 200 questions of `quality_d50q10_think` (eval protocol: seed 0, first pass 4,096 tokens, out-of-budget
  retry at 8,192), paired with the staged 1.7B / 8B / rc-3ba4 rows of the same items, **article-clustered** 95% CIs.
  Earlier generic maps only tied 1.7B here (+.028 at n 50).
* **"G4 beats 1.7B on QuALITY-think" iff the CI of G4 − 1.7B excludes 0 above.** Also reported: the late own/TF drift
  ratio on G4's trajectories (`readout`, first 200 items).

**§10.3 result:** QuALITY-think, first 200 questions / 20 articles, paired, article-clustered:

| arm | accuracy | Δ vs 1.7B |
|---|---|---|
| 8B native | .865 [.815, .915] | +.200 [.145, .255] |
| **G4 (generic)** | **.755 [.695, .815]** | **+.090 [+.030, +.150]** |
| rc-3ba4 (old best generic) | .700 [.640, .765] | +.035 [−.020, .090] |
| 1.7B native | .665 [.600, .735] | — |

**Pre-registered criterion met: G4 beats 1.7B on QuALITY with reasoning on** (G4 − rc-3ba4 +.055 [.000, .110]). Mean
output ~1,060 tokens, 99% finished. Late own/TF drift: 1.03 / 1.18 / 1.29 / 1.56 at 0–64 / 64–256 / 256–1k / 1–2k (the
last bin has only 26 trajectories), far milder than on ZebraLogic. The drift that blocks ZebraLogic builds over 5–8k
reasoning tokens; at QuALITY's ~1k tokens it stays small.

*Incident (15:00 UTC):* /dev/shm filled to 100% (capture store 107 GB of generic-mix base captures + teacher-logit
memo 103 GB). The first G5 fit died saving its rollouts. Both are exact caches: the capture store was cleared (bases
are in the base cache) and the teacher memo trimmed to the last hour. G5 was restarted at 15:16; no result is affected.

**G4 fit-seed check (G4s1 `rc-96f5253aed0c`, seed 1, proxies only):** early stop at 130 (best held-out .0705 @110 vs
G4 .0694 @110). TF F ZebraLogic-50 .142 [.134, .150] (G4 .139), DevEval-100 .146 [.132, .160] (G4 .151), DevEval K/V
R² .59/.45 (G4 .58/.45). **The recipe reproduces across fit seeds within the CIs.**

### 9.12 ν sweep 2/4/6/8/12/16/28: selection on held-out GENERIC validation loss (pre-registered 15:55 UTC)

**Assignment (`kvt/layer_selection.py` relative_depth_scores):** target layer t (0-indexed, 36 target layers) has
centre c(t) = t·27/35 on the 28 source layers. S_t = the ν source layers nearest c(t), ties to the lower index. This is a
contiguous band centred on c(t), shifted at the edges: the paper's relative-depth match. Every target head sees all 8 KV
heads of S_t.

**Selection rule (written before the validation numbers exist):**
* Validation set: 100 generic-stream documents that come after the 65M-token prefix the moments were fit on (never in
  any fit; round-robin over the five families), 4,096-token windows: prefix 3,072 tokens → mapped, continuation 1,024
  tokens decoded by 8B teacher-forced.
* Validation loss = mean per-token KL(8B native ‖ 8B on the mapped prefix) over the continuation, per document. SE =
  standard error over documents of the paired difference to the best rung. Also reported: KL with no context (8B on
  the continuation alone; F_val = Σ KL_map / Σ KL_no-context) and centred K/V R² of the prefix (token 0 excluded).
* **Pick: the smallest ν whose validation KL is within 1 SE (paired) of the best ν.** Cost is listed per rung. The eval-
  context F (DevEval-100 / ZebraLogic-50) is a secondary column, reported only to check that validation tracks it.
* **Declared:** the eval-context F of ν 4/6/12/16 (65M tokens) was computed and seen at 15:49, before this rule was
  written (in response to the earlier request). The rule above uses validation data only.

**§9.12 result (generic stage-1 bases from the 65M-token generic stream, base only; validation = 100 held-out generic
documents):**

| ν | **val KL (± SE)** | Δ vs best (± paired SE) | F_val | val K / V R² | *DevEval-100 F (secondary)* | *ZebraLogic-50 F (secondary)* | params | fused ms / 1k tok (8B prefill 37.1) |
|---|---|---|---|---|---|---|---|---|
| 2 | .2024 ± .0100 | +.1004 ± .0060 | .697 | .691 / .524 | .737 | .956 | 0.15 B | 2.1 |
| 4 | .1563 ± .0086 | +.0543 ± .0036 | .538 | .725 / .573 | .636 | .748 | 0.30 B | 2.9 |
| 6 | .1312 ± .0078 | +.0292 ± .0023 | .452 | .741 / .597 | .560 | .639 | 0.45 B | 3.7 |
| 8 | .1174 ± .0072 | +.0154 ± .0016 | .405 | .751 / .612 | .511 | .550 | 0.60 B | 4.6 |
| 12 | .1061 ± .0066 | +.0041 ± .0006 | .365 | .761 / .627 | .470 | .480 | 0.91 B | 6.2 |
| **16** | **.1020 ± .0064** | **best** | .351 | .766 / .634 | **.463** | **.448** | 1.21 B | 7.9 |
| 28 | .1044 ± .0067 | +.0024 ± .0029 | .360 | .777 / .654 | .547 | .524 | 2.11 B | 7.1 (shared GEMM) |

No-context KL .2902. **Pre-registered pick: ν 16** (the smallest ν within 1 paired SE of the best is ν 16 itself; only ν 28
is within 1 SE). **Validation and eval-context F agree:** both rank ν 16 first, ν 12 second, ν 28 behind ν 12.
So ν 8 is not the plateau. The validation loss keeps falling to ν 16 (ν 8 → 16: −.0154 ± .0016, ~10 SE) and turns up at
ν 28 (overfit at 4M rows). Cost at ν 16: 1.2 B params, 2.4 GFLOP / token (15% of an 8B prefill), 7.9 ms / 1k fused,
so 1.7B prefill + map = 19.9 ms vs 37.1 (1.9× faster; ν 8: 2.2×).
**Caveat for the full recipe:** these bases use 65M tokens (4.1M rows); the G-arms' base is the 240 × 32k pool (≈ 0.48M
rows), where ν 16 could overfit. The ν for a full-recipe arm is therefore chosen by the same validation rule on bases
fit to the POOL docs (next job), before any G-arm with a new ν is fit.

**ν at the pool's data scale (same validation rule; bases fit with `why_scale.py` on the exact 232 pool docs the G-arms
use, ≈ 0.46M rows):** pool ν 8 .1241 ± .0072 (+.0084 vs pool best), **pool ν 12 .1157** (best), pool ν 16 .1160 (+.0003
± .0012, i.e. within 1 SE but larger ν), reference ν 16 fit on the 65M-token stream **.1020**. Rule → **ν 12 on the
pool**. ν 16 overfits the pool: it needs the bigger base data (65M ν 16 is −.014 below every pool rung). Following the
pre-agreed ladder: (1) the pool-chosen ν is 12 < 16, so (2) **G4n16s65** = G4's stage 2 (same data, budget, early stop)
on the ν 16 base fit to the 65M-token generic stream (`tools/stage2_on_base.py`; one knob vs a ν 16 pool base: base data
volume). Proxies first, selected by stage-2 held-out KL.

**G5 (75% logic) screen:** early stop 140 (best .0387 @120, own logic-75 held-out). TF F ZebraLogic-50 .130, DevEval-100
.152; ZebraLogic first-50 .60 (+.04 [−.06, .12] vs G4); late drift 2.23 (G4 2.24). **Gate not met** (no drift drop; the
50-item gains did not replicate for G4 either). No fresh-set run. The logic share is exhausted as a knob.

**Finding: the stage-2 reasoning traces are truncated before ZebraLogic's length.** The policy responses in G4's stage
2 (from `/root/r4/policy_store`; checked by the coordinator):
- thinking-on rows (n 864, cap 4,091 tokens): median = the cap, p10 2,082, **57% truncated at the cap**, often before
  the answer;
- thinking-off rows (n 516): median 792, p90 2,054, 3% at the cap.
ZebraLogic reasoning runs 5–8k tokens, so the map has **never been trained on its own long-reasoning regime past
~4k tokens**. That is a candidate cause of the residual drift (2.0–2.2×), which grows exactly there.
**G2n8long** `rc-456c2cd9d847`: the principle under test is "train on 8B's FULL natural output, whatever the input;
truncate nothing". It is G2n8 with the output cap raised to a safety-only 16,384 tokens and context_len 12,288 → 24,576
(coupled: the prompt cap stays 8,192; Qwen3's own limit is the ceiling). One knob: output truncation. The inputs are
still the same contexts, chunked at ≤ 7,500 tokens; "natural input length" is a possible later one-knob arm. The rows
and the early-stop rule are held; G2n8 was chosen as the cleaner base recipe. (A 12,288-cap version was started and
replaced after 2 min.) Readouts: the cap hit rate (goal ≲ 2–5%) and what the capped rows look like (loops?), the
per-family share of supervised tokens before vs after (with natural lengths, long reasoning rows dominate the loss;
that shift is part of this knob), stage-2 held-out KL, late drift out to 8k tokens on ZebraLogic 50, DevEval TF F.
Fresh ZebraLogic 274 only if drift drops clearly.

**G2n8text** `rc-bc2b0d8e1fcb` (the no-generation contrast): G2n8 with the stage-2 supervised continuation = the REAL
source text that follows each self-study context (code: the rest of the repo's files; meetings: the next segments;
web: the rest of the doc; puzzles: the dataset's own solution; chat: the AM row's response), with no instruction and no 8B
generation (corpus `generic-selfstudy-text` v1, sha 1421bc65, same rows / order / held-out split). Declared coupling:
continuation_source policy → next. Each response is capped at that row's own G2n8 supervised length. **Caveat that is
part of the knob:** the text arm supervises 0.54× the tokens (1.46M vs 2.68M). Puzzle solutions are 0.09× as long as 8B's
thinking traces, and code is 0.62×; dialogue / web / chat are ≈ 0.9×. In 359 rows (code 216, dialogue 93, web 50) too
little real text follows the context, so the context's own tail is the response.

**G4n16s65 (G4's stage 2 on the ν 16 base fit to 65M generic tokens):** early stop at 70, best stage-2 held-out KL
**.0725 @50 vs G4's .0694** (same held-out rows and the same cached 8B turns). The ν 16 / 65M base is better alone (base
validation KL .102 vs pool ν 8 .124) but worse after stage 2. **Not adopted** (selection = stage-2 validation KL).
Proxies are reported for information only.

### 10.4 Agreed plan from here (16:50 UTC)

1. The three running arms are one knob each vs their parent, selected on validation KL and then proxies:
   - G2n8long: full natural output vs G2n8;
   - G4n16s65: ν 16 / 65M base vs G4 (not adopted: worse stage-2 validation);
   - G2n8text: real-text continuations, no generation, vs G2n8.
2. **Canonical generic v2** = G2n8's recipe plus whichever knobs clearly help on validation + proxies. G2n8text is
   adopted only if it ties G2n8, as the simpler "no generation" recipe. If two knobs help, the combined map is fit once
   (declared as an assembly of individually tested knobs), selected by validation KL, and its proxies checked.
3. Rigorous evals for the canonical map: fresh ZebraLogic 274 + DevEval 500, paired vs 1.7B, clustered.
4. If it beats or ties 1.7B there: the all-eval screen at reduced n (as in 1014), vs 1.7B / 8B / old generic
   rc-a11b3dc31fd7 / rc-3ba4 / G4:
   - short QA, reasoning off (HellaSwag, PIQA, ARC-C, 50 each);
   - long-context QA, reasoning off (QuALITY, ContractNLI, BAMBOO, LongHealth, LongBench v2; 200 or the eval size);
   - reasoning on (QuALITY-think 200, LongHealth-think 100, ContractNLI / BAMBOO / LongBench-think 50);
   - DevEval (no QMSum).
   Then a macro table per supergroup with "gap closed". If GPU time is short, this screen comes before any further
   knob exploration.

**G4n16s65 proxies (information only; not adopted):** TF F ZebraLogic-50 .151 [.143, .159] (G4 .139), DevEval-100 .151
(= G4), DevEval K/V R² .64/.47 (G4 .58/.45); ZebraLogic first-50 .58 (+.02 vs G4). Own/TF drift from the 8,192-token readout:
1.67 / 1.51 / 1.86 / 1.80 at 256–1k / 1–2k / 2–4k / 4–8k. The matched 8k baselines for G4 and G2n8 are queued; the
2,048-token readouts above are not directly comparable. Higher K/V R² with a slightly worse puzzle F matches its
worse stage-2 validation KL.

**G2n8text (no generation) result:** early stop at 85 (best own-text held-out KL .0820; not comparable to G2n8's .1004, which
uses different targets; the shared generic validation is in §10.5). Proxies vs G2n8: TF F ZebraLogic-50 **.191** [.181,
.200] vs .141; DevEval-100 .158 vs .139; ZebraLogic first-50 .46 vs .48. **Does not tie G2n8 → not adopted.** Real-text
continuations (with their short puzzle solutions) do not replace 8B's own responses. The "no generation" recipe loses
most of the puzzle-read gain.

**Matched own/TF drift out to 8k tokens** (readout with 8,192-token trajectories, ZebraLogic first 50; bins 256–1k / 1–2k /
2–4k / 4–8k; 4–8k has n ≈ 31):

| map | 256–1k | 1–2k | 2–4k | 4–8k |
|---|---|---|---|---|
| G2n8 | 2.18 [1.81, 2.57] | 2.20 [1.67, 2.89] | 2.00 [1.52, 2.55] | 2.60 [1.72, 3.07] |
| G4 | 2.12 [1.74, 2.54] | 2.24 [1.69, 2.79] | 2.50 [1.72, 3.41] | 3.01 [2.03, 3.86] |
| G2n8text | 2.07 | 2.39 | 2.17 | 2.51 |
| **G4n16s65 (ν 16 base on 65M tokens)** | **1.67 [1.39, 1.96]** | **1.51 [1.20, 1.86]** | 1.86 [1.29, 2.70] | **1.80 [1.31, 2.45]** |

The ν 16 / 65M-token base cuts the exposure amplification more than any stage-2 change (1–2k: 1.51 vs 2.24 for G4).
Its stage-2 validation KL was worse, so it was not adopted by the selection rule. This is the first generic change that
moves the drift clearly, and a candidate for the canonical recipe if its accuracy follows. Noted for the user's
decision; not part of the pre-registered selection.

### 10.5 Shared generic validation of the full maps (generic stream, 100 held-out docs, 3,072-token mapped prefix → 1,024-token continuation)

| map | val KL (± SE) | Δ vs best (± paired SE) | F_val | K / V R² |
|---|---|---|---|---|
| **G4** | **.0631 ± .0032** | best | .217 | .645 / .549 |
| G2n8text | .0635 ± .0033 | +.0004 ± .0009 | .219 | .697 / .571 |
| G2n8 | .0639 ± .0031 | +.0008 ± .0004 | .220 | .683 / .557 |
| G1n8 | .0675 ± .0035 | +.0044 ± .0008 | .232 | .667 / .530 |
| G2' (ν 2 FineWeb base + self-study) | .1398 ± .0055 | +.0767 | .482 | .533 / .361 |
| rc-3ba4 | .1463 ± .0055 | +.0833 | .504 | .489 / .358 |

A short-continuation generic validation agrees with the proxies on the big steps (ν 8 broad base ≫ rc-3ba4) but cannot
separate the stage-2 variants. Neither it nor the stage-2 held-out KL (on self-study rows whose reasoning traces were 57%
truncated at ~4k) can see the long-output regime where the drift lives.

**Pre-registered (17:45 UTC, before any scoring): the selection metric for long-output generic recipes = LONG-validation
teacher-forced KL** on the 100 held-out rows of G2n8long's untruncated natural-length 8B rollouts (generic self-study
prompts, not eval data), averaged over all response tokens (late bins weighted as all tokens). It is also reported by
position bin (0–1k / 1–2k / 2–4k / 4k+). Secondary: the short self-study held-out KL, the generic-stream val KL above, and
(if cheap) own-trajectory vs TF drift on ~30 held-out generic logic prompts (K&K / FLD, not ZebraLogic) out to 8k. Arms,
forward only: G4, G4n16s65, G2n8, G2n8long, G1n8. **If G4n16s65 wins on long validation it is adopted**, and the
canonical candidate becomes the ν 16 / 65M base + G2n8long's full-length stage 2 (an assembly of individually tested
knobs, declared).

**G2n8long rollouts (natural length, safety cap 16,384):** thinking-on n 552: median 4,491 tokens, p75 7,161, p90 11,592,
mean 5,572; **cap hit 4.2%** (23 rows, 2 of them loops). Thinking-off n 828: median 761, p90 1,663; **cap hit 2.1%** (17
rows, 13 of them loops). Loops overall 2 / 552 and 13 / 828. Per family, before (G2n8, cap ~4k) → after (G2n8long):

| family | share of supervised tokens | mean tokens / row | rows at the cap |
|---|---|---|---|
| code | .159 → .155 | 1,541 → 2,330 | 6.2% → 5.1% |
| dialogue | .073 → .050 | 704 → 745 | 0.4% → 0.4% |
| web | .071 → .054 | 690 → 804 | 0.7% → 0.7% |
| puzzle | .376 → .390 | 3,647 → 5,858 | **63.4% → 3.6%** |
| chat | .321 → .352 | 3,114 → 5,286 | **43.5% → 4.7%** |
| total | 2.68M → 4.15M tokens (1.55×) | | |

The reweighting is modest (reasoning rows .70 → .74 of the loss). The main change is that 8B's reasoning is now seen to
its end (median 4.5k, p90 11.6k tokens), i.e. the 5–8k regime ZebraLogic drifts in. The inputs are unchanged (contexts
≤ 7.5k tokens).

**§10.5 result: LONG generic validation** (100 held-out self-study rows with G2n8long's untruncated 8B turns, teacher-
forced, forward only; native 8B NLL .2571):

| map | **long-val KL (± SE)** | Δ vs best (± paired SE) | KL 0–1k | 1–2k (n 57) | 2–4k (n 36) | 4k+ (n 27) | KL think on / off | mapped NLL |
|---|---|---|---|---|---|---|---|---|
| **G2n8** | **.0970 ± .0093** | best | .1047 | .0237 | .0118 | .0073 | .016 / .151 | .359 |
| G4 | .0995 ± .0097 | +.0025 ± .0008 | .1071 | .0239 | .0109 | .0066 | .015 / .156 | .360 |
| G4n16s65 | .1023 ± .0096 | +.0053 ± .0010 | .1098 | .0257 | .0138 | .0082 | .018 / .159 | .364 |
| G1n8 | .1227 ± .0121 | +.0257 ± .0031 | .1310 | .0245 | .0120 | .0065 | .014 / .195 | .385 |

**Pre-registered metric → G2n8 is best; G4n16s65 is not adopted** (worse overall and in the 2–4k / 4k+ bins). So the
ν 16 / 65M base's lower ZebraLogic drift does not show up as a better teacher-forced fit of long generic reasoning. The
teacher-forced KL on reasoning tokens is small and falls with position (.10 at 0–1k, < .01 after 2k), because most of
the long-output loss sits in the thinking-off rows and the first 1k tokens. A teacher-forced metric cannot measure
exposure amplification; only own-trajectory readouts do (still owed: the generic own-trajectory drift on held-out logic
prompts). G2n8long is added to this table after its fit.

### 10.6 Selection rule for long-output generic recipes (pre-registered 19:15 UTC, before any drift scoring)

* **Primary:** LONG-validation teacher-forced KL (§10.5). **Secondary, for exposure amplification (which teacher-forced
  KL cannot see):** a GENERIC own-trajectory drift metric on ~40 held-out generic prompts (K&K / FLD / OpenThoughts from
  the held-out side of generic-selfstudy v1, never ZebraLogic, plus a few long code / chat prompts). Each map samples
  its own trajectory (8B decoding on the map's cache, eval-protocol sampling, cap 8,192). The metric is the own-
  trajectory ÷ teacher-forced KL ratio by position bin out to 8k, where the teacher-forced reference is 8B's own natural
  trace for the same prompt (G2n8long's untruncated rollouts).
* **Rule: a recipe is eligible if its long-val TF KL is not worse than the best by > 2 paired SE; among eligible
  recipes, the lower generic late drift (1–8k bins pooled) wins.** Arms: G2n8, G4, G4n16s65, G2n8long.
* By the primary metric alone (§10.5), **G2n8** is the selected generic map (G4 is +.0025 ± .0008, ~3 SE worse).
  The all-plot evaluation therefore uses G2n8. G4's finished rows are kept as a secondary row. G4 had been chosen
  partly on eval-subset proxies; per the user's rule, the selection is now on generic validation only. On the clean
  evals the two tie (fresh ZebraLogic +.004; DevEval .336 vs .324).
* Queued after the plot suite and the drift metric (lower priority): **G2n8-full** = G2n8 with the whole ν 8 map (≈ 0.6 B
  params) trained directly from the ridge init instead of a rank-16 adapter. G2n8-r256 was dropped by the user. R1b
  (MLP adapter at the converged budget) was preempted and never completed.

**G2n8long fit:** early stop at 115, best held-out KL .0981 @95. This is on its own untruncated held-out targets, so it is
not comparable to G2n8's .1004; the comparison is the shared long validation in §10.5 (running).
**G2n8-full (adapter="full", commit b4e212e7):** the whole ν 8 map (603,979,776 fp32 params; + grads + AdamW = 9 GiB of
state) is trained directly from the ridge init W0 with the same loss / data / early stop. GPU smoke (4 docs, 2 steps, no
real warmup): peak 71.5 GiB (G2n8's linear fit: 38 GiB), 17.1 s per step. At lr 1e-4 the held-out KL jumped .523 → 1.186
in 2 steps, so early stopping kept W0. The lr 3e-5 config `rc-0f740edd1574` runs first (queued after the plot suite);
lr 1e-4 `rc-3c8f33490a35` only if 3e-5 learns. The existing low-rank adapter uses no alpha/rank scaling (scale 1, A ~
N(0, .02²), B = 0).

**G2n8long result (full natural-length stage-2 outputs, one knob vs G2n8):**
- **Long-val KL .0982 ± .0094, +.0012 ± .0005 vs G2n8** (≈ 2.4 paired SE worse: just outside the 2-SE eligibility
  window of §10.6); every position bin is ≈ G2n8.
- TF F: ZebraLogic-50 .152 [.143, .160] (G2n8 .141); DevEval-100 .151 (G2n8 .139).
- ZebraLogic first-50: .50 (+.02 vs G2n8).
- Matched 8k drift: 2.00 / 2.37 / 2.39 / 3.20 at 256–1k / 1–2k / 2–4k / 4–8k (G2n8 2.18 / 2.20 / 2.00 / 2.60).

**Not adopted.** Training on 8B's untruncated reasoning (4.2% / 2.1% cap hits instead of 63% / 44%) does not reduce
the exposure amplification and slightly worsens the per-token fit. The truncation finding was a plausible cause; this
one-knob test refutes it, so truncated traces were not why the generic maps drift. **Canonical generic v2 = G2n8**
(selected on long generic validation). G4 (+.0025), G4n16s65 (+.0053), G2n8long (+.0012) and G2n8text are all worse
on it. Pending: the generic drift metric (§10.6) for G2n8 / G4 / G4n16s65 / G2n8long, and G2n8-full.


### 10.7 All-eval result for the canonical map (G2n8) — every eval of plots/1013_p1_accuracy.png

The full per-eval table (1.7B / 8B / old generic / G2n8 / task map, clustered CIs, G2n8 − 1.7B) is in
`reports/1016_canonical_generic_map.md` §2. Summary vs 1.7B:
- **beats** (11): HellaSwag +.084, PIQA +.034, ARC-C +.068, QuALITY +.070, ContractNLI +.214, BAMBOO +.143, LongBench v2
  +.155 (all reasoning off), QuALITY-think +.054, ContractNLI-think +.112, LongBench v2-think +.165, DevEval +.050;
- **ties** (4): LongHealth off +.000, LongHealth on +.045, BAMBOO-think +.036, QMSum +.012;
- **loses** (1): ZebraLogic −.085 (200 eval items; fresh 274: −.062, a tie).
Against the old 1013 generic map, the big gains are on long contexts: ZebraLogic .185 → .510, LongHealth .540 / .520 →
.675 / .820, ContractNLI .632 → .692, LongBench v2 .330 / .299 → .412 / .371, QMSum .272 → .334. It is slightly below on
the short-QA trio and BAMBOO-think. The plot (generic bar replaced by "generic v2 (G2n8)") is at
`/workspace/lambda_OT/kvt/plots/1013_p1_accuracy.png` (`tools/plot_1013_p1.py --v2-name G2n8`; plots/ is gitignored).

### 10.8 Generic own-trajectory drift (§10.6 secondary metric) and the selection

40 held-out generic prompts (20 puzzle rows K&K / FLD / OpenThoughts, thinking on; 10 code + 10 AM-chat rows with the
longest prompts; never ZebraLogic). Each map samples its own turn (cap 8,192, eval sampling). Teacher-forced reference =
8B's natural turn for the same prompt. Own ÷ TF KL by bin (balanced, ratio of sums, SE over rows):

| map | 0–256 | 256–1k | 1–2k | 2–4k | 4–8k | **late 1–8k** | own capped | native p<.01 / 1k |
|---|---|---|---|---|---|---|---|---|
| **G2n8** | 1.13 ± .07 | 1.38 ± .10 | 1.66 ± .30 | 1.00 ± .14 | 1.21 ± .10 | **1.32 ± .13** | .10 | 1.65 |
| G4 | 1.31 ± .13 | 1.23 ± .11 | 1.23 ± .13 | 1.01 ± .09 | 1.20 ± .11 | **1.09 ± .08** | .17 | 1.48 |
| G4n16s65 | 1.10 ± .09 | 1.32 ± .08 | 1.25 ± .16 | 1.13 ± .16 | 1.03 ± .11 | **1.17 ± .08** | .12 | 1.66 |
| G2n8long | 1.18 ± .07 | 1.36 ± .14 | 1.22 ± .16 | 1.29 ± .20 | 0.98 ± .14 | **1.18 ± .08** | .17 | 1.51 |

* **Selection by the pre-registered rule:** eligible = long-val TF KL within 2 paired SE of the best (G2n8). G4 is +3.1 SE,
  G4n16s65 +5.3 SE and G2n8long +2.4 SE, so only G2n8 is eligible. **G2n8 remains the canonical generic map.**
* **The generic drift metric does not reproduce ZebraLogic's amplification.** On generic prompts every map's own
  trajectory costs only 1.1–1.3× its teacher-forced KL, vs 2.0–2.8× on ZebraLogic, and the arm differences are within
  ~1.5 SE. Its ranking also disagrees with ZebraLogic's (generic: G4 < G4n16s65 ≈ G2n8long < G2n8; ZebraLogic 8k:
  G4n16s65 < G2n8 < G4 < G2n8long). So the large drift is specific to long constraint-tracking reasoning over a
  structured context, which the generic held-out prompts (whose contexts are mostly short) do not exercise. A generic
  proxy for it would need long-context, long-reasoning prompts, e.g. other generators' structured puzzles with 5–8k
  reasoning. **Open.**

**G2n8-full (whole ν 8 map trained from W0), lr 3e-5:** held-out .2923 (base) → .1546 @4 → **.1287 @14** (lr still warming
up, 1.4e-5), then no further improvement as the lr reached 3e-5; early stop at 35 (22.7 s / step, 46.5 GiB peak). The
rank-16 adapter reached .1004. Training the full map learns fast at a tiny lr but stalls well above the low-rank adapter.
Data (1,280 rows) is the limit, not capacity; the low-rank adapter regularizes. With 2 values max, the second value is
lr 1e-5 (`rc-f538337203bf`, running) rather than 1e-4 (which diverged in the smoke and would be past the point where
3e-5 stalled).

### 10.9 Is on-policy (8B-authored) supervision the key? G2n8 vs G2n8-q38 (same prompts) — pre-registered 21:00 UTC

* **Arm G2n8-q38** (user decision; replaces the Gemini / DeepSeek-R1 / DeepSeek-v4-pro variants, of which only R1 had
  started: 42 rows, $0.26, unused): identical to G2n8 (same ν 8 generic-mix base, the exact 1,380 generic-selfstudy v1
  prompts / order / split, rank 16, lr, early stop, seed 0) except **the author of the stage-2 responses**. They come
  from **qwen/qwen3.8-2.4t-a95b** (Qwen3.8 2.4T-A95B, open weights) via OpenRouter instead of 8B. Thinking-on rows carry Qwen3.8's
  raw chain of thought, rendered `<think>\n{reasoning}\n</think>\n\n{answer}`; thinking-off rows carry a no-reasoning
  answer after the empty think block. The same ≤ 4,096-token cap rule as G2n8. 8B stays the teacher (KL of 8B on its own
  cache vs the mapped cache over the Qwen3.8 tokens). Declared coupling: continuation_source policy → next (fixed corpus).
  (A Gemini version was replaced before generation: Gemini returns only reasoning summaries.)
* **Readout:** shared long-val TF KL (the 100 held-out rows with 8B's untruncated answers = the deployment
  distribution) and the generic drift metric, by the §10.6 rule; proxies TF F ZebraLogic-50 / DevEval-100 and 8k
  ZebraLogic drift.
* **Decision rule:** if G2n8-q38 is worse than G2n8 on long-val by > 2 paired SE → on-policy (8B-authored) supervision
  matters, and the canonical recipe keeps 8B's own answers. If it ties (within 2 SE) or beats → the response author is
  not the key: off-policy gold text works as well, and full ZebraLogic fresh 274 + DevEval 500 are run for it.
* **Seed noise:** the G2n8 seed-1 refit (`rc-c5c9ff6025f4`, running) gives the seed-to-seed spread of every proxy,
  reported next to all arm differences.

**G2n8-full, second lr (1e-5, `rc-f538337203bf`):** held-out (G2n8's own self-study held-out, same targets) .2923 (base) →
.1450 @9 → .1194 @24 → .1124 @64 → **.1096 @120**, early stop at 140. Both lrs end above the rank-16 adapter's **.1004**
(lr 3e-5: .1287, stalled once lr passed ~1.5e-5). **Training the whole 0.6 B-parameter map directly from the ridge init is
worse than the rank-16 correction at both lrs. Not adopted.** With 1,280 rows × < 1 pass, the low-rank adapter is the
better-regularised choice, and capacity in the correction is not the bottleneck (cf. R1: MLP, 1014: rank 256).

**G2n8-q38 result (verdict, 2026-10-17 01:00 UTC; rule above).**
- Fit `rc-1a22600347b9`, corpus `generic-selfstudy-q38` v1 (sha 35f6e8a2, after regenerating 47 empty rows).
- Early stop at 115, best held-out .1009 @95. That held-out set is Qwen3.8's own answers, so it is not comparable to
  G2n8's .1004.
- API cost $36.73.

| readout | G2n8 | **G2n8-q38** | q38 − G2n8 | seed gap (§10.10) |
|---|---|---|---|---|
| **long-val TF KL** (8B's untruncated answers) | .0970 | **.1012** | **+.0042 ± .0009 paired (4.8 SE worse)** | .0006 |
| long-val by length 0–1k / 1–2k / 2–4k / 4k+ | .1047 / .0237 / .0118 / .0073 | .1096 / .0264 / .0129 / .0088 | worse in every bin | — |
| long-val thinking on / off | .016 / .151 | .018 / .157 | worse in both | — |
| TF F ZebraLogic-50 / DevEval-100 | .141 / .139 | .163 / .149 | +.022 / +.010 (CIs separate on ZebraLogic) | ≤ .004 |
| ZebraLogic 8k own/TF ratio, 1–2k / 4–8k | 2.20 / 2.60 | 1.94 / 2.26 | lower, but see the next row | .26 / .13 |
| ZebraLogic late 1–8k absolute own KL / hazard per 1k (§10.14 method) | .0287 / 1.50 | .0277 / 1.20 | −.0011 [−.0065, +.0053] / −.30 [−.76, +.18] (ties) | +.0015 / −.16 |
| generic drift, late 1–8k ratio | 1.32 ± .13 | 1.31 ± .21 | tie | .16 |
| ZebraLogic first-50 accuracy | .48 | .52 | +.04 (within the seed gap) | .06 |

- **Verdict: on-policy (8B-authored) supervision matters.** Gold answers from a far stronger model (Qwen3.8
  2.4T-A95B) on the exact same prompts make the map clearly worse on long generic validation: 4.8 paired SE, 7× the
  seed gap, worse in every position bin and in both thinking modes. Teacher-forced fidelity on ZebraLogic is also
  worse (F +.022).
- Its lower ZebraLogic drift ratio is a denominator effect: TF KL is higher (.0149 vs .0134), while absolute own KL
  and hazard tie G2n8. So off-policy text does not buy less drift either.
- Mechanism (consistent with §3 of 1016): distilling 8B's next-token distribution along token sequences 8B itself
  would produce trains the map where 8B actually decodes. Another model's text puts the supervised positions on
  sequences 8B finds less likely (q38 mapped NLL on long-val .365 vs .359).
- Per the pre-registered rule, the full ZebraLogic 474 / DevEval 500 evals are NOT run for q38. The canonical recipe
  keeps 8B's own answers.

### 10.10 Seed-to-seed spread of the canonical recipe (G2n8 seed 0 vs seed 1 `rc-c5c9ff6025f4`, same recipe and data)

| readout | G2n8 seed 0 | G2n8 seed 1 | seed gap | largest arm gaps vs G2n8, for comparison |
|---|---|---|---|---|
| stage-2 held-out KL | .1004 (@95) | .1012 (@95) | .0008 | — |
| **long-val TF KL** | .0970 | .0976 | **+.0006 ± .0005** | G4 +.0025, G4n16s65 +.0053, G2n8long +.0012 |
| TF F ZebraLogic-50 / DevEval-100 | .141 / .139 | .145 / .138 | ≤ .004 | G2n8text +.050 / +.019; G4n16s65 +.010 / +.012 |
| generic late (1–8k) own/TF drift | 1.32 ± .13 | 1.16 ± .08 | .16 | G4 −.23, G4n16s65 −.15, G2n8long −.14 |
| ZebraLogic 8k drift, 1–2k / 4–8k | 2.20 / 2.60 | 2.46 / 2.73 | .26 / .13 | G4n16s65 1.51 / 1.80 (−.69 / −.80) |
| ZebraLogic first-50 accuracy | .48 | .54 | .06 | G4 +.08, G5 +.12, G2n8text −.02 |

* **Gaps that exceed seed noise:** the long-val differences of G4 (4× the seed gap) and G4n16s65 (9×); the TF-F loss of
  G2n8text; and G4n16s65's lower ZebraLogic drift (≈ 3× the seed gap). **Gaps within seed noise:** all generic-drift
  differences between arms, the ZebraLogic-50 accuracy differences (±.06 between seeds), and G2n8long's long-val gap
  (2× the seed gap: marginal).
* The canonical recipe reproduces across fit seeds. The selection of G2n8 by long-val stands. The generic drift metric
  cannot separate arms at this n.

### 10.11 Does supervision length matter? G2n8-sup1k (supervised turn capped at 1,024 instead of 4,096)

* **Arm** `rc-8660e1807241`: G2n8 with `learned.continuation` 4096 → 1024 (declared coupling: `learned.context_len`
  12288 → 9216, so the prompt cap stays 8,192). It reuses **G2n8's exact cached 8B turns**, each cut to its first
  1,024 tokens (`tools/truncate_policy_store.py`: same rows / order / split / prefixes / sampling, recomputed stop
  stats). There is no new generation. Early stop at step 205 (best held-out .1037 @185, on its own 1k targets, so not
  comparable to G2n8's .1004). Fit time 41 min.
* **What the cap changes (part of the knob, stated plainly):** supervised tokens 2.69M → 1.18M (43.9%). The cap cuts
  59% of training turns: puzzle 100%, chat 96%, code 67%, dialogue 20%, web 11%. So the **family mix shifts** as well
  (share of supervised tokens: puzzle 37.5 → 23.9%, chat 32.0 → 23.7%, code 15.9 → 21.3%, dialogue 7.3 → 15.6%,
  web 7.2 → 15.5%). Thinking-on turns become almost all reasoning prefixes (539 of 552 capped).

| readout | G2n8 | **G2n8-sup1k** | sup1k − G2n8 (paired) | sup1k − 1.7B | seed gap (§10.10) |
|---|---|---|---|---|---|
| long-val TF KL (100 rows, 8B's untruncated answers) | .0970 | **.0936** | **−.0034 ± .0009 SE** (better, 3.8 SE) | — | .0006 |
| long-val by length 0–1k / 1–2k / 2–4k / 4k+ | .1047 / .0237 / .0118 / .0073 | .1008 / .0229 / .0118 / .0080 | gain in 0–1k, 4k+ slightly worse | — | — |
| long-val thinking on / off | .016 / .151 | .0159 / .1454 | gain is in thinking-off rows | — | — |
| DevEval 500 pass@1 | .324 | **.336** | +.012 [−.018, +.039] (tie) | **+.062 [+.019, +.097]** | — |
| ZebraLogic eval 200 | .510 | .500 | −.010 [−.070, +.045] (tie) | −.095 [−.165, −.030] | — |
| ZebraLogic fresh 274 | .547 | .540 | −.007 [−.062, +.044] (tie) | −.069 [−.131, −.011] | — |
| TF F ZebraLogic-50 / DevEval-100 | .141 / .139 | .139 / .141 | −.002 / +.002 (tie) | — | ≤ .004 |
| ZebraLogic 8k drift, 1–2k / 4–8k | 2.20 / 2.60 | 2.04 / 2.21 | −.16 / −.39 (within seed noise at n 50) | — | .26 / .13 |
| ZebraLogic first-50 accuracy | .48 | .50 | +.02 | — | .06 |

* **Verdict:** supervising only the first 1,024 tokens of each answer is **at least as good**: long-val is slightly
  better (beyond seed noise), and DevEval and ZebraLogic tie G2n8. Against 1.7B, ZebraLogic fresh moves from a
  borderline tie (G2n8 −.062 [−.128, +.007]) to a narrow loss (−.069 [−.131, −.011]); the sup1k − G2n8 difference itself
  is −.007, so this is the same result on either side of the CI edge, not a change. **Long supervised answers are not
  what makes the map work on long outputs.** The long-val gain comes from the short / thinking-off rows, which have a
  larger share of the supervision under the cap, so it may be a mix effect rather than a length effect (not separated).
  Supervision past 1k tokens buys nothing measurable here, and a 1k cap cuts stage-2 supervised tokens to 44%
  (rollouts could also stop at 1k). The canonical recipe is not changed by this (one arm, one seed).

### 10.12 Round 5: improving the generic map further (pre-registered 2026-10-17 00:20 UTC, before any run)

ZebraLogic is the only remaining loss of the generic map vs 1.7B, and its failure mode is late own-trajectory drift
(§10.1, §10.8). Arms build on **G2n8-sup1k's stage 2** (it ties G2n8 and is cheaper) and change one knob each.
**Selection:** long-val TF KL (primary; eligible = within 2 paired SE of the best, or better), generic drift (secondary).
Eval proxies (TF F ZebraLogic-50 / DevEval-100, 8k ZebraLogic drift, ZebraLogic-50 accuracy) are for information only.
**Full ZebraLogic 474 (200 eval + 274 fresh) + DevEval 500 only for arms eligible on long-val.** Seed noise from §10.10.

* **H1: base fidelity drives drift.** The only generic change that lowered ZebraLogic drift beyond seed noise was the
  ν16 / 65M-token ridge base (G4n16s65: 8k drift 1.51 / 1.80 vs 2.2–2.7), which was tested under G4's stage 2.
  **Arm sup1k-n16s65** = sup1k's stage 2 unchanged (`tools/stage2_on_base.py --run-config /root/r4/G2n8sup1k.json`),
  on the base `/root/r4/scale/generic_s16_w4096/base_65000000_k16.safetensors` (ν16, 65M generic-stream tokens,
  stride 16; `tools/why_scale.py`). One knob vs sup1k: **the stage-1 base**. The ν (8 → 16) and the token count
  (6.5M generic-mix → 65M generic stream) change together, as in G4n16s65. **Prediction if H1 holds:** 8k ZebraLogic
  drift clearly below sup1k's (2.04 / 2.21, beyond the seed gap .26 / .13), long-val not worse, and ZebraLogic
  accuracy up. **Cost:** ν16 apply = ~15% of an 8B prefill (1.9× faster end to end), vs ν8 4.6 ms per 1k context tokens = ~12%.
* **H2: long context × long reasoning is never trained.** In generic-selfstudy v1, every long-context row (code /
  dialogue / web) is thinking-OFF, and the thinking-ON rows (puzzle / chat) have short contexts. So the map never sees
  long reasoning over a long mapped context, which is the regime of ZebraLogic / QuALITY / LongHealth / BAMBOO-think.
  **Arm sup1k-think** = sup1k with **thinking ON for the code / dialogue / web rows**: the same prompts, new 8B
  natural-mode rollouts for those 828 rows, the same 1,024-token cap, per-row seeds unchanged. One knob vs sup1k:
  **the thinking flag of the long-context rows** (and, by consequence, their responses become reasoning + answer).
  **Prediction if H2 holds:** lower 8k ZebraLogic drift and better TF F on ZebraLogic, long-val not worse on thinking-on
  rows. If it is eligible, QuALITY-think / LongHealth-think 200 are added to its readouts.
* **H3 (only if time remains):** ν28 base on the same 65M tokens + sup1k stage 2 (**cost ~26% of an 8B prefill**).
* **Decision:** an arm replaces sup1k / G2n8 as the recommended canonical map only if it is eligible on long-val AND
  clearly better on ZebraLogic fresh 274 (CI of the difference excludes 0) without losing DevEval. Otherwise the
  canonical map stays as it is, and the arm's readouts are reported as information.

### 10.13 Round 5, revised after the critic review (`scratchpads/1017_critic_round.md`; adopted 2026-10-17 00:30 UTC, pre-registered before any round-5 arm reads out)

The critic found that the §10.12 selection cannot judge a ZebraLogic fix. Long-val TF KL is blind to drift: it is
dominated by thinking-off rows and the first 1k tokens, and its paired SE is ~.001. The gendrift proxy uses held-out
ROWS of the training generators, not held-out generators. H1 is likely rejected by long-val before its readout means
anything, because G4n16s65 was +5.3 SE. H2 targets the wrong regime for ZebraLogic, whose contexts are short (median
~305 tokens). The plan is therefore:

**(1) Round-5 diagnostics (CPU, zero training; existing 8k ZebraLogic-50 readouts; results in §10.14 before any arm
reads out).**
- (a) Decompose the drift ratio: ABSOLUTE own-trajectory KL and the native-p<.01 hazard per 1k tokens at 1–8k for G2n8
  s0 / s1, G4, G4n16s65, G2n8long and sup1k. If G4n16s65's absolute KL / hazard is not below G2n8's beyond the s0–s1
  gap, its "drift cut" is a denominator effect.
- (b) Does drift predict failure? Per item, correctness on own hazard with puzzle fixed effects (maps × 50 puzzles).
- (c) Drift vs context length.

**(2) LOGO-KK (replaces H1 on GPU1): is amplification caused by the context generator being absent from stage 2?**
- **Arm** = G2n8 seed 0 (`rc-55454b9da9ab`) minus its Knights & Knaves stage-2 rows (train and held-out). It reuses
  G2n8's cached 8B turns: no generation, same base, same early-stop rule. One knob: **K&K rows in stage 2** (declared
  coupling: ~7% fewer rows; FLD / OpenThoughts kept).
- **Readout set (generic, never ZebraLogic):**
  - 48 fresh K&K puzzles (6–8 people, outside every corpus split);
  - 48 fresh FLD.v2 items as the in-coverage control;
  - ZebraLogic 13-gram decontamination rule;
  - TF reference: 8B native natural turns, cap 8,192;
  - each map samples its own trajectory with eval sampling.
- **Primary:** late 1–8k own/TF ratio on the K&K prompts, child − parent, paired by prompt, bootstrap over prompts.
  Every ratio is reported with the absolute own KL and the native p<.01 hazard per 1k.
- **Secondary:** the same on FLD (specificity); long-val TF KL (no harm); K&K accuracy (information).
- **Prediction if novelty holds:** K&K late ratio parent ~1.2 → child ≥ 1.6, with the hazard rising alike; FLD changes
  by < .2; long-val within noise.
- **Rule:**
  - **Supported:** K&K Δratio ≥ +.4, CI excluding 0, hazard up, and FLD |Δ| < .2. Then the secondary metric is rebuilt
    as leave-generator-out drift, the generic route to ZebraLogic becomes generator breadth, and H1 is re-judged on
    held-out-generator drift.
  - **Refuted:** K&K Δratio CI includes 0 and |Δ| < .2. Then coverage is not the driver (long constraint-tracking
    depth or length is), and the next test is drift vs reasoning depth (K&K 3 vs 8 people) under the parent.
  - **In between:** reported, nothing changes. Ties are ties.

**(3) H1 (sup1k-n16s65) is on hold.** It runs after LOGO-KK only if diagnostic (a) shows G4n16s65's ABSOLUTE drift is
lower beyond the seed gap AND (b) shows hazard predicts correctness. Otherwise it is skipped, with the reason stated.

**(4) H2 (sup1k-think) is retargeted to long context × reasoning** (GPU0, after the plot suite). The arm is unchanged
from §10.12. **Selection:** long-val no harm (within 2 paired SE of sup1k, or better). **Target readouts:** the
long-context reasoning evals where G2n8 only ties 1.7B, on the plot's item sets: LongHealth-think 200, BAMBOO-think 84,
and QuALITY-think 500. Each is paired vs sup1k on the same items, with clustered CIs. ZebraLogic is information only.
H2 is reported as helping only if the CI of H2 − sup1k excludes 0 on at least one target eval with no target eval
clearly worse.

### 10.14 Round-5 diagnostics (zero training; results 2026-10-17 01:00 UTC, before any round-5 arm read out)

Data: the existing 8k ZebraLogic first-50 readouts (per-token TF KL on 8B's own response, and own-trajectory KL plus
8B-native probability along each map's own eval trajectory, cap 8,192), 50 items = 50 puzzle clusters, 1,000
puzzle-cluster resamples, paired (same resamples) vs G2n8 s0. Script `tools/round5_diag.py`; output
`/root/r4/round5_diag.txt`. "Hazard" = native p < .01 tokens per 1k own tokens.

**(a) Drift decomposed, late 1–8k pooled:**

| map | own KL / token | TF KL / token | ratio | hazard /1k | own KL − G2n8 | hazard − G2n8 | ratio − G2n8 |
|---|---|---|---|---|---|---|---|
| G2n8 (s0) | .0287 | .0134 | 2.15 | 1.50 | — | — | — |
| G2n8 s1 (seed gap) | .0302 | .0136 | 2.23 | 1.34 | +.0015 [−.0052, +.0082] | −.16 [−.66, +.29] | +.08 [−.42, +.55] |
| G4 | .0318 | .0130 | 2.44 | 1.64 | +.0031 [−.0049, +.0114] | +.14 [−.50, +.80] | +.29 [−.31, +.91] |
| **G4n16s65** | .0254 | **.0152** | **1.67** | 1.02 | **−.0033 [−.0098, +.0036]** | **−.49 [−.99, +.01]** | −.48 [−.96, −.01] |
| G2n8long | .0347 | .0140 | 2.48 | 1.51 | +.0060 [−.0027, +.0149] | +.01 [−.56, +.57] | +.33 [−.30, +.96] |
| G2n8-sup1k | .0280 | .0140 | 2.00 | 1.18 | −.0008 [−.0067, +.0048] | −.33 [−.78, +.08] | −.15 [−.57, +.25] |

- G4n16s65's ratio cut is about half denominator: its TF KL is 13% HIGHER than G2n8's (.0152 vs .0134). Its absolute
  own KL is −12%, and the CI includes 0.
- Its hazard is −.49 per 1k, 3× the seed gap, but the CI touches 0 ([−.99, +.01]). By bin, only 4–8k excludes 0
  (−.53 [−1.07, −.02]). At 0–1k its own KL is clearly lower (−.020 [−.037, −.004]).
- So the "drift cut" is **real in direction but not established**: the absolute own KL is not below G2n8's beyond
  noise, and the hazard is borderline.
- No other map differs from G2n8 beyond noise on absolute own KL or hazard.

**(b) Does drift predict failure?** Yes, within puzzle. Per (map, item), 6 maps × 50 items, item fixed effects (linear
probability, within-item demeaned, puzzle bootstrap):

| predictor | within-item slope (accuracy per unit) [95% CI] | effect of +1 SD | discordant pairs (wrong map has higher drift) |
|---|---|---|---|
| hazard /1k, whole trajectory | −.054 [−.097, −.019] | −.09 | 111 / 182 (sign test p .004) |
| own KL, whole trajectory | −4.25 [−7.02, −1.90] | −.10 | 122 / 182 (p < .001) |

The late-1k+ versions agree (−.057 / −.094 per SD). Association only: a trajectory that has already gone wrong may also
produce surprising tokens. The causal part is the earlier re-anchoring result (§8): ~100% rescued at the first
divergence.

**(c) Drift vs context length.** Item-level drift averaged over maps; ZebraLogic contexts are 202–489 tokens (median 304).
- Hazard vs context length: ρ +.73, own KL ρ +.69, ratio ρ +.60, TF KL ρ +.32 (all p < .03).
- But context length is puzzle size (houses × attributes vs context: ρ +.93).
- **Within a puzzle size, hazard does not follow context length (ρ +.17, p .26).** Bigger puzzles drift more: deeper
  constraint tracking, not longer context.
- Long-context training (H2) has no route to ZebraLogic, as the critic expected.

**Consequences (rules of §10.13):**
- **H1 is SKIPPED.** Its precondition was (a) AND (b). (b) holds, but (a) does not: G4n16s65's absolute own KL is not
  lower beyond noise, its hazard CI includes 0, and part of its ratio cut comes from a worse teacher-forced fit.
- **H2 stays retargeted** to the long-context reasoning evals (§10.13 (4)). ZebraLogic is information only.
- **LOGO-KK proceeds** as pre-registered. Since drift scales with puzzle size, its readout set (K&K with 6–8 people)
  sits in the high-depth regime. If LOGO-KK is refuted, the critic's next test (drift vs K&K depth, 3 vs 8 people) is
  supported a priori by (c).

### 10.15 LOGO-KK result (pre-registered §10.13 (2)): is amplification caused by the generator being absent from stage 2?

**Arm** `rc-b89bb9b43999` = G2n8 minus its 85 train + 7 held-out Knights & Knaves stage-2 rows. It reuses G2n8's cached
8B turns bitwise; corpus `generic-selfstudy-nokk` v1 (sha d70e4cc5). Early stop at 195, best held-out .1036 @175 (on its
own 93 held-out rows; G2n8 stopped at 115).

**Readout set** `generic-kkfld-fresh` v1 (sha 8424c03f):
- 48 fresh K&K puzzles (6 / 7 / 8 people, 16 each) + 48 fresh FLD.v2 items;
- self-study-side units used by no corpus; 13-gram filters dropped 0;
- 8B native turns at cap 8,192 as the TF reference;
- each map's own trajectory with eval sampling;
- window 1–8k (rows where both own and TF reach 1,024); 4,000 bootstraps over prompts, paired.

| source | n | own/TF ratio parent → child, Δ [95% CI] | absolute own KL, Δ | hazard /1k, Δ | accuracy parent / child |
|---|---|---|---|---|---|
| **K&K (left out)** | 48 | 1.00 → 1.02, **+.02 [−.06, +.11]** | .0078 → .0103, +.0025 [+.0018, +.0032] | .10 → .18, +.08 [+.01, +.14] | .438 / .396 (8B native .354 at the 8k cap) |
| FLD (control) | 47 | 1.40 → 1.47, +.07 [−.24, +.39] | .0181 → .0190, +.0009 [−.0030, +.0052] | .78 → .64, −.14 [−.52, +.24] | — |

**Noise floor (G2n8 seed 1 − seed 0 on the same 96 prompts, `gdpair.G2n8s1-G2n8`):**
- K&K: Δratio **+.21 [+.05, +.38]**, own KL +.0019 [+.0006, +.0035], hazard +.10 [+.02, +.20];
- FLD: Δratio +.17 [−.11, +.45].

So the child's absolute increases on K&K (+.0025 own KL, +.08 hazard) are **the size of the seed-to-seed spread**, and
the "coverage buys ~30% fidelity" reading below is NOT established beyond seed noise. The ratio refutation stands:
Δ +.02 is below the floor itself, and the pre-registered threshold (+.4) is about 2× the floor.

Long-val (no harm): .0946 vs G2n8 .0970, **−.0023 ± .0008 paired (better)**. This is probably the stopping point (195 vs
115 steps, on a different held-out set) and/or the smaller puzzle share (as with sup1k: the gain is in the thinking-off
rows, .1467 vs .151). Not separated.

* **Verdict: REFUTED, for what it tested** (pre-registered rule: K&K Δratio CI includes 0 and |Δ| < .2). Removing K&K
  from stage 2 makes the map's per-token error on fresh K&K about 30% larger along BOTH 8B's trace and its own trajectory:
  absolute own KL and TF KL rise together, and the hazard rises slightly (both within the seed floor above). The ratio
  stays ≈ 1.0, so it creates no amplification. **Generator novelty does not cause amplification on K&K.**
* **Scope (corrected after critic round 2, `scratchpads/1017_critic_round2.md` §0):**
  - K&K never amplified: the parent reads 1.00 on 6–8-person K&K even at the 8k cap. The child keeps FLD / OpenThoughts,
    which are close neighbours of K&K's regime.
  - So LOGO-KK does **not** test the claim that matters: that ZebraLogic amplifies because **no grid / multi-attribute
    constraint-table regime is in stage 2 at all**.
  - That claim still has positive evidence. With an in-domain base alone (M3a, F .10), drift is 3.40×. With in-domain
    stage-2 supervision of only ≤ 1k tokens per answer (the task map), drift is 1.07×.
  - Within ZebraLogic, drift scales with puzzle size (§10.14 (c)).
* **Consequence:** dropped = adding more generators of regimes stage 2 already covers (critic option (c) as stated).
  Untested = grid-regime coverage, which is the last generic lever with a mechanistic route: arm `sup1k+ctab`, §10.16.
  The K&K-depth follow-up is not run, since K&K reads 1.0 at 6–8 people.

### 10.16 Last generic attempt: `sup1k+ctab` (constraint-table family; EVAL-INFORMED) — pre-registered 2026-10-17 02:45 UTC, before any build output or readout

Adopted by main from critic round 2 (`scratchpads/1017_critic_round2.md` §2). **Label everywhere: "eval-informed:
constraint-table family added after the ZebraLogic loss".** It is reported in its own column / row and never folded into
the blind-generic claim (G2n8 / sup1k stay the canonical blind-generic maps). Run ONCE: no dose sweep, no re-tuning on
ZebraLogic afterwards.

**Arm.**
- Parent: G2n8-sup1k (`rc-8660e1807241`).
- One knob: **a sixth stage-2 family, "constraint tables", 276 rows** (one equal stratum; 20 held out), from a NEW
  generator written for this.
- Everything else is reused bitwise: the 1,380 existing rows, their cached 8B turns cut to 1k, the base, rank, lr, early
  stop, seed 0.
- Only 276 new 8B turns (thinking on, cap 1,024, the fit's own sampler).
- Declared couplings: +20% rows (n 1,536 + 120); the puzzle-like share of thinking-on rows rises from 1/5 to 1/3.

**Non-matching constraints (strict):**
- scheduling / roster / assignment framing with time-ordering constraints;
- NO houses / neighbours / left-right positions;
- no value from ZebraLogic's attribute vocabularies (checked against the test set's vocabularies; overlaps dropped);
- free-text answer, not ZebraLogic's JSON / grid answer format or question template;
- solver-checked unique solutions;
- the existing strict ZebraLogic 13-gram filter.

The generator and the per-rule drop counts are documented below when built.

**Readouts** (paired vs sup1k, puzzle-clustered bootstrap, seed gap printed next to each difference):
- **Decision:** ZebraLogic **fresh 274** accuracy (items 200–473), child − sup1k. The 200 set was used for screening and
  is information only.
- **Mechanism:** ZebraLogic-50 at 8k (§10.14 method): late 1–8k **absolute own KL** and **hazard per 1k**. Ratio and TF F
  are information.
- **No harm** (thresholds declared up front):
  - long-val TF KL within **+.004** of sup1k, reported by thinking mode (adding thinking-on rows is expected to worsen
    long-val mechanically; mix effects seen so far: sup1k −.0034, nokk −.0023);
  - DevEval-100 TF F within **+.005** of sup1k.

**Rule:**
- **Supported:** fresh-274 Δ ≥ **+.09**, CI excludes 0, AND hazard or absolute own KL lower than sup1k's beyond the seed
  gap (CI excluding 0). Then the 18-eval suite is run, and a win over 1.7B on ZebraLogic is claimed only if child − 1.7B
  on fresh 274 has a CI excluding 0.
- **Refuted:** fresh Δ CI includes 0 with point < **+.05**, AND drift inside the seed gap. Then grid-regime coverage at a
  generic share does not transfer under the generic base: ZebraLogic-type long grid reasoning needs a task-specific map,
  and generic ZebraLogic work stops.
- **Otherwise: partial.** Reported, no escalation, and the conclusion is still "not reached by a generic map at this
  budget".
- Ties are ties.
- **Seed gap:** the sup1k seed-1 refit (`rc-57434da8c427`, queued on GPU1) gives sup1k's own spread on long-val / TF F /
  ZebraLogic-50 drift.

**Built (ctab_builder, 2026-10-17 03:00 UTC; the pre-registration above is unchanged):**
- **Generator** `kvt/ctab_gen.py` (tests `tests/kvt/test_ctab_gen.py`, incl. an independent brute-force uniqueness check).
  - Framing: a workshop week. n people each run one session, each with a different day (Monday onward), room, topic
    and, for k = 4, role.
  - Clue types: direct facts, negations, cross-attribute links, time order (earlier in the week / the day after / not on
    consecutive days / exactly one day apart / first or last session). No houses, streets, neighbours or left / right
    (regex-enforced).
  - Sizes fixed in advance: n ∈ {3, 4, 5} × k ∈ {3, 4}, 46 puzzles per cell. Clues 4–17 (mean 9.3).
  - An exhaustive solver keeps a clue set only if it has exactly one solution; redundant clues are removed one at a time
    with a re-check.
  - Seeded per puzzle from sha256("ctab-v1:{n}x{k}:{idx}"). It never uses zebra_synth / ZebraLogic / LogiQA2 /
    GSM-Infinite.
  - Prompt: "Work out each participant's …" + v1's "Solve the problem step by step." (free-text answer).
- **Filters:**
  - pools of 40 names / 12 rooms / 12 topics / 8 roles vs all 143 ZebraLogic attribute values (whole value or any word):
    0 dropped (the pools were chosen to avoid them);
  - strict ZebraLogic 13-gram rule, GRID regex, banned-word check: 0 dropped;
  - longest prompt 407 tokens.
- **Corpus** `generic-selfstudy-ctab` v1 (sha e58ad8de): 1,656 rows; every v1 row keeps its side; 20 ctab rows held out.
- **Config** `rc-1420c04e3643` (passes/doc 3.3 vs 4.0 at the same 640-step cap; early stop governs).
- **Store:** 276 new 8B turns (all hit the 1,019 cap, like sup1k's puzzle rows). 1,380 turns are bitwise sup1k's; the fit
  triggers no generation.
- Queued on GPU0 (`/root/r4/ctab_pipeline.sh`), ETA ~05:20 UTC.

**`sup1k+ctab` RESULT (2026-10-17 04:35 UTC; rule of §10.16, applied as written).**
- Fit: early stop at 160, best held-out .0953 @140, on its own 120 held-out rows (not comparable).
- Label: **eval-informed, constraint-table family added after the ZebraLogic loss.**

| readout | sup1k | **sup1k+ctab** | ctab − sup1k (paired) | seed gap (sup1k s1 − s0, §10.18) |
|---|---|---|---|---|
| **ZebraLogic fresh 274 (decision)** | .540 | .558 | **+.018 [−.033, +.066]** | — |
| ZebraLogic 200 (screening set, information) | .500 | .560 | +.060 [−.005, +.125] | — |
| ctab − 1.7B, fresh 274 | — | — | −.051 [−.109, +.007] | — |
| ZebraLogic-50 late 1–8k **absolute own KL** | .0280 | .0284 | +.0004 [−.0064, +.0075] | −.0000 [−.0049, +.0052] |
| ZebraLogic-50 late 1–8k **hazard /1k** | 1.18 | 1.41 | +.23 [−.26, +.76] | +.00 [−.34, +.40] |
| ratio / TF F ZebraLogic-50 (information) | 2.00 / .139 | 2.06 / .138 | +.06 / −.001 | +.02 / −.001 |
| no harm: long-val TF KL (≤ +.004) | .0936 | .0947 | +.0011 ± .0006 (thinking on .0158 vs .0159, off .1473 vs .1454): **passes** | +.0016 |
| no harm: DevEval-100 TF F (≤ +.005) | .141 | .144 | +.003: **passes** | −.004 |

* **Verdict: REFUTED.** The fresh-274 Δ CI includes 0 with point +.018 < +.05, and drift is not lower: absolute own KL
  +.0004, hazard +.23, both inside the seed spread.
* A sixth stage-2 family of 8B's own reasoning over constraint tables (scheduling / ordering, solver-unique, 1/6 share)
  does not transfer to ZebraLogic under the generic base. The per-token read (TF F .138) and the own-trajectory drift
  are unchanged.
* Per the pre-registration: **ZebraLogic-type long grid reasoning needs a task-specific map (in-domain base + stage 2),
  and generic ZebraLogic work stops.** The 18-eval suite is not run for this arm.

### 10.17 H2 (sup1k-think) verdict, retargeted rule of §10.13 (4)

Arm `rc-a01eac11d7e6`: sup1k with thinking ON for the 828 code / meetings / web rows. New 8B turns for those rows only
(1k cap); the other 552 turns are bitwise sup1k's. Fit early-stopped; done 02:09.

| readout | sup1k | **H2** | H2 − sup1k (paired) | H2 − G2n8 |
|---|---|---|---|---|
| long-val TF KL (no-harm gate) | .0936 | .0945 | +.0009 ± .0008 (1.2 SE: **eligible**) | −.0025 ± .0009 |
| long-val thinking on / off | .0159 / .1454 | .0146 / .1477 | better on thinking-on rows, worse on thinking-off rows | — |
| **LongHealth-think 200** (10 patients) | .785 | .815 | **+.030 [−.025, +.095]** | −.005 [−.060, +.055] |
| **BAMBOO-think 84** (22 papers) | .869 | .869 | **+.000 [−.033, +.036]** | +.036 [+.000, +.079] |
| **QuALITY-think 500** (50 articles) | .708 | .710 | **+.002 [−.032, +.036]** | +.018 [−.016, +.052] |
| TF F ZebraLogic-50 / DevEval-100 | .139 / .141 | .127 / .139 | −.012 / −.002 | — |
| ZebraLogic-50 late 1–8k own KL / hazard | .0280 / 1.18 | .0292 / 1.22 | +.0013 [−.0038, +.0057] / +.04 [−.34, +.42] | — |
| generic drift, late 1–8k ratio | — | 1.30 ± .13 | (G2n8 1.32, G2n8 s1 1.16) | — |
| ZebraLogic first-50 accuracy (information) | .50 | .58 | +.08 (seed gap .06) | — |

* **Verdict: H2 does not help.** No target eval moves beyond its CI; all three are ties with sup1k. Long-val passes the
  no-harm gate. ZebraLogic drift is unchanged (it is information only, and its contexts are short anyway).
* Training long reasoning over long mapped contexts improves the teacher-forced fit of thinking-on tokens (long-val
  thinking-on .0146 vs .0159; ZebraLogic TF F .127 vs .139). That gain does not reach accuracy on long-context
  reasoning evals, where the generic map already ties or beats 1.7B.
* Not adopted. It stays eligible on long-val, but by §10.6 it would replace sup1k only by a lower generic drift, and
  1.30 ± .13 is within the seed spread.

**Side check (critic round 2; zero training; `tools/round5_tokclass.py`, `/root/r4/round5_tokclass.txt`): where do the
hazard events fall on ZebraLogic own trajectories?** Per token class, on the 8k ZebraLogic-50 trajectories, as
enrichment = share of events / share of tokens:

| map | value tokens (13.6% of tokens) | position (11%) | clue refs "clue N" (4%) | other (71%) |
|---|---|---|---|---|
| G2n8: all events / FIRST event / late 1k+ events | 1.27× / 0.60× / 1.24× | 0.22× / 0.00× / 0.17× | **5.33× / 1.10× / 8.17×** | 0.85× / 1.23× / 0.74× |
| sup1k | 1.94× / 0.59× / 2.06× | 0.28× / 0.75× / 0.15× | **4.15× / 0.94× / 6.74×** | 0.74× / 1.12× / 0.60× |
| G4n16s65 | 1.82× / 0.72× / 1.92× | 0.09× / 0.18× / 0.13× | **4.72× / 2.15× / 7.33×** | 0.79× / 1.13× / 0.64× |

* The critic's binding prediction (first hazard events ≥ 2× on value / position tokens) is **not supported**. The first
  event per trajectory falls on ordinary "other" tokens (~1.1–1.2×), and position tokens are depleted.
* **Late** events concentrate on clue references (6.7–8.2×) and, less, on attribute values (1.2–2.1×). So once a
  trajectory has diverged, its least-native choices are which clue to cite or re-check next and which value to bind.
  That fits the "re-reading clues" pattern in the late, rambling part of failing traces, but as a consequence of the
  divergence, not its trigger.
* Caveats: there is no native-trajectory baseline for class rates (a clue-number choice may simply be a high-entropy
  decision for 8B as well). K&K has no stored tokens, so there is no cross-task comparison.

### 10.18 Seed spread of G2n8-sup1k (seed 1, `rc-57434da8c427`: same recipe, same stored 1k turns, fit seed 0 → 1)

Early stop at 160, best held-out .1045 @140 (seed 0: 205, .1037 @185).

| readout | sup1k s0 | sup1k s1 | s1 − s0 (seed gap) | G2n8 s0 / s1 |
|---|---|---|---|---|
| **long-val TF KL** | .0936 | .0951 | +.0016 ± .0006 | .0970 / .0976 |
| sup1k − G2n8 on long-val, same seed | −.0034 ± .0009 (3.8 SE) | **−.0025 ± .0006 (4.1 SE)** | — | — |
| TF F ZebraLogic-50 / DevEval-100 | .139 / .141 | .138 / .137 | ≤ .004 | .141 / .139, .145 / .138 |
| ZebraLogic-50 late 1–8k own KL / hazard per 1k | .0280 / 1.18 | .0279 / 1.18 | −.0000 [−.0049, +.0052] / +.00 [−.34, +.40] | .0287 / 1.50, .0302 / 1.34 |
| ZebraLogic 8k own/TF ratio 1–2k / 4–8k | 2.04 / 2.21 | 1.81 / 2.48 | — | 2.20 / 2.60 |
| ZebraLogic first-50 accuracy | .50 | .56 | +.06 | .48 / .54 |

* **The long-val advantage of the 1k cap reproduces across fit seeds.** It is −.0034 at seed 0 and −.0025 at seed 1
  (each vs G2n8 at the same seed), i.e. about −.003 on average, ~2× sup1k's own seed gap and 5× G2n8's.
* Everything else (TF F, ZebraLogic drift, accuracy) is within seed noise of G2n8.
* sup1k's seed gap on ZebraLogic drift is essentially zero (hazard +.00 [−.34, +.40]). It is the seed gap for the ctab
  mechanism readout (§10.16).
* **Generic drift (§10.6 secondary), late 1–8k own/TF ratio:**
  - sup1k s0 1.22 ± .07, s1 1.20 ± .12;
  - G2n8 s0 1.32 ± .13, s1 1.16 ± .08;
  - H2 1.30 ± .13.

  All within the seed spread.
* **Selection by the pre-registered generic rule (§10.6):**
  - Eligible on long-val (within 2 paired SE of the best): sup1k (best) and H2 (+1.2 SE).
  - G2n8 is +3.8 SE (not eligible), LOGO-KK +2.75 SE, q38 +7.6 SE.
  - Between sup1k and H2 the secondary metric (generic drift; H2 1.30 ± .13) cannot separate (seed spread ~.16), and H2
    ties sup1k on every eval it ran. **The simpler / cheaper sup1k is selected.**
