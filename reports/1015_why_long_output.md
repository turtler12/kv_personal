# 1015 — Why do generic KV maps fail on long outputs? (1.7B → 8B, KVLingo)

Status 2026-10-16 ~00:05 UTC: **preliminary**. Teacher-forced, attention, K/V, query-swap and on-policy analyses are
done (numbers below, from `/root/why_long/tables.md` on the pod, built by `tools/why_long_output.py`). Still running:
re-anchoring (the causal test) and a stage-1-base (ridge only) arm. Sections marked *pending* will be filled in.

## 1. The question

Generic maps (trained on FineWeb / generic chat) tie or beat 1.7B on short outputs (one answer letter), but are far
below 1.7B on long outputs, where task-specific maps work:

| | ZebraLogic (reasoning) | DevEval (code) | QMSum (summary) |
|---|---|---|---|
| 1.7B / 8B | .595 / .79 | .274 / .380 | .322 / .395 |
| best generic | .395 | .224 | .312 |
| task KVLingo | .79 | .306 | .344 |

Generic ZebraLogic failures are ~60% out-of-budget rambling, almost never wrong answers. Only the CONTEXT cache is
mapped; tokens 8B generates get 8B's own native K/V, so errors cannot accumulate inside the cache — any long-output
damage comes from 8B misreading the mapped context and/or the generated text drifting.

Hypotheses:
- **H1 compounding:** small, roughly uniform per-token error; long outputs fail because errors accumulate over length.
- **H2 recall:** error concentrated on tokens that must look up exact context details (copies of context n-grams).
- **H3 query mismatch:** the map is accurate under the attention queries it was trained with (web-text continuation)
  but not under the queries 8B issues while reasoning / coding / summarizing; task maps fix that.

## 2. Experiments

Maps: old generic KVLingo (rc-a11b3dc31fd7), best new generic (reasoning chat, whole response, rc-3ba4e6d11ff0), FineWeb
1k/1k (rc-ba298e701117), the per-bench task KVLingo map. References: **1.7B native** (a different model's own
predictions — self-consistent, scores .595 on ZebraLogic), **8B question-only** (context removed: "context
unreadable" floor), **8B split** (8B prefills the context itself through the same code path: numerical floor ≈ 0).
CIs: 95% cluster bootstrap over items / documents / meetings, never tokens.

1. **Teacher-forced on 8B's own outputs** (50 items per bench, first ≤ 2,048 response tokens): per token
   KL(native 8B ‖ arm), top-1 agreement, by position; context-copy tokens (complete a 4-gram present in the context and
   not earlier in the output) vs self-copy vs other, compared within position × native-entropy cells.
2. **Attention / K-V** (sampled layers): context attention mass, JS divergence of the attention over context
   positions, top-8 attended-position overlap, attention-output error; plus query-independent K / V reconstruction
   error on the context tokens (all 36 layers).
3. **H3 query swap:** same contexts, two query sets — 8B's plain-text continuation of the raw context ("web" queries,
   the generic training regime) vs 8B's actual response queries — attention error ratio response ÷ web, generic vs
   task map.
4. **On-policy:** each arm's OWN eval trajectories (all 200 ZebraLogic, 500 DevEval, 274 QMSum, 200 QuALITY-think),
   teacher-forced through native 8B: rate of tokens native 8B finds very unlikely (p < .01), **divergence onset** =
   the first such token, and its class (context-copy / self-copy / other) vs base rates.
5. **Re-anchoring (causal, *pending*):** take a generic trajectory up to its onset, swap in 8B's native cache, continue;
   does 8B recover and solve the item?

## 3. Results so far

### 3.1 Teacher-forced disagreement with native 8B (token-mean KL; lower = closer to 8B)

| bench | tokens / item | old generic | reasoning chat | FineWeb 1k | task map | 1.7B native | 8B q-only |
|---|---|---|---|---|---|---|---|
| QuALITY reasoning OFF (1 answer token) | 1 | 0.615 | 0.750 | 0.598 | 0.386 | 2.587 | 1.518 |
| ZebraLogic | 2,048 | 0.100 | 0.058 | 0.085 | **0.012** | 0.220 | 0.265 |
| QuALITY reasoning on | 852 | 0.320 | 0.264 | 0.306 | 0.175 | 0.866 | 0.713 |
| DevEval | 449 | 0.131 | 0.098 | 0.129 | **0.047** | 0.457 | 0.303 |
| QMSum | 82 | 1.055 | 0.875 | 1.047 | 0.558 | 1.686 | 2.627 |

(All CIs ±10–15% relative; full tables on the pod.) Generic maps are much closer to 8B than 1.7B or q-only are,
on every bench; the task map is 5–8× closer than generic on ZebraLogic / DevEval, ~2× on QuALITY / QMSum.

**By position (ZebraLogic, KL):** the error is FRONT-LOADED, not growing with length:

| position in response | 0–64 | 64–256 | 256–1024 | 1024–2048 |
|---|---|---|---|---|
| old generic | 0.199 | **0.367** | 0.095 | 0.047 |
| reasoning chat | 0.128 | 0.200 | 0.058 | 0.027 |
| task map | 0.011 | 0.018 | 0.017 | 0.008 |
| 8B q-only | 1.430 | 1.331 | 0.160 | 0.070 |

The q-only row shows the first ~256 tokens are where the response depends most on the context (restating clues);
that is exactly where generic maps err most. QuALITY-think shows the same shape.

### 3.2 Copy tokens (exact lookups from the context)

Stratified ratio = KL on context-copy tokens ÷ KL on other tokens, within position × entropy cells (1 = no excess).

| bench | context-copy share of tokens | old generic ratio | reasoning chat | task map | KL mass on copy tokens (generic) |
|---|---|---|---|---|---|
| ZebraLogic | 2.9% | 0.65 | 0.49 | 1.47 (n.s.) | 5% |
| QuALITY-think | 3.6% | 1.23 (n.s.) | 0.94 | 0.80 | 4% |
| **DevEval** | 2.8% | **4.98** | **5.08** | 3.87 | **14%** |
| QMSum | 2.3% | 0.74 | 0.59 | 0.58 | 1% |

Copy tokens carry excess error only on **DevEval** (copying identifiers / names from the file context: ~5× the KL of
other tokens; 14% of all KL on 2.8% of tokens). On ZebraLogic, QuALITY and QMSum they do not.

### 3.3 Attention and K/V reconstruction

| bench | arm | context attn mass (native → mapped) | JS over context | top-8 overlap | attn-output rel. error | K rel. err / cos | **V rel. err / cos** |
|---|---|---|---|---|---|---|---|
| ZebraLogic | old generic | .426 → .387 | .041 | .53 | .35 | .39 / .91 | **.72 / .66** |
| ZebraLogic | task map | .426 → .418 | .008 | .80 | .13 | .17 / .98 | **.28 / .95** |
| DevEval | old generic | .493 → .461 | .066 | .41 | .41 | .47 / .88 | **.85 / .51** |
| DevEval | task map | .493 → .468 | .051 | .52 | .42 | .37 / .92 | .67 / .72 |
| QMSum | old generic | .631 → .607 | .115 | .35 | .51 | .38 / .92 | .70 / .68 |
| QMSum | task map | .631 → .625 | .117 | .37 | .61 | .30 / .95 | .56 / .81 |

The clearest mechanism signal: generic maps reconstruct the **values** poorly on every task's context (V cosine
≈ .51–.70; keys are much better, cos ≈ .88–.92). The ZebraLogic task map nearly fixes V (cos .95) and keys (.98),
and its attention matches native (JS .008, top-8 overlap .80 vs .53). Generic maps also put slightly less attention
on the context.

### 3.4 H3 query swap

Attention-output error under response queries ÷ under web-continuation queries (same contexts):

| bench | old generic | reasoning chat | FineWeb 1k | task map |
|---|---|---|---|---|
| ZebraLogic | 0.62 | 0.58 | 0.61 | 0.52 |
| QuALITY-think | 0.82 | 0.75 | 0.81 | 0.80 |
| DevEval | 0.76 | 0.71 | 0.75 | 0.79 |
| QMSum | 0.94 | 0.95 | 0.95 | 0.95 |

All ratios < 1, and generic ≈ task: generic maps are NOT worse under reasoning / code / summary queries than under
web queries. **H3 is not supported.**

### 3.5 On-policy: each arm's own trajectories

| bench | arm | traj. | accuracy | p<.01 events per 1k tokens | trajectories with an onset / median onset position | onset = context-copy (base rate) |
|---|---|---|---|---|---|---|
| ZebraLogic | 8B native | 200 | .79 | 0.0 | 0% | — |
| ZebraLogic | old generic | 200 | .185 | 5.6 | **100% / token 32** | 14% (2%) |
| ZebraLogic | reasoning chat | 200 | .395 | 3.7 | 100% / 36 | 17% (2%) |
| ZebraLogic | task map | 200 | .79 | 0.2 | 49% / 285 | 12% (1%) |
| DevEval | old generic | 500 | .218 | 8.3 | 86% / 102 | 16% (2%) |
| DevEval | task map | 500 | .306 | 3.7 | 59% / 178 | 16% (3%) |
| QMSum | old generic | 274 | .272 | 100 | 100% / 9 | 3% (2%) |
| QuALITY-think | old generic | 200 | .64 | 17 | 100% / 41 | 3% (2%) |

Event rate by position (ZebraLogic, old generic, per 1k tokens): 22 (0–64), 44 (64–256), 13 (256–1k), 6 (1–2k),
4 (2–4k), 2 (4–8k) — again front-loaded, falling with length.

## 4. Preliminary reading

> **⚠ CORRECTIONS (baseline review, 2026-10-16; plan: `scratchpads/1015_why_baselines_plan.md`).** Several readings
> below do NOT survive proper baselines and are being re-done:
> 1. "Front-loaded": generic KL ÷ question-only KL by position (fraction of the context information lost) RISES with
>    position on ZebraLogic (0.14 / 0.28 / 0.59 / 0.67 for 0–64 / 64–256 / 256–1k / 1–2k), and on DevEval / QMSum.
>    The raw KL is high early only because early tokens depend most on the context. **Retracted.**
> 2. The DevEval copy-token excess is context-dependence, not a recall-specific failure: normalized by question-only
>    KL, copy and other tokens lose similar fractions (0.39 vs 0.44). Onsets classed by "8B's next token is a lookup"
>    are not enriched (0.17 vs 0.21). **The H2 evidence is withdrawn pending the normalized analysis.**
> 3. "Onset at token ~32 in 100% of generic trajectories" has no reference: 8B's own sampler essentially never emits
>    p < .01 tokens, so any imperfect map shows early onsets by construction (the task map: onsets in 49%, still .73
>    correct on those). Needs a calibrated divergence definition.
> 4. ZebraLogic on-policy CIs are invalid (cluster key collapsed 200 puzzles into 4 clusters; fix: cluster by puzzle).
> 5. H3: the < 1 ratios are mostly a context-attention-mass effect; generic ÷ task ratio = 1.19 on ZebraLogic
>    (≈ 15% of the generic–task gap) — **H3 partly supported on ZebraLogic**, ≈ 1 elsewhere.
> 6. K/V reconstruction cannot explain differences AMONG the generic maps (same stage-1 base, same K/V errors,
>    accuracy .185 / .395 / .35); the value-vs-key claim needs floors and the causal swap.
> 7. "The task map fixes VALUES specifically" is a cosine artifact. In relative error the task map reduces K and V
>    error by about the same fraction: ZebraLogic K .39 → .17 (−56%), V .72 → .28 (−62%); DevEval −22% / −21%;
>    QMSum −21% / −20%; QuALITY −8% / −6%. Supported: V error ≈ 2× K error for EVERY map (values are harder to map),
>    and the task map's K+V gain tracks its accuracy gain per bench. **The V-specific claim is retracted.**
> New controls being run: a trained **null map** (cross-document shuffled pairs, same pipeline: the no-information
> floor for every metric), a matched-error task map (partially shuffled training), K/V floors and centered metrics,
> teacher-forced K/V swaps, matched-noise K vs V perturbations, calibrated onsets.

- **Not H1 (compounding).** The per-token error is not uniform and does not grow with length; it is largest in the
  first ~256 response tokens, where 8B first reads / restates the context, and falls afterwards. Every generic
  ZebraLogic trajectory leaves 8B's distribution within the first ~35 tokens.
- **Not H3 (query mismatch).** Generic maps are no worse under reasoning / code / summary queries than under the
  web-text queries they were trained with.
- **H2 (recall) only partly.** Divergence onsets are enriched for context-copy tokens (~7× their base rate on
  ZebraLogic and DevEval), and on DevEval copy tokens carry 5× the error — but most onsets (~80%) are other tokens.
- **The strongest signal is the context content itself:** generic maps carry the keys reasonably but the **values**
  poorly (V cosine ≈ .5–.7 on task contexts), so 8B attends to roughly the right places but reads blurred content. This
  shows up early, when the response engages with the context most, and pushes the trajectory off course at once.
  A task map, trained on that kind of context, fixes the values (ZebraLogic V cosine .66 → .95) and the attention.
- **Why short outputs survive:** a one-token answer only needs the gist; generic maps are far closer to 8B than 1.7B
  is there (KL 0.6 vs 2.6). A long output must restate and use exact context content in its first few hundred tokens,
  and a blurred value vector is enough to start a different, rambling trajectory.
- Implication (if the re-anchoring test confirms it): a generic map needs better **value** fidelity on non-web
  content, not more length or capacity in the same form, e.g. value-focused objectives or a richer map family.

## 5. Pending

- Re-anchoring (does swapping in the native cache at the onset rescue the item?) — ZebraLogic, 2–3 maps.
- Stage-1-base (ridge only, no distillation) arm on 4 benches: how much of the generic error the distillation fixes.
- Final verdict and plots `plots/1015_why_*.png` (agent will update this file in place).
