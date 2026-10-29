# Improving the Qwen3.8 / Gemma-4 maps on reason4, guided by "why GLM works"

2026-10-29, branch `improve`. One H200 (h200p), six rounds, about 10.6 GPU hours. Each round changed one knob. Full
per-round detail (held-fixed lists, deviations, artifacts) is in `reports/1029_improve_maps_log.md`.

Protocol: reason4 (thinking on, budget_first 16384, no retry, seed 0, loop stop) on screen-20 subsets: 60 items, 20
per bucket, nested in the existing n=150 rows. CIs are paired 95% bootstrap over items (10,000 resamples). `*` marks
a CI that excludes 0; n.s. = tie.

Engines (protocol caveat): all Qwen arms run on the HF continuous-v1 engine, except the receiver native and
no-context rows, which come from OpenRouter. The source native samples with the Qwen3.5 card's `presence_penalty`
1.5; the mapped arms use none. On Gemma, the reused map, receiver native and no-context rows were decoded on vLLM
(`vllm-0.32.0`, sharing the HF key). The source native and the R6 oracle arms ran on HF. So natg - map and
natg - receiver cross engines. No same-engine (HF) canonical-map baseline was run on the 60 docmath items.

"cap %" in the log's tables counts rows with `finish = length`. That includes loop stops, which also end as
`length`, so it is not the share of rows that reach 16,384 tokens. Rows actually at 16,384 on the 60 gsminf items:
s1 35%, natkv 38%, attnnu8 83%, natk 72%, natv 50%, attnh 50%, canonical s2 55%, source 37%, receiver 7%.

## Summary

1. **No deployable map improved.** Two stage-1 changes to Qwen's attention slots were evaluated (R2, R5). Both leave
   gsminf at 0/60, the same as the stage-1 baseline. R4 stopped at its gate and has no eval. Nothing is ready for
   stage 2 or full reason4.
2. **Both failing pairs fail in their long-range attention layers.** The diagnostic oracles show this:
   * Qwen: native k+v in the 16 attention layers takes gsminf from .000 to .617, which ties the source (R1). Native k
     alone or v alone does nothing (R3), so the error is coupled.
   * Gemma: native k_g in the 10 global layers takes docmath from .117 to .450, which ties the receiver (R6). Partial
     data does not point at the sliding layers. Caveat: the map rows are vLLM and natg is HF (see Engines above).
   * Caveat for both: the native slots come from the receiver's own residual stream, which runs on native
     DeltaNet / sliding layers. The oracles show where a fix pays off, not that the error starts in those slots
     alone.
3. **For Qwen, no stage-1 change to the attention slots tried here moved gsminf.**
   * Wider source band (R2): train k NRMSE .448; no held-out number.
   * Source h as input (R5): held-out k .434, vs s1's .458.
   * Both score 0/60.
   * The softmax-aware objective (R4) made held-out k worse in L2 (.570). It cut attention-output loss by only 15.5%
     and was not evaluated.
   * Smoke KL fell for attnnu8 and aout (.39/.45 -> .32/.35 and .31/.30). attnh was mixed (.491/.338: worse on the
     8k item). None of these KL changes moved the eval.

## Rounds

| round | pair, eval | knob (one) | result on 60 items | verdict |
|---|---|---|---|---|
| R1 | Qwen, gsminf | oracle: native attention k+v in s1 map (`+natkv`) | natkv .617 vs s1 .000: **+.617 [+.483, +.733]\***; natkv - source +.017 [-.117, +.150] | attention layers carry the loss |
| R2 | Qwen, gsminf | stage 1: attention k/v read all 8 source attention layers (`nu_slot` 8) | .000 vs .000: +.000 [+.000, +.000] | tie |
| R3 | Qwen, gsminf | oracle: native k only / native v only | natk .017, natv .000; vs s1 +.017 [+.000, +.050] / +.000; vs natkv -.600\* / -.617\* | joint: neither slot alone |
| R4 | Qwen, gate only | stage 1: attention-output objective for k/v (Adam from ridge, receiver queries) | held-out attention-output loss -15.5% (bar 20%); no eval | NO-GO at gate |
| R5 | Qwen, gsminf | stage 1: attention k/v regressed on source h instead of source k/v | .000 vs .000: +.000 [+.000, +.000] | tie |
| R6 | Gemma, docmath | oracle: native global k_g (= K and V, k_eq_v) in canonical map (`natg`) | natg .450 vs map .117: **+.333 [+.217, +.450]\***; natg - receiver +.000 [-.083, +.083]; natg - source +.083 [-.033, +.200]; map rows vLLM, natg HF | global layers carry the loss |

Reference rows on the same items:
* Qwen gsminf: source .600, receiver .900, no-context .000, canonical s2 .167. s1 - s2 = -.167 [-.267, -.083]\*.
* Gemma docmath: source .367, receiver .450, no-context .050. Map - source = -.250 [-.367, -.133]\*.

Supporting diagnostics:
* **Qwen fit, held-out k / v NRMSE.** s1 .458 / .416; aout (R4) .570 / .431; attnh (R5) .434 / .397. On train,
  attnnu8 (R2) was .448 / .412.
* **Qwen smoke KL** vs receiver prefill (8k item / 59k item):

  | s1 | attnnu8 | aout | attnh | natkv (oracle) | bf16 floor |
  |---|---|---|---|---|---|
  | .391 / .448 | .320 / .345 | .310 / .301 | .491 / .338 | .127 / .058 | .0017 / .0011 |

* **Qwen row behaviour.**
  * s1: 35% of rows reach the 16k cap and 48% are cut by the loop stop, so 83% are cut either way.
  * natkv: 38% reach the cap, 0% loop, and the rows that finish score 1.00.
  * natkv therefore removes the loops but not the capping (35% -> 38%).
  * The non-oracle maps recite invented problem sentences, and the few rows that finish answer "not mentioned / 0".
* **Swap probes** (lowrank session, teacher-forced, canonical s2 map). Held-out rows KL: mapped .081, native attention
  .012, native DeltaNet .083, native gates a/b .082. On 8 long docs (8-16k tokens), native DeltaNet and native
  attention both help.
* **Gemma.** Next-token smoke KL barely moves with native k_g (2.18 -> 2.36 and 2.82 -> 1.90), yet docmath fully
  recovers, so next-token KL is a poor proxy here. The natsw arm (native sliding k/v) was stopped at 36/60 rows. On
  those 36 items: natsw - map +.083 [+.000, +.194] (n.s.), natg - natsw +.250 [+.083, +.417]\*.

## What this says about GLM vs the others

* GLM's distinctive measured trait is its key-side fit: held-out NRMSE .155-.175, against .44-.62 for the others.
  It has the same MLA geometry on both sides and DSA top-k addressing in the receiver.
* The oracles locate the Qwen and Gemma failures exactly where GLM is strong: the layers that do long-range retrieval
  (Qwen's 16 attention layers, Gemma's 10 global layers). Replacing those layers' cache with native rows recovers
  source level (Qwen) or receiver level (Gemma).
* The R2-R5 results suggest why GLM's fit is good and Qwen's is not. With matching cache geometry, a linear map from
  the source cache can reproduce the receiver's addressing. For Qwen, no linear stage-1 view of the source (attention
  k/v of 2 or 8 layers, or the h residual) gets k below about .43 NRMSE, and the attention-output objective gains
  only 15%. This is still correlational for GLM, since no GLM ablation was run.
* Expansion is not the explanation for Qwen. Its map is already low rank, and the attention slots are only 6% of the
  values.
* Gemma differs from Qwen in one respect: native globals reach receiver level (.450). The natg - source difference
  is n.s., though (+.083 [-.033, +.200]). So the data do not show that docmath is free of a source limit.
* The oracle's native k_g also carries receiver-side information. So R6 shows that the k_g slot is where a fix pays
  off, not that a better k_g fit from the source alone can reach .45. That fit currently has NRMSE .62 with K=V tied.

## Best change found and readiness

* No non-oracle map beats its baseline on an eval.
* The only measured non-oracle gain is still the existing canonical stage 2 over stage 1 on Qwen (+.167\*).
* The R4 attention-output map (`sup1k_s1_tok_aout`, run key 22f7ae6ece1ccfa7) has the best non-oracle smoke KL
  (.310 / .301). It failed its own gate and has no gsminf number. Given R2 (KL .320 / .345 at 0/60), KL gains have
  not predicted eval gains.
* Nothing is ready for stage 2 or full reason4.

## Next experiments (each one knob; the user picks)

**Gemma**, where the target is localized and has room:
1. A cheap bracket, forensics T2: mapped K with native V on the global layers, and the reverse, bypassing k_eq_v. It
   needs a small `from_slots` hook.
2. A fit change for k_g only. Options: an untied K/V fit; a key-side or attention-output objective on the 10 global
   layers; a k_g loss weight in stage 2; or more source layers feeding k_g.
3. A generality check: natg on gsminf, where the map scores .04 against source .167.
4. Finish natsw: 24 rows left, about 35 min, resumable.

**Qwen**, stage-1 attention work stopped:
1. Stage 2 variants. Either add an attention-output or KL term on the 16 attention layers, or start stage 2 from
   attnh, whose shared h input could allow a joint K/V code. Compare against canonical s2 on the same 60 items.
2. A DeltaNet x attention interaction oracle: attention k/v computed by the receiver over the mapped DeltaNet cache.
   It tests whether natkv's gain needs native-DeltaNet-conditioned k/v (R1's caveat).
3. Optional, about 1 GPU h: gsminf for the aout map, to see whether its KL gain moves the eval at all.

**Operational, open:**
* Held-out NRMSE stalls on this Qwen pair: CPU-bound masked sdpa next to a resident 40 GB map.
* The runner's geesefs push of 40 GB maps can hang. The workaround is to symlink the map from
  `/root/kvt/improve/localmaps`.

## Hy (Hy-1.8B -> Hy3): analysis only

No runs: Hy3 is 590 GB and does not fit one H200. From the existing reason4 rows (reports/1028_why_glm_map_works.md):

| | gsminf | longreason | zebralogic |
|---|---|---|---|
| map | .000 | .680 | .470 |
| source | .007 | .380 | .675 |
| receiver | .140 | .887 | .990 |

* Hy is GQA -> GQA, all full attention, 5.0x expansion. Held-out k NRMSE is .439, close to Qwen's attention k, and v
  NRMSE is .759.
* Every Hy3 layer is a retrieval layer, so there is no layer-type split to oracle. The Qwen and Gemma results predict
  its loss sits in key and value fidelity across all layers, not in a subset.
* Its row profile shows both failure modes: caps dominate zebralogic (48% of rows at 16,384 tokens) and wrong answers
  dominate LR. Context 8-gram copying is low (.152 vs the receiver's .282), like Gemma's and unlike GLM's or Qwen's.
* Whether the same per-layer-type oracle logic applies there is untested.
