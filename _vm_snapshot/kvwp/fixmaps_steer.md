# >>> 23:15 UTC USER OVERRIDE: NO ARBITRARY THRESHOLD GATES. Ignore REFINED_PLAN.md's numeric gates/kill rules/"pre-registered" cutoffs (≥10%, ≤.25/≥.40, the proxy-only R7 gate, the transfer ≥1/3, STOP thresholds).
- Every arm that improves reconstruction even a bit gets EVALUATED (60 items, the pair's engine) and reported with its paired CI vs its one-knob control and vs canonical. The user decides.
- Small gains count as information. Keep REFINED_PLAN's useful parts: the generic linear refit as the control arm, the transfer table, disjoint replication of Gemma ×1.25, and one knob per comparison.

# >>> 23:10 UTC: ~/kvwp/REFINED_PLAN.md IS THE AUTHORITATIVE PLAN FOR R6 ONWARD (panel synthesis). Read it fully. Key points:
- The shared anchor is the GENERIC LINEAR REFIT, evaluated as an arm on both pairs (Qwen Q1 rlin16g; Gemma G1 ridge refit). Arms are compared against their ONE-KNOB control: MLP vs refit, taps vs refit, refit vs s2.
- New arm Q2: the Qwen band oracle (natkv on L3-31 only, s2 base). ≥ .40 means shallow gains can cross the knee; ≤ .25 means they can't (then R6 targets L35-63, and R7 is cancelled unless deep-band NRMSE moves).
- G0: Gemma ×1.25 replication on DISJOINT docmath items with a fresh canonical arm. Never re-grid τ.
- The transfer table (select-doc vs eval-prompt NRMSE ratios per band) is built before any eval is read.
- Pre-registered decision/kill/STOP rules. WIN = +.10 with CI lower bound > 0 vs the one-knob control, Holm within each pair's ≤4-contrast family. Adoption needs a disjoint-item replication + a LongReason no-harm check + the cost stated.
- n=60 detects only ~.15-.19 effects (paired SE ~.055): it finds knee crossings, not increments. R7 is gated on proxies only.
- Blocker: the conv code must be committed/pushed (origin/fixmaps-conv) before R6 taps.
- Framing fix: the target is each pair's own R2 ladder on full k AND v (e.75 .217 n.s.; e.5 .467), not "GLM-like selection precision". GLM's own map fails gsminf (.093 vs receiver .967).

# THE GOAL (user, 23:00): A BETTER MAP, informed by GLM's success and Qwen's/Gemma's failure.
'Better' = higher eval scores vs the canonical map (same engine), with generic training, cheap to apply and the receiver unchanged. The GLM-vs-Qwen/Gemma contrast is the GUIDE to what to change, not the goal itself.
- GLM's well-mapped part is the SELECTION signal (DSA index keys .155, rope_k .175), even though content is bad (.73), plus DSA's hard top-k (no leaking attention to sinks/noise).
- Target for Qwen/Gemma: mapped full-attention keys that select the right tokens as reliably as GLM's, and attention that stays on the selected context instead of the sinks.
- R5/R6 aim at selection precision; the key gain aims at staying on the context (works for Gemma).
- MISSING: GLM measured in the same geometry-invariant terms (mapped vs native attention overlap / logit correlation / sink mass on its retrieval layers) + the DSA-dense ablation. DECIDED NOT TO RUN (23:05): it is not directly comparable (DSA sparse vs dense attention, MLA geometry, different evals/source strength) and would not change the next steps. The within-pair oracle ladder (R2 blends) is the better target. Optional cheap alternative: centered NRMSE for GLM from its stored fit stats (CPU), only if the user asks.

# CURRENT STATE (22:55 UTC). READ THIS FIRST; it supersedes contradictory notes below.

THE MAIN IDEA:
- One GENERIC map per source→receiver pair. It is TRAINED ONLY on the canonical recipe's generic data: the generic-mix-v4 stage-1 pool docs and the generic-selfstudy-v4 stage-2 prompts.
- It must be cheap to apply, and the receiver runs as normal.
- The gain is always MEASURED on specific evals (60-item screens: Qwen gsminf on the HF fast path, Gemma docmath on vLLM), vs the canonical map on the same engine. Looking at specific evals for diagnostics is fine. Training on eval data is never allowed.
- Central question: why does GLM's map work but not Qwen's/Gemma's?

What we know (details in ~/kvwp/MAP_LESSONS.md):
- The failure sits in the full-attention layers' K/V.
- Halving that error recovers the evals (oracle).
- The map gets the token-specific part of those keys/values wrong. Direction AND magnitude both matter.
- KL can't see this.
- Key gain: Gemma ×1.25 helps (+.20 on docmath); Qwen any gain hurts.

Now: R5 = the nonlinear reconstruction ceiling (an attention-slot MLP trained on K/V MSE), trained on the canonical generic pool docs (200 train / 32 select), then evaluated.
Next: R6 = linear + conv taps (generic data), then R7 = MLP + conv if both help.

# User direction for the fix-maps loop (read every round; may be updated)

2026-10-29 19:25 UTC. The user's words: "maybe it needs like ONE nonlinear layer idk... the map should still be extremely cheap to apply still tho"

Round 1 results: attn_out objectives cut mean attention-output error by 26-41% while the evals did not move (Qwen .067 vs .167, Gemma .100 vs .117).

The leading hypothesis to test next, cheapest first, one knob per round:

1. **Ridge shrinkage -> key norms too small -> attention too flat -> no exact retrieval.**
   - Both receivers apply an RMSNorm to every key (`k_norm`; Gemma also `v_norm`). So native cached keys have a fixed per-head RMS profile (times the norm weight).
   - A linear (ridge) prediction regresses toward the mean, so its keys come out shrunk and their norms vary. That softens attention logits, which raises entropy and blurs retrieval.
   - Mean-error objectives barely see this. Exact retrieval depends on it.
   - The candidate "one nonlinear layer" is free: apply the receiver's own k_norm (per-head RMSNorm with its weight, the same function as in the receiver) to the mapped keys of the full-attention layers. For Qwen that is the 16 attention layers; for Gemma, k_g on the 10 global layers. Put it before RoPE, where the slot is pre-RoPE.
   - Do it at EVAL TIME on the canonical stage-2 map first, with no training: 60 items, same engine as the canonical rows.
   - Before the eval, a 5-minute check on a few long prompts: the per-head norm ratio mapped/native and the attention entropy mapped vs native. This confirms the shrinkage is real.
2. If (1) helps but not fully, train stage 2 with the renorm inside the map (the receiver-side function), so the adapter learns around it.
3. If (1) does nothing, try a small nonlinear adapter on the attention slots only. The existing `stage2.adapter = {kind="mlp", hidden=H, activation="gelu_erf"}` is in kvt/maps/adapters.py; restrict it to the attention / k_g slots if possible and use a moderate H, e.g. 256. It must stay cheap to apply.

Keep the map cheap to apply: no per-layer attention computations inside the map, no large hidden widths.

## 2026-10-29 19:28 UTC update. The user: "make sure no weird norm fuckery ... continue iterating, ure close"

Before anything else in round 3, run a MANDATORY NORM AUDIT on each track and report it in the log:

1. From the code, find exactly where the mapped slot sits for the full-attention layers:
   - pre- or post-k_norm, and pre- or post-RoPE;
   - whether anything (pack_prefix, the vLLM plugin, the Gemma k_eq_v value derivation `v_norm(k_g / k_norm.weight)`) re-normalises, rescales or double-normalises the mapped keys or values;
   - whether the HF and vLLM paths treat this identically.
   Double-applying k_norm, dividing by the norm weight twice, or a missing scale is exactly the bug to rule out.
2. Measure on 2-4 long prompts, mapped (canonical s2) vs native, per full-attention layer and head:
   - key RMS ratio;
   - value RMS ratio;
   - cosine similarity;
   - the attention-logit scale (q·k / sqrt(d)) and the attention entropy at the continuation queries.
   Report the distributions, not just the means.
3. If the mapped/native norm ratio is clearly off (e.g. <0.9 or >1.1), or entropy is clearly higher: run the eval-time renorm fix (step 1 above) next.
   If a code-level norm bug is found: fix it, and re-evaluate the canonical map with the fix. That fix would be a pure bug fix, not a new knob.

## 2026-10-29 19:35 UTC: code-level norm audit DONE (read-only agent). Don't redo the code part; do the GPU measurements.

- **Confirmed bugs: none.**
  - Qwen k slot: post-k_norm (scale 1+w), pre-RoPE. v: raw v_proj, with no v_norm.
  - Gemma k_g: post-k_norm (scale w), pre-RoPE. The derived v = v_norm(k_g / w) is exact.
  - Each norm, RoPE and cast is applied exactly once. HF and vLLM are identical up to the exported rows.
  - Native splice and mapped slots get identical conversions. Stage-1 targets are captured in the injected space.
  - The canonical stage 1 is uncentered, with intercept none and lam ~0 (no ridge shrinkage). This is by design.
- **The real mechanism candidate is regression to the mean**, not ridge λ.
  - E||k̂||² ≈ (1-NRMSE²)E||k||², about 0.89 RMS ratio for Qwen.
  - NRMSE is uncentered, so the shared mean direction of post-norm keys hides a much larger shrink of the TOKEN-SPECIFIC (centered) component. That component is the one that drives retrieval logits.
  - Native head/sink rows and continuation keys keep full scale, so attention on the mapped content is flattened relative to them.
- **What to measure:**
  - the TOTAL RMS ratio;
  - the CENTERED-component RMS ratio: subtract the per-head mean over native tokens from both;
  - cosine of the centered parts;
  - logit scale and entropy.
- **Two cheap nonlinear / rescale fixes. Test whichever the audit supports:**
  - (a) **Per-(token, head) renorm onto the receiver's manifold:** k' = k̂ / rms(k̂ / g), with g = 1+w for Qwen and w for Gemma, and the rms taken over dims with |g| >= floor. Only the scalar uses 1/g, and it is idempotent on native keys.
    - For Gemma the renormed key is simply w ⊙ v_derived.
    - WARNING: an old `--key-renorm` (commit 4400899d, removed in 396fa8b1) divided by near-zero gains and destroyed keys. Do NOT do elementwise division by g.
    - Place it in bridge._kept_mapped / map_chunked, on mapped rows only, before _put_head/_put_native. It then covers HF eval, stage-2 training, NRMSE and vLLM export identically.
  - (b) **Centered variance gain:** k' = μ + γ_head·(k̂ − μ), restoring the token-specific spread. `k_gain = "variance"` (methods/reldepth_ridge.py:244-254, recipe s1_kgain) already does a per-head gain of √(Syy/(Syy−SSE)) clipped to [1, 4]. But it is hard-wired to slot "k": it works for Qwen and RAISES for Gemma (k_g). Generalise it to k_g if Gemma needs it.
    - Note: (a) restores the total norm but scales mean and token parts together. If the mean dominates, (a) barely restores the centered spread, and (b) is the more targeted fix.
- **Suspected (unverified):**
  - S1: Gemma's derived value amplifies non-equivariant stage-2 / low-rank errors by 1/|w_d|. Check the global k_norm weights for small values.
  - S3: there is an unexplained 0.12-0.21 worst-case vLLM-vs-HF native row error (gate commit f949b823).

## 2026-10-29 19:40 UTC. The user: "think about sharpening the attention... is it direction or norm or smth that really matters for retrieval"

ROUND 3 PLAN (both tracks; this replaces 'renorm first'). Decompose the attention-layer key error by eval-time oracle swaps, on the full-attention layers only, starting from the canonical s2 map. Use the native slot from the same prompt.

Arms:
- norm oracle: k' = k̂ · |k| / |k̂| (per token, per head)
- direction oracle: k' = k · |k̂| / |k|
- centered variants of both: apply the swap to the parts after subtracting the per-head native mean μ, then add μ back
- sharpening sweep: k' = τ·k̂ for τ in {1.1, 1.25, 1.5}, on mapped rows only (native head/sink rows unscaled)
- Qwen: also the same norm/direction swaps on V, since R3 showed V matters.
- Gemma: v = v_norm(k_g/w) does not depend on the k_g norm. So the norm oracle changes keys only, while the direction oracle changes keys AND values. Report that split.

STEP A (cheap, no generation; do it first):
- On the 60 eval items (or a 20-item subset if slow), at the continuation/answer-token queries, per layer.
- Metrics:
  - Pearson correlation of mapped vs native logits over positions;
  - top-k overlap of attended positions (k = 8, 32);
  - attention entropy;
  - mass on the native top-8 positions.
- Report each per arm. This also tests whether top-k overlap is a better proxy than KL.

STEP B: generate the eval (60 items, same engine as the canonical rows) only for the 1-2 arms that clearly move top-k overlap / mass toward native.
- If size or sharpening wins: next round is the free fix (safe renorm (a) or centered gain (b) above) on the canonical map, with no training, then built into stage 2.
- If direction wins: next round is more capacity or nonlinearity on the attention slots (MLP adapter on those slots, or richer source features for them).

Keep each executor within ~2.5 h. Prefer the 20-item subset for STEP A if the full set is slow.

## 2026-10-29 19:45 UTC. The user asks what gradient would push retrieval in stage 2, and whether the map needs to be more than linear.

Key insight for planners: KL and attn_out gradients reach a mapped key i through the softmax, scaled by p_i: dL/dlogit_i = p_i·(v_i − o)·dL/do.
- When the map blurs a key so the receiver no longer attends to it (p_i ≈ 0), that key gets almost no gradient. Mean-error objectives therefore can't restore retrieval. This is consistent with R1: attn_out cut its target 26-41% with no eval gain.

Round-4 candidates, chosen by round-3's direction-vs-norm result:
- If NORM/sharpness explains it: the safe renorm (a) or centered gain (b) at eval time with no training, then inside stage 2.
- If DIRECTION explains it, or as the next stage-2 objective in any case:
  - stage 2 + attention-pattern cross-entropy, CE(p_teacher → p_student), on the full-attention layers only. Restrict the target to the teacher's top-k positions per query (k ~ 32) plus a renormalised "rest" bucket. Its gradient is p_student − p_teacher, which does NOT vanish when the student misses a position.
  - The existing term is "attn_map" (_attn_kl) in kvt/train/loss_terms.py, capability ATTENTION_PROBS. Check that the qwen3_5 / gemma4 adapters provide eager probs on the attention layers; add the capability if missing. Note memory: probs are [H, Q, K] at 32k keys; restrict to supervised rows and top-k.
  - The prior attn_map test (Qwen3, all layers, every position, 0.5x weight) cost RULER a little. This one is localised and top-k.
  - Optional pairing: an MLP adapter on the attention slots only (hidden ~256, gelu), cheap to apply.
- Cheap linear alternative (stage 1): attention-mass-weighted ridge, weighting each source token by the native attention it receives. Note that reweighting the OUTPUT metric of an unconstrained linear map changes nothing (OLS is optimal under any quadratic metric). Only TOKEN weighting or nonlinearity changes the solution.

## 2026-10-29 19:45 UTC: ENGINE CONFOUND (Gemma). Read this before planning the Gemma round 3.

- Gemma R2 blends (HF): mix 0.5 → .450 and mix 0.75 → .450. Both equal the receiver (.450) and natg (HF, .450).
- Every HF Gemma arm so far = .45. Every vLLM map arm ≈ .10: canonical .117, aoutg .100. The audit's S3 also flagged an unexplained vLLM-vs-HF native row error of 0.12-0.21.
- So the main session launched the decisive control at 19:44 UTC on GPU 3: the canonical map on HF via oracle_mix = 1e-6 (numerically the plain map).
  - pipeline /root/kvc-fixg/configs/pipelines/fixg-hfmap0.toml
  - arm map:sup1k_tad_nu4_p128_tok+natk_g@1e-06
  - log /root/kvt/fixg/main/hfmap0.log
  Do not duplicate it; use its rows when done (~45 min).
- If HF canonical is ≈ .45: the Gemma "map failure" is a vLLM injection/export problem, not a map problem. The next Gemma round is then debugging the vLLM path, comparing HF vs vLLM decodes of the SAME mapped prefix (logprobs on the first tokens, row-level diffs of the exported cache).
- If HF canonical is ≈ .1: the blends are a real map result. Halving the k_g error fully recovers docmath, so the direction-vs-norm decomposition (above) is the next round.

## 2026-10-29 19:50 UTC: ROUND 2 RESULTS. This is the target now.

- Qwen (same engine, HF): halving the attention-slot k/v error (e = .5) gives gsminf .467 vs s2 .167, +.300 [+.167, +.433]. That ties the source.
  - e = .75 ties s2. There is a KNEE: the k NRMSE on these slots must drop from ~.45 to ~.2-.33.
  - Loop stops vanish (28% → 2%). KL barely moves (another proxy failure).
- Gemma (HF): mix .5 and .75 → .450 (receiver level).
  - The canonical map's realized k_g relative error on docmath items is ~.83; mix .5 gives ~.43.
  - The engine control (canonical on HF) is still running; see the ENGINE CONFOUND section.
- Conclusion: the cached attention slots themselves are the target. attn_out was the wrong quantity. We need about 2x lower k/v (k_g) error on the full-attention layers only, which are ~6% (Qwen) / ~17% (Gemma) of the layers.
- The oracle blend shrinks the error uniformly, keeping its direction. So the decomposition question becomes: is the remaining error mostly the centered token-specific part, a per-head scale, or noise? Answer it with STEP A (cheap). Renorm/gain alone can't halve a direction error, but the audit says whether a scale share exists.

How to cut that error (pick by evidence, one knob per round; the user wants the map cheap to apply):
- (i) A direct stage-2 slot-regression term: MSE between mapped and native k/v (k_g) on the full-attention layers, at the stage-2 prefix positions. Native slots are available from the teacher forward. This is the aligned objective.
  - Stage 1 already minimises it linearly, but stage 2's adapter + KL may have drifted from it. For Gemma, canonical stage 2 made attn_out worse than stage 1.
  - First check: realised slot NRMSE of stage 1 vs stage 2 on these layers. If stage 2 made it worse, KL is pulling against retrieval.
- (ii) More capacity on those slots only: an MLP adapter (hidden 256-1024) on the attention slots, trained on slot MSE (+ KL). It stays cheap: those slots are a small share of all layers.
- (iii) More or better source information for those slots: more source layers or hidden states feeding the attention slots, token features. Check what stage 1 feeds them now.
- (iv) If the cheap STEP A shows a large per-head scale share: the centered gain / renorm.

## 2026-10-29 19:55 UTC. The user: "so just making the mapped one resemble the original K/V better, using maybe not ridge but smth...?" YES.

- Ridge with λ≈0 is already the best LINEAR predictor from the CURRENT inputs. The missing error must come from (1) better INPUTS, (2) nonlinearity, or (3) the right stage-2 objective.
- NEW PROXY (validated by the R2 knee): held-out k/v NRMSE on the full-attention slots only. Target ≲ .3 (Qwen knee between .33 and .22; Gemma: mix .5 ≈ rel .43 already worked on docmath).
- Stage-1 solves are minutes, so SCREEN MANY input variants by this proxy before any generation.

Preferred sequence:
1. INPUT SCREEN (stage 1 only, minutes per variant, no eval), on the attention slots only:
   - (a) neighbouring source tokens t-1, t-2, t-4 (a causal linear conv over source features);
   - (b) more source depths, or other source quantities (hidden states, the other band layers) feeding the attention slots;
   - (c) richer token features.
   Report the held-out attention-slot NRMSE per variant against canonical (~.45).
   - Use KVT_HELDOUT_DOCS > 0 here with the cap that fits: we NEED the held-out NRMSE now.
   - The launch-bound held-out pass can be capped to a few docs.
2. If no linear variant gets near .3: an MLP adapter on the attention slots only, trained on slot MSE (+ KL), and measure the same proxy.
3. Generate the eval only for a variant at ≲ .3, then confirm with the 60 items vs canonical.

## 2026-10-29 19:58 UTC. The user likes "a small convolution". Make (a) the FIRST input variant.

- A causal conv over source features for the attention slots only. Taps {t-1}, then {t-1, t-2}, then {t-1, t-2, t-4}, stacked as extra stage-1 inputs (closed-form ridge, same machinery).
- Rationale: the token features embed_t_tm1 (t-1 identity) were a big canonical win. Keys carry previous-token / induction information, and the t-1 source FEATURES carry more than its token identity.
- Gram size: keep the current token at full width. Compress each neighbour tap to its top 256-512 PCA directions of the source features. Report the Gram/map size and the cost to apply.
- Metric: held-out attention-slot k/v NRMSE vs canonical (~.45). Target ≲ .3. Eval only a variant that gets there.

## 2026-10-29 20:05 UTC. Design rationale and ordering: read ~/kvwp/fixmaps_designs.md. It is the user-approved plan for the next rounds (ceiling screen a→b→c, then eval only at ≲ .3 NRMSE). The user wants inference to stay cheap.

## 2026-10-29 20:10 UTC. Running lessons file: ~/kvwp/MAP_LESSONS.md (principles P1–P8, with evidence, confidence and caveats). Planners read it; executors put lessons/caveats in their result (`next_ideas`) and the main session folds them in. The user: think critically, but no armies of baselines; ceiling screens are important.

## 2026-10-29 20:15 UTC. CENTRAL QUESTION (user): "WHY DOES GLM WORK BUT NOT THE OTHERS FULLY". Read the top section of ~/kvwp/MAP_LESSONS.md.
- Tie every round's conclusion back to it.
- New high-priority diagnostic, the MIRROR test (H-GLM):
  - decode the canonical map with HARD TOP-K attention (k = 2048 by q·k on the mapped prefix; head/continuation rows always kept), on the full-attention layers only (Qwen 16, Gemma 10);
  - gsminf (Qwen) / docmath (Gemma), 60 items, same engine as the canonical rows;
  - it is cheap at inference (DSA-like).
- If it lifts Qwen well above .167, hard sparsity explains much of GLM's success and is a cheap fix. Schedule it as soon as the current round's executors are done, before or alongside the ceiling screen. One knob.

## 2026-10-29 20:20 UTC. The user: receiver-side top-k is NOT an allowed fix (the receiver must run as normal). The mirror test stays as a DIAGNOSTIC only: does the failure come from tail mass or from wrong content at the relevant positions? Every FIX must live in the map (inputs / capacity / objective), cheap to apply.

## 2026-10-29 20:20 UTC. Gemma ENGINE CONTROL DONE: canonical map on HF = .133 (8/60) vs vLLM .117. NOT an engine problem.
- Same-engine: mix .5 − canonical(HF) = +.317 [+.200, +.433], 19/0; mix .75 = +.317 [+.200, +.450].
- The Gemma knee is between mix 0 and .5 (k_g rel error ~.83 → ~.43).
- Rows: arm map:sup1k_tad_nu4_p128_tok+natk_g@1e-06, key b7c38ff9e25b7dc6. Use it as the same-engine HF canonical baseline for Gemma.

## 2026-10-29 20:25 UTC. USER RULE: "from now on try to just use vLLM for all evals so it's apples to apples"
- Every eval arm DECODES on vLLM from now on. Prefixes may be BUILT anywhere: an HF receiver prefill to get native slots for oracle/blend arms is fine. The decode must be vLLM, via the exported-prefix path.
- Gemma:
  - The canonical vLLM rows exist (.117, key 1990f8c611b643f6): use them as THE baseline.
  - Oracle/blend/swap arms: build the prefix (HF receiver prefill for the native slots), export the rows, decode on the gemma-4-31b vLLM server.
  - Verify injection: external_prefix_cache_hits_total must rise.
- Qwen:
  - The vLLM plugin lives on origin/vq35 (one commit, 09dff1c8, on an OLD base 410dfe75, GPU gate not recorded as passed).
  - Cherry-pick/rebase it onto fixmaps-qwen and run its GPU gate (mapped rows vLLM vs HF on a few items: logprob agreement, injection metric).
  - Then run the canonical s2 map on vLLM over the 60 gsminf items ONCE as the new Qwen baseline. All earlier Qwen numbers are HF. This one-time baseline is required by the engine switch, not a "baseline for its own sake".
  - Budget ~1-1.5 h. If the plugin can't pass its gate in that time, keep Qwen on HF, say so LOUDLY in the log, and compare HF only to HF.
- Never compare across engines again. Label every number with its engine.

## 2026-10-29 20:30 UTC. USER CORRECTION (supersedes the 20:25 rule): ONE ENGINE PER PAIR, the pair's fast path.
- Qwen3.5-4B → Qwen3.8-27B: the HF fast path (kvt engine, CUDA graphs). NO vLLM work for Qwen; skip vq35. The Qwen HF baselines stand (canonical s2 .167).
- Gemma-E4B → Gemma-31B: vLLM. The baseline is the canonical vLLM rows (.117, 1990f8c611b643f6).
  - Oracle/blend/swap arms: build the prefix with native slots on HF if needed, then export and DECODE on vLLM. Verify injection (external_prefix_cache_hits_total rises).
  - The earlier Gemma HF rows (natg, mix .5/.75, HF canonical .133) are an internally consistent HF set. Use them only for HF-vs-HF reading, never against vLLM rows.
- Never compare across engines within a pair. Label numbers with their engine.

## 2026-10-29 20:35 UTC: R3 STEP A says DIRECTION, not norm (both pairs). See P9 in MAP_LESSONS.md.
- Renorm, centered gain and τ are ruled out as fixes: τ concentrates mass on the wrong positions.
- Gemma's centered k_g error is .94: the token-specific key direction is essentially unpredicted.
- ROUND 4 = CEILING SCREEN (fixmaps_designs.md a→b→c), metric = held-out attention-slot NRMSE, centered and uncentered.
  - Also report top-32 attention overlap on a few items for the best variant; it tracked the oracle ladder in R3.
  - Start with conv taps and all-depth per-token inputs. Go to the MLP / slot-MSE only if the linear ceiling stalls above ~.35 (centered error well above ~.5).

## 2026-10-29 20:40 UTC. USER: "only evals tell us if it ACTUALLY works". Proxies (NRMSE, overlap) are for SCREENING only. Every round that changes the map must END with the 60-item eval vs canonical (same engine). Report any proxy/eval disagreement explicitly.

## 2026-10-29 20:40 UTC. USER CAUTION on NRMSE: KV geometry differs by architecture (anisotropy, shared means).
- In the ceiling screen, report CENTERED and uncentered NRMSE.
- Calibrate any NRMSE target against the pair's own oracle ladder (Qwen: the e .75 vs e .5 maps' NRMSE; Gemma: mix .5), not against an absolute number.
- For the best 1-2 variants, also report receiver-attention metrics (top-32 overlap, logit Pearson) on ~20 items; those are geometry-invariant.
- Never compare NRMSE across pairs.

## 2026-10-29 20:50 UTC: STEP-B evals revise P9 (see MAP_LESSONS.md).
- Qwen dir_c ties s2 (.183) despite high overlap. norm_c is worse (.050). Retrieval needs the token-specific direction AND its magnitude together.
- Top-k overlap alone is NOT a valid proxy. For the screen, add the attention TV distance and KL(native || arm) per arm, and check them against the known evals:
  - Qwen: s2 .167, e .75 .217, e .5 .467, norm_c .050, dir_c .183;
  - Gemma HF: canon .133, dir .400, mix .5 .45.
- Ceiling-screen variants should be ranked by centered NRMSE AND the validated attention proxy. Generate only the best.

## 2026-10-29 20:55 UTC. The user confirms the STAGE-2 LOSS direction. Plan after the round-4 ceiling screen:
- ROUND 5 (per track), one knob: stage 2 = canonical KL + a slot-reconstruction term on the attention slots only (MSE between mapped and native k/v on Qwen's 16 layers; k_g on Gemma's 10 global layers), starting from the best round-4 stage-1 map. If round 4 finds nothing better, start from the canonical stage-1 base.
  - Weight: scale so the term is ~1x the KL at step 0 (GPU smoke).
  - Native slots come from the teacher forward over the stage-2 prefix.
  - Before training, check the realized attention-slot NRMSE of stage 1 vs canonical stage 2. Does canonical stage 2 drift away from native?
- ROUND 6, only if needed: + an attention-distribution term (KL/TV to the native attention at the continuation queries, restricted to those layers).
- Every round ends with the 60-item eval on the pair's engine (Qwen HF, Gemma vLLM) vs canonical.

## 2026-10-29 21:00 UTC. NEW CHEAP-FIX CANDIDATE (P10 in MAP_LESSONS.md): a scalar key gain τ on the full-attention keys of the canonical map.
- Gemma HF: k_g ×1.5 gives .233 vs .133, +.100 [+.033, +.183], 6/0. The STEP-A proxies predicted the opposite.
- ROUND 4 per track, run BEFORE or alongside the ceiling screen. These are cheap evals with no training, and τ counts as one knob with a few values:
  - Gemma: the canonical map with k_g ×τ for τ ∈ {1.25, 1.5, 2.0}, DECODED ON vLLM (the pair's engine), 60 docmath items, vs vLLM canonical .117. Implement it as a map-side scalar (fold it into W or apply it at prefix build), not a receiver change.
  - Qwen: the canonical s2 map with k ×τ on the 16 attention layers, τ ∈ {1.25, 1.5}, HF, 60 gsminf items, vs s2 .167.
- Win bar as usual. If τ wins on both: next, fold it in and combine it with stage-2 training. A τ that is learned per layer/head in stage 2 is the natural extension.

## 2026-10-29 21:05 UTC: Qwen R3 → P11 in MAP_LESSONS.md.
- Realised eval-time attention-slot error is ~1.7x the held-out figure (~.79 vs ~.45), and stage-2 rows are ~3.3k tokens vs eval contexts of 8-60k.
- CEILING SCREEN AND ALL NRMSE GATES must be measured on LONG, EVAL-LIKE prompts (matched lengths and domains, e.g. other items of the same benchmarks or long generic docs at 16-60k), NOT on the 60 eval items.
- New design 7: length/domain-matched stage-2 training rows. It is a single knob with zero inference cost, and a strong candidate alongside slot-MSE.

## 2026-10-29 21:25 UTC: R4 τ results so far.
- Gemma ×1.5 vLLM .250 vs .117 (replicates). Qwen ×1.25 .033 vs .167 (significant LOSS).
- If τ is pursued further, CALIBRATE it per layer: match mapped context attention mass to native on held-out LONG prompts (not eval items). Don't grid-search on evals.
- The main lever remains k/v precision: the ceiling screen on eval-like long prompts, length-matched stage-2 rows (design 7), and stage-2 slot-MSE.

## 2026-10-29 21:45 UTC. USER: "try literally the simplest universal-nonlinear thing and try to get better KV reconstruction... then see eval. that's also sort of a ceiling"
ROUND 5 FOR BOTH PAIRS = the NONLINEAR RECONSTRUCTION CEILING. It replaces Qwen R5's linear rank-16 slot-MSE; reuse that executor's slot-MSE code if it is committed on fixmaps-qwen.
- Only the full-attention slots: Qwen k, v on the 16 layers; Gemma k_g on the 10 global layers. All other slots stay = the canonical s2 map.
- Model: y = W0·x + MLP(x). W0 is the canonical map's linear W for those slots (frozen or fine-tuned; say which). MLP = 2 hidden layers, width 2048-4096, GELU, zero-init last layer. Inputs = the SAME inputs the canonical map gives these slots (one knob: nonlinearity only; NO conv taps yet).
  - The existing stage-2 adapter kind="mlp" (kvt/maps/adapters.py, 1 hidden layer) may be reused or extended.
- Loss: PURE slot reconstruction (MSE between mapped and native slots), NO KL.
- Data: native receiver slots + source features on LONG EVAL-LIKE docs (16-60k tokens; generic long docs and/or other items of the same benchmarks; NEVER the 60 eval items). Early-stop on held-out long docs.
- Report:
  - held-out realised NRMSE, centered and uncentered, on long prompts: canonical vs MLP, per layer, against the R2 blend levels (Qwen: s2 ~.79 realised in L31-55; e .5 ~.40);
  - the MLP's MACs/token vs the whole map;
  - then the 60-item EVAL on the pair's engine (Qwen HF vs s2 .167; Gemma vLLM vs .117).
- Reading:
  - eval jumps → nonlinearity is the missing piece (then shrink the MLP);
  - NRMSE drops a lot but the eval doesn't move → reconstruction error isn't sufficient;
  - NRMSE can't get near ~.4 → the per-token inputs lack the information → next round adds context inputs (conv taps / local attention).

## 2026-10-29 21:58 UTC: Gemma R4 = ROBUST WIN for τ1.25 (.317 vs .117, +.200 [+.100, +.317], 13/1; ties the source). Qwen τ = losses.
SINK NOTES for R5 (the user asks whether the sinks mess with learning/gradients):
- Report the attention mass on the native head/sink rows for every arm (Gemma canon .284 vs native .148; Qwen context mass .27 vs native .50).
- MLP training data must EXCLUDE the chat head / BOS rows. Qwen's committed slot_mse already excludes the chat head (2457b78b).
- Note: stage-1 capture samples positions 0, stride, ... per doc, so BOS/first-token rows ARE in the stage-1 moments. Flag their norms vs the rest (leverage in the uncentered Gram); don't refit just for this unless they are extreme outliers.
- Qwen R5 slot gate results exist: /root/kvt/fixq/r5/gate_s1.json and gate_s2.json (realised k/v NRMSE, s1 vs s2, on long prompts). Reuse them.

## 2026-10-29 22:05 UTC. USER-AGREED FACTORIAL: {linear, MLP} × {per-token, +context}.
- R5 (running) = MLP × per-token.
- ROUND 6 (both pairs) = LINEAR × CONTEXT: a closed-form stage-1 ridge for the full-attention slots only, with extra inputs = a causal conv over source features at taps {t-1}, {t-1, t-2}, {t-1, t-2, t-4}.
  - Each neighbour tap is PCA-compressed to 256-512 dims; the current token stays full width.
  - All other slots = canonical s2.
  - SCREEN first: realised centered + uncentered NRMSE on long eval-like prompts (not the eval items). Eval (60 items, the pair's engine) only for the best tap set, vs canonical.
  - Report the MACs/token added.
- ROUND 7 = MLP × context, only if R5 and R6 each help partly.
- Reading: only MLP helps → nonlinear readout; only conv helps → missing neighbour info (cheapest fix); neither → long-range or the source is the limit (the GLM question).

## 2026-10-29 22:15 UTC. DATA CAVEAT (main session):
- The R5 captures train on OTHER items of the SAME benchmark's eval split: Gemma DocMath CompLong (eval docs/prefixes excluded); Qwen gsminf (the 60 screen + 6 gate ids excluded).
- So R5 is an IN-DOMAIN ceiling. Label it so in the logs. Any deployable variant must also be shown with GENERIC or held-out long docs (R6: report both if cheap, otherwise generic).
- Any future FULL eval (n=150/eval) must exclude the R5/R6 training item/doc ids. Save the id lists next to the artifacts.

## 2026-10-29 22:20 UTC. R6 CODE IS BEING WRITTEN IN PARALLEL (main session, CPU agent): branch origin/fixmaps-conv (from origin/improve). It adds the stage-1 options context_taps / context_slots / context_rank (PCA from the existing Sxx), the tap capture, the apply path (chunk-carry) and tests.
- R6 executors: merge origin/fixmaps-conv into your track branch instead of writing your own conv code.
- If it is not pushed yet when R6 starts, check ~/kvwp/fixmaps-conv. Report it if it is unusable.

## 2026-10-29 22:25 UTC. R5 Qwen RECON NUMBERS (train_g0/g1.json) show DATA is the big factor.
Centered NRMSE on 8 held-out in-domain gsminf items:
- L3-31: canonical s2 .69-.90 | in-domain LINEAR refit .23-.66 | in-domain MLP ~.20 (L3) to mean .36.
- L35-63: s2 .88-.98 | linear .67-.79 | MLP ~.64-.67.
So the R5 MLP arm changes TWO knobs vs canonical (in-domain long data + nonlinearity).
- R5 executors: if time allows, ALSO evaluate the in-domain LINEAR refit as a second arm. It is the control that isolates data vs nonlinearity; this is not a baseline for its own sake.
- R6 planners: if R5 didn't eval the linear refit, R6 = FIRST the in-domain linear refit eval, THEN conv taps.
The grid becomes {linear, MLP} × {per-token, +conv} × {generic, in-domain data}. Change one knob per comparison.
Caution: gsminf contexts are synthetic/templated, so in-domain fitting may be unusually easy. Always also report the generic-data version before claiming a deployable fix.

## 2026-10-29 22:30 UTC. USER: "keep GPUs busy / do stuff on GPU first asap while code fixes". STANDING RULE for every executor:
- ORDER WORK GPU-FIRST. Launch whatever GPU job can already run (captures, evals of an arm that is ready, a smoke) BEFORE writing the code for the next step. Develop code while the GPU job runs.
- Split work so the slow GPU part starts within ~5 min of the round starting.
  - Example: start the eval of arm A (already ready) on GPU 0 while writing arm B's code, then run B on GPU 1.
- Never leave your GPU pair idle >10 min while you have runnable GPU work. If nothing is runnable yet, say why in the log.
- Shard evals across both of your GPUs.

## 2026-10-29 22:40 UTC. HARD RULE (user, angry): "the map must ALWAYS BE A GENERIC MAP THAT WORKS FOR EVERYTHING".
- NEVER train or calibrate any map component on eval-benchmark items/docs (gsminf, DocMath, any bench), including "other items of the eval split".
- The R5 in-domain runs (Qwen gsminf captures, Gemma DocMath captures) are KILLED and are NOT to be evaluated. Their recon numbers are diagnostics only.
- R5 = the same nonlinear-ceiling design, but training data ONLY from GENERIC long docs:
  - longdoc-units-v1 (kvt/data/longdoc.py: code / books / dialogue, decontaminated against benches), its pool/selfstudy side;
  - and/or the pair's generic stage-1/stage-2 pools (FineWeb-style docs, generic-selfstudy prompts);
  - lengths 8-60k to match eval LENGTHS (never domains).
  Report the same per-layer NRMSE (canonical s2 vs generic linear refit vs generic MLP) on generic held-out long docs, then the 60-item eval for the MLP and, if time allows, the generic linear refit (data vs nonlinearity control).
- Reuse the R5 code (fixq_recon_mlp.py / fixg_r5_mlp.py): swap the document source only.
- The same applies to R6 conv taps and any τ calibration: generic data only.
- (SUPERSEDED 22:55: Gemma τ is fine as measured on evals; no generic re-derivation needed.)

## 2026-10-29 22:50 UTC. USER: "the generic long docs: keep it to the CANONICAL RECIPE's long docs first".
- R5 training data = EXACTLY the pair's canonical stage-1 pool generic-mix-v4-<pair> (docs/CANONICAL_RECIPE.md row 'docs'): 6 families (code, dialogue, web, puzzle, chat, multichat), 32,768 tokens each.
  - Train on the 200 TRAIN docs; early-stop / held-out NRMSE on the 32 SELECT docs. Same split as stage 1.
  - Optionally, the stage-2 generic-selfstudy-v4 prompts.
- NOT longdoc-units-v1 or any other new source (later, only if the user asks).
- Report held-out NRMSE on the 32 select docs AND realised NRMSE on long eval-like prompts (diagnostic only, never for selection), then the 60-item eval.
- USER CLARIFICATION (22:52): "it's fine to look at specific EVALS, just the map should be TRAINED GENERIC." Eval-specific diagnostics, probes and measurements on eval prompts are fine. Only TRAINING data (any fitted map parameter) must come from the canonical generic pools. Gemma τ1.25 (a single scalar chosen while looking at docmath) is OK as exploration, but confirm it on more evals before calling it a fix.

## 2026-10-29 23:15 UTC. R6 CONV CODE READY: origin/fixmaps-conv @ b56042f5. Context taps for stage 1; 9 CPU tests pass; NOT GPU-tested.
- Recipes in configs/recipes.toml:
  - Qwen: sup1k_s1_tok_ctx{1,12,124}_r512 (slots k, v); untapped baseline sup1k_s1_tok.
  - Gemma: sup1k_s1_tad_nu4_tok_ctx{1,12,124}_r512 (slot k_g); baseline sup1k_s1_tad_nu4_tok.
- Each tap set needs its OWN stats capture. Source capture at stride 1; extra host RAM fp64 +12/+30/+53 GB (Qwen) and +14/+35/+63 GB (Gemma) on top of ~250-300 GB base. The b300 has 2 TB, fine. The OOM risk is in the stride-1 DeltaNet capture (halve-and-retry).
- DESIGN (important): tapped maps are STAGE-1 ONLY; stage 2 refuses them. Do NOT eval them as standalone s1 maps (Qwen canonical s1 = .000, a floor that hides everything). Instead use the R5 overlay approach:
  - ARM = canonical s2 map with ONLY the full-attention slots (Qwen k, v; Gemma k_g) replaced by the TAPPED stage-1 fit.
  - CONTROL = the same with the UNTAPPED stage-1 fit from the same solver (taps = none), so it is one knob = context.
  - Also log NRMSE (centered and uncentered) per layer on generic select docs + eval prompts (diagnostic).
  - Evaluate every tap set that improves reconstruction even a bit (no cutoffs).
- Caveats from the coder:
  - The token block is tapped too (it duplicates embed t-k).
  - P comes from the uncentered Sxx (may be dominated by large-norm directions; the record gives energy kept).
  - D90 is the decision row.

## 2026-10-29 23:30 UTC. RECONCILIATION (blend works, the MSE-better MLP hurts) + the next cheap diagnostic (Qwen, minutes, no eval).
- Hypothesis: MSE fits (s1, the MLP) reduce error mostly by SHRINKING the unpredictable token-specific part toward the conditional mean, which flattens attention contrast. KL (s2) partly de-shrinks at the same NRMSE. The blend reduces error WITHOUT shrinking.
- TEST: on the existing eval-prompt / select-doc captures, for s1, s2, rmlp16g (and the e .5 blend as reference), per attention layer:
  - the CENTERED RMS ratio mapped/native (spread);
  - the centered cosine to native;
  - the logit std over context positions at the continuation queries.
- Prediction: spread s1 < s2, and rmlp16g < s2. If not, the hypothesis is wrong; report that plainly.
- If confirmed, the R6 direction is: train the new capacity JOINTLY in stage 2 (KL, optionally + slot MSE), not as a post-hoc overlay. Possibly add a spread-matching term (match the centered second moment to native) instead of pure MSE.

## 2026-10-29 23:40 UTC. NON-SHRINKING RECIPE (P15 in MAP_LESSONS.md): conditional-mean predictor for direction + calibrated CENTERED de-shrink (per layer/head, generic select docs, match native centered key spread or logit spread over context positions).
- QWEN NEXT: rmlp16g (generic MLP) + a per-head centered gain (keep the mean) calibrated on the 32 generic select docs.
  - Compare vs rmlp16g alone (.017) and vs s2 (.167); also report the same gain on s2 alone (control).
  - Run the spread diagnostic (s1 vs s2 vs rmlp) first; it costs minutes.
- No full re-colouring unless partial (it amplifies the poorly predicted directions).

## 2026-10-29 23:45 UTC. HETEROFOLD = Recolor (full CCA de-shrink; P16 in MAP_LESSONS.md). Next de-shrink steps, generic data only, each EVALUATED:
- 1) QWEN, cheapest: s2 + the stage1.k_gain="variance" per-(layer, head) gains (kvt/methods/reldepth_ridge.py:214-224, computed from the generic stage-1 moments: sqrt(Syy/(Syy−SSE)) clipped [1, 4]) applied to the 16 attention layers' K. No retraining. Compare vs s2 .167. (Also consider the centered variant that keeps the mean.)
- 2) Partial Recolor on the attention slots only: S → S^α (α ~ .5) in the CCA basis, then stage 2 (KL) on top. Needs the stats re-accumulated with target_cov = True (yy_block). Old code: git show cf5881d2^:kvt/methods/recolor.py.
- 3) Gemma R6 (running) = MLP + a calibrated per-layer gain: the same idea from the other side.

## 2026-10-29 23:50 UTC. GEMMA R6 = FIRST REAL MAP GAIN: generic k_g MLP + per-layer de-shrink gain (generic-calibrated) → docmath .417 vs canonical×1.25 .317 (+.100 [+.017, +.200]) and vs canonical .117 (+.300*).
- GEMMA NEXT: replicate this exact map (no re-tuning) vs canonical on DISJOINT docmath items (60 not in screen20_docmath_ids.txt, a fresh canonical arm on vLLM) + ONE other eval (longreason@on or gsminf@on screen, vs canonical). Same engine (vLLM).
- QWEN NEXT (after the k_gain-on-s2 arm): the same recipe, generic rmlp16g + a calibrated per-head CENTERED de-shrink gain (generic select docs), vs s2. Remember Qwen's MSE refit erased s2's KL calibration (P14), so also consider a gain matched to s2's key spread.

## 2026-10-30 00:40 UTC. FIXED EVAL PROTOCOL: ~/kvwp/EVAL_PROTOCOL.md (the same 3 evals for both pairs, fixed dev/confirm item sets, canonical decoded once on all of them, nothing selected on eval items). GENERAL PRINCIPLE at the top of MAP_LESSONS.md.

## 2026-10-30 00:55 UTC. USER: no arbitrary ×1.25. It is a DIAGNOSTIC only. Any de-shrink gain must target the NATIVE receiver on generic docs (match native key RMS / centered RMS, or native context attention mass). R6n = MLP overlay + native-RMS-matched per-layer gains.

## 2026-10-30 01:00 UTC. PRINCIPLED DIRECTION (top of MAP_LESSONS.md): context-weighted KL + long generic stage-2 rows + attention-slot capacity inside stage 2. No more gain tweaks. Awaiting the user's go for step (a).

## 2026-10-30 01:10 UTC. P17: Qwen's failure is entirely in the 8 DEEP attention layers (native k+v on L35-63 only = .633 vs .167, 28/0). Aim every Qwen fix at these 16 slots. Check the Gemma analogue (deep global layers).

## 2026-10-30 02:25 UTC. MOONSHOT queued (behind the principled path): stitching / partial receiver compute of the last few layers. First a finer band oracle (last 2/4/6 attention layers) after J1 on GPUs 0-1.
