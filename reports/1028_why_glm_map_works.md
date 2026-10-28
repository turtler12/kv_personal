# Why the GLM-4.7-Flash -> GLM-5.3 map looks so much better on reason4

2026-10-28. Read-only analysis: no training, no GPU. Inputs: the saved reason4 rows and score sidecars on b300
(`/root/kvt/results/{gsminf,longreason,zebralogic_r}@on/{native,mapped}/...`), the four map records
(`/root/kvt/maps/<pair>/<run>/record.json`, safetensors headers), the screen results of the same maps in
`/root/kvt/results/*`, and configs on lily. Maps: GLM `sup1k_tok` (8a9a55f0), Hy `sup1k_nu10_tok` (a0e87b67),
Qwen `sup1k_s2_tok` (fedaf565), Gemma `sup1k_tad_nu4_p128_tok` (c9fc4926). n = 150 items on gsminf / longreason and
200 on zebralogic_r, the same items in every arm. CIs are paired 95% bootstrap intervals over items.

## Summary

1. **High confidence: the source baseline produces most of the effect.** GLM-4.7-Flash scores low on reason4
   relative to its receiver (source/receiver = .03 / .81 / .64), so "map minus source" is large even though the map
   is not unusually close to its receiver. Measured against the receiver:
   * zebralogic: GLM is tied with Qwen and Gemma (map minus receiver -.17 / -.21 / -.18, CIs overlap).
   * gsminf: every map fails. GLM's gap is the largest (-.87).
   * Map scores do not follow source scores. On zebralogic the maps score .77-.81 whether the source scores .63 (GLM)
     or .85 (Gemma).
   * On the screen suite, GLM and Qwen recover about the same share of the context benefit (median .77 vs .80). Both
     are far above Gemma and Hy (.29 each).
2. **Medium confidence: GLM's one real lead is long context, and the most likely cause is architecture match plus
   sparse attention.** The only significant receiver-relative advantage is LongReason:
   * gap to the receiver -.05 vs -.15 / -.21 / -.23 for the others;
   * the map recovers .92 of the context benefit vs .48-.69 for the others;
   * the lead comes almost entirely from the 128k split (gap -.10 vs Qwen -.30, Hy -.28, Gemma -.48).

   Two things set the GLM pair apart:
   * It is the only pair with the same cache geometry on both sides: an MLA latent of 512 plus a 64-dim rope key per
     layer.
   * Its key-side slots fit 2.5-4x better than any other pair's keys (held-out NRMSE .155-.175 vs .44-.62).

   GLM-5.3 also decodes through DSA, which reads only the indexer's top-2048 tokens per query in most layers. Both
   points are correlational: no ablation was run.
3. **Low confidence: "GLM-5.3 has a better reasoning style" is mostly not supported.**
   * GLM-5.3's native reasoning is unusually short only on gsminf (median 2.2k tokens vs 4.3k-16k for the other
     receivers). On LongReason and zebralogic it matches Qwen3.8 (about 1.0k and 1.4k tokens).
   * The map keeps that style only where the context comes through. On gsminf the GLM map hits 16,384 tokens in 89%
     of rows, about as often as the Qwen map (83%).
   * One receiver trait is real: GLM-5.3 almost never loops under a mapped cache (≤1.3% of map rows; Qwen map 29% on
     gsminf). But Hy3 shares this trait and gets no help from it.

## Comparison table (reason4: thinking on, 16k budget, no retry)

| | **GLM** 4.7-Flash -> 5.3 | **Hy** 1.8B -> Hy3 | **Qwen** 3.5-4B -> 3.8-27B | **Gemma** E4B -> 31B |
|---|---|---|---|---|
| attention, source -> receiver | MLA -> MLA + DSA (top-2048) | GQA 4 kv heads -> GQA 8 | hybrid 3:1 DeltaNet -> same | sliding/global (kv 2) -> sliding (kv 16) + global k=v (kv 4) |
| layers | 47 -> 78 | 32 -> 80 | 32 (8 attention) -> 64 (16) | 24 KV-owning -> 60 |
| mapped values / token, source -> receiver (x) | 27.1k -> 47.6k (**1.8x**) | 32.8k -> 163.8k (5.0x) | 214.5k -> 528.9k (2.5x) | 28.7k -> 430.1k (15x) |
| weights, source vs receiver | 60 GB vs 745 GB fp8 | 3.6 vs 590 GB | 8.4 vs 54 GB | 16 vs 61 GB |
| stage-1 params (fp32) / nu | **374M** / 8 | 1.51B / 10 | 10.4B / 2 blocks | 5.16B / 4 per type |
| stage-2 params; best / stop step | 16.7M; 245 / 265 | 26.2M; 285 / 305 | 90.8M; 160 / 180 | 28.1M; 120 / 310 (p128) |
| stage-1 NRMSE, key-side slots | rope_k **.175**, index **.155** | k .439 | k .499, k_pre .340 | k_sw .493, k_g .616 |
| stage-1 NRMSE, content slots | latent .726 | v .759 | v .450, v_pre .401 | v_sw .616 (k_g = v) |
| stage-2 held-out KL, step 0 -> best | .461 -> .122 | 1.055 -> .412 | .319 -> **.081** | .705 -> .238 |
| source native gsm / LR / zebra | .033 / .780 / .625 | .007 / .380 / .675 | **.600 / .880** / .780 | .167 / .767 / **.850** |
| map | .093 / **.913 / .810** | .000 / .680 / .470 | .140 / .787 / .770 | .040 / .700 / .765 |
| receiver native | .967 / .960 / .980 | .140 / .887 / .990 | .940 / .933 / .980 | .660 / .933 / .945 |
| **map - receiver** [95% CI] gsm | -.87 [-.93,-.82] | -.14 [-.19,-.09] | -.80 [-.87,-.73] | -.62 [-.71,-.53] |
| LR | **-.05 [-.09,-.01]** | -.21 [-.29,-.12] | -.15 [-.22,-.08] | -.23 [-.31,-.16] |
| zebra | -.17 [-.23,-.12] | -.52 [-.59,-.45] | -.21 [-.27,-.16] | -.18 [-.25,-.12] |
| LR context recovery (map-q)/(rcv-q) | **.92 [.85,.99]** | .55 [.38,.72] | .69 [.54,.82] | .48 [.27,.64] |
| LR 8k / 32k / 128k: map (receiver) | .98 / .92 / .84 (.98/.96/.94) | .78/.66/.60 (.90/.88/.88) | .86/.86/.64 (.94/.92/.94) | .90/.78/.42 (.96/.94/.90) |
| screen recovery, median of 6 evals* | .77 (thinking on) | .29 | .80 | .29 |
| map rows at 16,384 tokens, gsm / LR / zebra | 89 / 3 / 15% | 88 / 3 / 48% | 83 / 9 / 20% | 18 / 11 / 3% |
| map rows cut as loops, gsm / LR | 1.3 / 0% | 2 / 3% | 29 / 5% | 17 / 11% |

\* (map - no-context) / (receiver - no-context) on DevEval, LoCoMo, LongBench v2, MRCR, QuALITY and RULER, from the
same maps' screen results. GLM's evals are `@on`, the others' `@off` (D51), and thinking helps maps, so this
favours GLM.

## Hypotheses

**H1. Source strength and the vs-source framing (strong).**
* GLM-4.7-Flash is a 30B-A3B MoE, but on reason4 it is the second-weakest source: gsminf .033, with 93% of rows at
  16,384 tokens.
* Qwen3.5-4B is the strongest source (.600 / .880 / .780), so beating it is the hardest bar.
* The maps track the receiver, not the source. On zebralogic, map/receiver is .83 / .79 / .81 for GLM / Qwen / Gemma.
* The maps do inherit some of the source's per-item difficulty. Among items the receiver gets right, map accuracy is
  higher where the source was also right: by +.14 [.01, .31] for GLM on LR vs +.29 to +.52 for the others. On
  zebralogic all four lie between +.33 and +.50. Harder items confound this, so it is weak evidence that GLM
  inherits less.

**H2. Architecture and geometry match (medium, correlational).**
* GLM-4.7-Flash and GLM-5.3 have identical MLA geometry: kv_lora_rank 512, qk_rope 64, qk_nope 192, v_head 256, and
  a vocabulary of 154,880 (from the pod `config.json` files).
* As a result, GLM has:
  * the smallest expansion (1.8x values per token);
  * the smallest map (374M parameters; every layer maps 8,192 inputs to 512 outputs);
  * the best fits on the key side. Uncentered NRMSE is .175 for rope_k and .155 for the DSA index keys, against
    .44-.62 for the other pairs' keys.
* The content slot is not better fit: the GLM latent's NRMSE is .726, about the same as Hy's v (.759). So "better
  stage-1 fit" holds only for addressing, not overall.
* GLM-5.3's DSA (`index_topk` 2048, `index_topk_freq` 4) bounds how many mapped tokens each decode query reads. That
  fits GLM's flat length curve (LR 128k -.10). In comparison:
  * Gemma loses the most at 128k (-.48). Its long-range information passes only through 10 global layers whose keys
    equal their values, fit at NRMSE .616.
  * Qwen rebuilds the DeltaNet state of 48 of its 64 layers by running the receiver's own recurrence over mapped
    per-token projections (`kvt/models/qwen3_5.py`), so errors can build up over 100k+ tokens (Qwen 128k -.30).
* Caveats:
  * NRMSE is uncentered (`center = false`), so a slot with a large constant part scores low. Across slot types it is
    only roughly comparable. The stage-1 moments needed for a centered R² are kept for Hy only.
  * All four maps were trained on 32k docs, so 128k is out of the training range for every pair.
  * Engines differ: the Qwen map decodes on kvt's HF `continuous-v1` engine, the other maps on vLLM 0.32.0.

**H3. Fit quality on held-out generic data (medium for the ranking, weak for GLM > Qwen).**
* Best stage-2 KL ranks Qwen .081 < GLM .122 < Gemma .238 < Hy .412. This matches the screen-recovery ranking
  (GLM ≈ Qwen >> Gemma, Hy), but it does not explain why GLM beats Qwen on LR.
* KL is in each receiver's own tokens and answer entropy. No record stores KL(native || no-context) or a no-context
  NLL, so the KL values cannot be normalised across receivers.
* Comparable across pairs: the step-0 to best ratio (.26 / .39 / .25 / .34), and the ranking within the four.

**H4. Reasoning style (largely refuted as the cause).** Row statistics per arm (source / map / receiver), from the
same rows:
* **Median generated tokens.**
  * gsminf: GLM 16,384 / 16,384 / 2,154; Qwen 13,016 / 16,384 / 8,518; Gemma 10,654 / 7,236 / 4,338; Hy 4,352 /
    16,384 / 16,306.
  * LongReason: GLM 1,837 / 1,250 / 1,056; Qwen 4,090 / 1,107 / 980.
* **Who keeps the receiver's style.** Where the context comes through (LR, zebralogic), the GLM and Qwen maps think
  for about as long as their receivers. Both also keep the receiver's own voice: Qwen3.8's telegraphic "Need …"
  opening appears in 99% of Qwen map rows on LR, and GLM-5.3's in 92% of GLM map rows on zebralogic. On gsminf both
  maps fail the same way: the receiver recites the problem from "memory" ("I believe I saw … let me check the
  original user message once more") until the budget runs out.
* **Where the gap to the receiver comes from.** Among items the receiver got right, the map lost them as follows:

  | pair | lost by hitting the token cap | lost by finishing with a wrong answer | accuracy of map rows that finish |
  |---|---|---|---|
  | GLM | 129 on gsminf, 28 on zebralogic | 6-8 per eval | gsm .82, zebra .95 |
  | Qwen | similar to GLM | similar to GLM | gsm .84, zebra .96 |
  | Gemma | few | 81 on gsminf, 37 on zebralogic | gsm .05 |
  | Hy | caps dominate (zebralogic) | 34 on LR | |

  So the GLM and Qwen maps deliver the content and sometimes fail to converge. Gemma's map delivers corrupted
  content and answers confidently. Hy's map shows both.
* **Copying.** The share of the thinking's word 8-grams that also appear in the context (LR rows that close their
  thinking), map vs receiver: GLM .174 vs .138, Qwen .198 vs .233, Hy .152 vs .282, Gemma .053 vs .140. The GLM and
  Qwen maps can still quote the context; the Hy and Gemma maps mostly cannot. The Qwen pattern of copying the
  problem text on gsminf also occurs in the GLM map (8-gram overlap .35 vs receiver .12).
* Answer-extraction failures are ≤2.7% in every arm, so they are not a factor.

**H5. Tokenizer and chat format (no evidence).**
* Every pair shares token ids between source and receiver: GLM-4.7-Flash runs on GLM-5.3's tokenizer; Hy maps
  specials through `input_id_remap`; Qwen shares ids; Gemma uses one 31B pin (D33).
* The mapped context is rendered in the receiver's template in every pair.
* `docs/TOKENIZER_ISSUES.md` has no open item specific to any of these pairs.

## What would settle it (not run)

1. **DSA ablation on the GLM map, LR 128k only.** Run the mapped arm with dense attention (indexer bypassed), and
   with `index_topk` swept over 512 / 2048 / 8192. If the 128k gap widens toward Qwen's level, sparse selection is
   the mechanism. GLM-5.3 weights would have to be downloaded again.
2. **Key vs content swap (the probe from `1024_exact_retrieval_gap.md`).** On Qwen and Gemma, keep the receiver's
   native keys and use mapped values, and the reverse, on LR 128k. This tests whether addressing fidelity, which is
   GLM's standout fit, is what limits long-context transfer.
3. **Normalised fit.** For each pair, compute held-out KL(native || no-context) and the share of the context NLL
   benefit that the map recovers, on the stage-2 held-out rows. This puts H3 on one cross-receiver scale.
4. **Source-strength control.** Score each map against a fixed reference instead of its own source: (map - q) /
   (receiver - q) on a common item set at n = 500. Optionally add a second, stronger GLM source if one exists.
5. **Qwen engine check.** Rerun 50 LR-128k items of the Qwen map on vLLM to rule out the HF `continuous-v1` decode as
   a cause of its higher loop and cap rates.
