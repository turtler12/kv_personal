# Gemma-4 E4B→31B map: why it does well on MATH-500 and DevEval but fails on long context

## 1. MATH-500 and DevEval

**MATH-500 (map .94, receiver .97):** the map isn't carrying much here. The map step only covers about 60 tokens of problem text. The instruction goes to the receiver directly, and the 31B writes its own ~540 tokens of reasoning, so mapped KV is only about 11% of what it reads while answering. The problem also fits inside the 31B's 1023-token sliding window. The source's .10 is a formatting failure: 190 of 217 E4B rows are `no_boxed` and the answers are often right but unboxed (e.g. `test/prealgebra/153` ends "is $\frac{5}{9}$"). So "+0.84 over source" is not a real gain. ZebraLogic is the same short-context case, with map = source at .76. *High confidence.*

**DevEval:** you're right that it's within noise against the source (map−source −0.045 [−0.12, +0.02] at n=200; a second pass gives 0.00). It is a clear loss against the receiver: map−receiver −0.15 [−0.21, −0.08]. The gap is the same size for short and long code contexts, so this is general map quality, not the long-context problem. Unlike Qwen3.5's map, Gemma's map adds nothing over its source. *High confidence.*

## 2. Why long context collapses (ranked)

1. **Exact copying fails, though the map usually finds the right place.**
   - On RULER, the UUID needle tasks go to 0: multikey_3 drops from 1.00 to 0.00, single_3 from 1.00 to 0.47.
   - Most wrong answers are near-misses or made up: 21 of the wrong needle values appear nowhere in the context. For example, gold `…3d6ebd1a8f4b` comes back as `…3d6eba8f4b`. Qwen3.5's map made 0 such errors.
   - On MRCR, 198/200 outputs start with the right hash prefix, but only 11/200 match the first 40 characters of the target (receiver 138, Qwen3.5 map 75). The rest are on-topic paraphrases. 39/200 loop into garbage and 44 hit the length cap (receiver: 0).
   - The failure is already there at 4k tokens and gets worse with length. *High confidence.*
2. **Only 10 receiver layers can see far back, and each relies on one mapped tensor.** Past 1023 positions back, only the 31B's 10 full-attention layers see the context. On those layers the value is computed from the mapped key (`attention_k_eq_v`; I checked this in docs/GEMMA4.md). So one prediction, `k_g`, has to serve as both the address and the content. It is also the worst-fit slot: stage-1 held-out NRMSE 0.616, and 0.67–0.71 at layers 29/35. Qwen3.8-27B has 16 full-attention layers with K and V mapped separately, plus 48 DeltaNet layers whose state covers the whole history. The facts are high confidence; that this is *the* cause is *medium, untested*.
3. **The overall fit is worse.** Stage-2 best held-out KL is 0.238 for Gemma vs 0.079 for Qwen. Gemma's curve flattens at about 0.24 from step 50. *High confidence.*
4. **A weaker source on MRCR.** E4B alone scores .27 there, vs .78 for Qwen3.5-4B. That caps MRCR, but the map is still far below the source (−0.22), and on RULER the source is near-perfect. *Medium confidence.*
5. **Possible contributors (speculation):**
   - Gemma's full-attention layers have no long-wavelength RoPE (the longest is 188 tokens). Qwen's do, and re-applying RoPE gives it position information for free.
   - Gemma's nothink sampling is temp 1.0 with no presence penalty (Qwen: 0.7, penalty 1.5). That could add to the looping.

**Ruled out:** RoPE strip/re-apply (round-trip error ~3e-3); the 32k training length (MRCR is flat at .03–.09 from 4.5k to 129k); skipped items. One part of RULER is not a real loss: on cwe the 31B receiver scores 0 itself.

**Unexplained:** ARC is near chance (.33) with ~26-token prompts. It is the only eval where the whole prompt goes through the map (`split=full`). One untested guess is that a fully mapped raw-text prompt is out of distribution, since both stages train on chat data.

## 3. Gemma vs Qwen3.5 differences that matter

The recipes differ in only three knobs (checked in configs/recipes.toml): type_abs_depth bands vs reldepth, nu 4 vs 2, and patience 128 vs 4. Everything else is identical. The gap therefore comes mainly from the model pair:

- far fewer channels for long-range information, with V tied to K on those layers;
- E4B has only 4 distinct full-attention KV sets (layers 5/11/17/23) feeding 10 of the 31B's;
- 28M vs 91M stage-2 trainable parameters.

Minor doc issue: GEMMA4.md says the trained p128 map kept "the best step patience 4 keeps". It didn't. Patience 4 would have stopped at step 100 and kept step 80 (KL .2439), not step 120 (.2381). The KL difference is negligible.

## 4. Cheapest next tests (one knob each, ~30 RULER UUID/multikey + ~20 MRCR items)

| # | Test | Needs | Prediction |
|---|------|-------|-----------|
| T1 | Use the native cache for the 10 full-attention layers and keep the mapped sliding layers (and the reverse) | GPU, small script around `from_slots` | The collapse follows the full-attention layers |
| T2 | On the full-attention layers, mapped K with native V (bypassing k_eq_v), and the reverse | GPU | Native V fixes the UUID copying |
| T3 | Rerun MRCR on the Gemma map with Qwen-style sampling (temp 0.7, presence penalty 1.5) | GPU eval | Fewer loops; if the score also rises, sampling is part of it |
| T4 | Error of the mapped `k_g` on UUID/digit tokens vs prose, using the stage-1 capture path | GPU forward pass (no training) | Much higher on high-entropy tokens |
| T5 | ARC with a chat-wrapped prompt or `split=ctx` | GPU eval | Tests the out-of-distribution guess for ARC |

Fix ideas (more capacity or loss weight on `k_g`) only make sense if T1/T2 point there.

Forensics scripts are on the pod in `/tmp/gemmaforensics/`. Caveat: `ruler@off/native/gemma-4-31b` has two result files with the same protocol, scoring 0.015 and 0.875. The 0.875 one is the plotted value and the one used here.
