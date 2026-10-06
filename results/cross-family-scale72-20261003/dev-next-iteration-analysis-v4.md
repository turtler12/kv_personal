# V7 development diagnosis and next experiment

Scope: frozen development evidence only. The final set was not inspected. The independent V7 audit reports all 3,840 rows protocol-valid and the campaign scientifically rejected.

## Result

V7's lower learning rate improved long-context primary recall relative to V6, but it traded away short-context fit and did not pass. Sparse recall was 60/64, 62/64, 61/64, and 60/64 at 1K, 2K, 4K, and 8K. V6 scored 61/64, 59/64, 60/64, and 59/64; near-passing V4 scored 61/64, 61/64, 61/64, and 62/64.

V7 failed seven gates: 1K sparse recall; dense/sparse exact token-and-EOS parity; 8K sparse recall and native gap; and 8K pooled, changed-answer, and unchanged-answer wrong-source accuracy. All logits were finite and every dense and sparse request terminated, so this is not an EOS or nontermination failure.

## Error structure

V7 has 13 sparse errors across the four lengths. Two identity/question pairs fail at every length: base 3/question 7 (`purple` → `orange`) and base 6/question 6 (`green` → `orange`). Base 4/question 5 fails at 4K and 8K, and base 7/question 4 fails at 8K. The remaining three errors occur only at 1K. Twelve of the 13 wrong outputs are `orange`, evidence of a systematic mapped-cache bias rather than random decoding noise.

At 2K, both V7 errors are a subset of V6's five errors. At 4K, two of three overlap V6; at 8K, three of four overlap V6. The lower rate therefore removed several V6 errors, but the remaining failures concentrate on stable identity/question pairs.

The recorded gold-token NLL is not a top-two class margin, but it separates most failures sharply: the median sparse-error NLL is 5.26 versus 0.000082 for correct sparse cases. The 8K changed wrong-source failures have NLL 7.78 and 12.19. Small numerical perturbations are unlikely to repair those high-confidence wrong answers by themselves.

Suffix length does not identify an EOS issue. Sparse accuracy is 154/160 for 15-token suffixes and 89/96 for 16-token suffixes; dense is 154/160 and 90/96. All 256 unique dense and sparse cases terminate with finite logits.

## Dense versus sparse precision signal

There is exactly one unique dense/sparse disagreement: the 1K base 3/question 2 case. Dense predicts the correct `yellow` with gold NLL 0.699; sparse predicts `orange` with NLL 0.764. Both terminate. Dense therefore reaches 61/64 at 1K while sparse reaches 60/64, causing both the 1K quality rejection and the global parity rejection.

This proves one decision lies near a deployment-numerics boundary, but dense BF16 still scores only 60/64 at 8K and the wrong-source failures remain. Dense-versus-sparse BF16 rows cannot reveal the potentially larger difference between the unfused FP32/TF32 mapper and the folded BF16 mapper.

## Training trend

The short-context selector chose step 384 at 478/512 (93.36%) with mean gold NLL 0.252. Step 512 was 477/512 with worse NLL 0.451. V6's selected step 384 was stronger at 486/512 and NLL 0.197. Repeating the same training data for more updates is therefore not supported: performance has already flattened while NLL worsens.

Increasing residual rank from 64 to 128 is a plausible later capacity test because the errors are systematic and high-confidence. The current rows do not yet establish rank as the bottleneck, and rank would change mapper cost and require a full new training campaign.

## One bounded next experiment

Run a development-only precision diagnostic using the frozen V7 step-384 checkpoint. Evaluate all 64 questions at 1K and all 64 at 8K under both original and wrong-source contexts with these five mapper paths:

1. reference FP32;
2. optimized TF32 dense;
3. optimized TF32 sparse;
4. folded BF16 dense;
5. folded BF16 sparse, chunk size 8.

This is 1,280 diagnostic requests. Keep the checkpoint, cases, prompts, controls, and answer rules fixed; do not inspect final data. Record exact generated tokens/EOS, finite logits, gold NLL, mapper prediction drift, and paired timing, with timing labeled diagnostic rather than an acceptance benchmark.

Predeclare the decision rule: advance stable TF32 to a full paired development candidate only if it clears the existing 1K and 8K primary thresholds, the 8K pooled/changed/unchanged wrong-source thresholds, and dense/sparse exactness on this fixed matrix. The subsequent full candidate must still show positive paired 8K savings against native. If the FP32/TF32 paths retain the high-NLL errors, do not add training repeats; hand off a one-factor rank-64-to-128 campaign with V7's learning rate and all other protocol fields unchanged.

## Evidence boundary

Counts, outputs, NLLs, termination, and timing above come from V7 `paired-rows.jsonl` and the independent V7 development audit. Comparisons use the corresponding frozen V4 and V6 development rows. The precision and rank effects are hypotheses; neither has been demonstrated by these rows. No general-language capability claim follows from this synthetic recall evaluation.
