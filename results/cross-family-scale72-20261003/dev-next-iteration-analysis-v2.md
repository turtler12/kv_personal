# Qwen2.5-72B development: next iteration after campaign-v4

Scope: campaign-v3 and campaign-v4 development artifacts only. No final outcomes were inspected. The held-out final set, inference architecture, quality gates, control gates, and paired latency gate remain frozen.

## What changed from v3 to v4

Broader training solved the main quality problem. Development checkpoint selection improved from **455/512 (88.87%)** in v3 to **483/512 (94.34%)** in v4. Sparse long-context accuracy improved from **60, 58, 58, 59 correct out of 64** at 1K, 2K, 4K, and 8K to **61, 61, 61, 62 out of 64**. Every ordinary sparse-accuracy, native-gap, parity, finite-logit, speed, and other control gate passed in v4.

The only rejection was 8K unchanged-answer `wrong_source`: **43/48 = 89.58%**, one answer below the 90% gate. The corresponding v4 rates were **45/48 at 1K, 44/48 at 2K, 44/48 at 4K, and 43/48 at 8K**. Changed-answer `wrong_source` was 15/16 at every length and passed.

The five v4 8K unchanged-answer errors were:

- base 0003 q2: yellow predicted orange;
- base 0004 q5: white predicted orange;
- base 0006 q2: red predicted green;
- base 0007 q3: black predicted blue;
- base 0007 q4: blue predicted black.

V3 also missed 5/48 unchanged answers at 8K, but only base 0003 q2 and base 0004 q5 overlap. V4 corrected three v3 errors and introduced three different ones. Thus doubling training identities changed which facts failed without improving this control's aggregate 8K rate.

Most v4 failures are not unique to 8K: base 0003 q2 and base 0004 q5 fail `wrong_source` at all four lengths; base 0007 q3 fails at all four; base 0007 q4 fails at 2K, 4K, and 8K. Only base 0006 q2 is unique to 8K. Primary sparse accuracy is highest at 8K, so the evidence does not support adding 8K-specific training as the next change.

## Training and selection trend

V4 used 128 bases at four lengths, producing 512 primary-prefix training cases and exactly one update per case. Median answer CE continued to decrease across successive 128-step windows: **0.109, 0.00586, 0.00173, 0.000126**. Development selection was non-monotonic but step 512 was clearly best: **418, 445, 467, 455, 483 correct** at steps 0, 128, 256, 384, and 512. This leaves evidence that optimization was still useful at the final checkpoint.

However, late normalized cache MSE did not improve: its median rose from **0.0945** at steps 257–384 to **0.1021** at steps 385–512. More importantly, v4 training captures and answer supervision use the original prefix only. The swapped `wrong_prefix` contexts tested by the sole failing gate are not behavioral training examples. Simply extending the same original-prefix stream may improve general accuracy, but it does not directly teach both required counterfactual behaviors: change the two swapped answers and preserve the other six.

## One next development-only iteration

Run one fresh immutable campaign with **paired original and counterfactual training for the existing 128 bases**:

- Keep the same 128 bases, four 128–1,024-token buckets, 512 optimizer steps, rank 64, learning rate, mapper, loss terms, checkpoint schedule, model placement, inference implementation, frozen development cases, and all acceptance gates.
- For each of the 512 base-length training cases, capture both `prefix` and `wrong_prefix` source/target caches. Include both capture sets in the ridge fit.
- At each shuffled optimizer step, accumulate the existing cache and answer losses for both contexts before one optimizer update. Ask all eight questions under each context, using answers derived from that context's records. Average the two context losses so the effective loss scale and learning rate do not double.
- Start ridge and AdamW from scratch. Do not resume v4 optimizer or checkpoint state.

This changes one scientific factor: every optimizer step now teaches the mapper the paired contextual intervention already represented in the frozen training data. Six questions per pair supervise invariance; two supervise sensitivity to the swapped facts. It directly targets the remaining control while retaining original-context training on every step. It avoids case-specific dev tuning, adds no final examples, and avoids unsupported long-context specialization.

Use the existing frozen development selection rule and require every current quality, control, parity, and 8K paired-savings gate to pass. Stop after development if any gate fails; evaluate final only after full development acceptance. Independently audit the completed development and final artifacts before reporting success. Paired training doubles captured contexts and supervised examples; it holds optimizer-update count, not total training compute, constant.
