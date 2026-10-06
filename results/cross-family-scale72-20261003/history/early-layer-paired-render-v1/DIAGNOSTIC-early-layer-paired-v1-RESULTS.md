# Fixed early-layer paired-cache diagnostic

Across 512 original/swapped requests per arm: native **506/512**, mapped **493/512**, and the fixed early-native hybrid **482/512**.

With the native early context retained, zero-source mapping scores **0/512**; literal zero upper target cache scores **0/512**.

This is a diagnostic using full native prefill. It establishes no serving-speed improvement or accepted pure-transfer candidate. It does not alter the original 79 gates, and the final set remains unused.

![Recall and controls](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/diagnostic-early-layer-paired-v1-quality.png)

![Source dependence](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/diagnostic-early-layer-paired-v1-source-dependence.png)

## Per-length observations

- 1K original: native 63/64; mapped 63/64; early-native hybrid 62/64; zero-source hybrid 0/64; native-early-only 0/64. Hybrid rescues 0 mapped errors and introduces 1 regressions.
- 1K swapped: native 63/64; mapped 62/64; early-native hybrid 61/64; zero-source hybrid 0/64; native-early-only 0/64. Hybrid rescues 0 mapped errors and introduces 1 regressions.
- 2K original: native 63/64; mapped 64/64; early-native hybrid 60/64; zero-source hybrid 0/64; native-early-only 0/64. Hybrid rescues 0 mapped errors and introduces 4 regressions.
- 2K swapped: native 63/64; mapped 61/64; early-native hybrid 60/64; zero-source hybrid 0/64; native-early-only 0/64. Hybrid rescues 0 mapped errors and introduces 1 regressions.
- 4K original: native 64/64; mapped 61/64; early-native hybrid 60/64; zero-source hybrid 0/64; native-early-only 0/64. Hybrid rescues 0 mapped errors and introduces 1 regressions.
- 4K swapped: native 63/64; mapped 61/64; early-native hybrid 60/64; zero-source hybrid 0/64; native-early-only 0/64. Hybrid rescues 0 mapped errors and introduces 1 regressions.
- 8K original: native 64/64; mapped 60/64; early-native hybrid 59/64; zero-source hybrid 0/64; native-early-only 0/64. Hybrid rescues 1 mapped errors and introduces 2 regressions.
- 8K swapped: native 63/64; mapped 61/64; early-native hybrid 60/64; zero-source hybrid 0/64; native-early-only 0/64. Hybrid rescues 0 mapped errors and introduces 1 regressions.

## Source-only swap

- 1K changed answers: 0/16 match the retained native/original context; 14/16 match the changed Llama source; 2/16 match neither.
- 2K changed answers: 0/16 match the retained native/original context; 14/16 match the changed Llama source; 2/16 match neither.
- 4K changed answers: 0/16 match the retained native/original context; 14/16 match the changed Llama source; 2/16 match neither.
- 8K changed answers: 0/16 match the retained native/original context; 15/16 match the changed Llama source; 1/16 match neither.

## Rescues and regressions against the mapped baseline

- Native first 20 + mapped last 60: 1 rescued errors and 12 newly wrong answers, across the same 512 original/swapped requests.
- Same native first 20 + zero-source mapping: 0 rescued errors and 493 newly wrong answers, across the same 512 original/swapped requests.
- Native first 20 + zero upper cache: 0 rescued errors and 493 newly wrong answers, across the same 512 original/swapped requests.

## Verification and limits

Independent validation checked all 2,816 rows, 1,024 native/mapped reference anchors, exact outputs, actual terminal EOS IDs, cache geometry, tokenization, controls, placement and original-host provenance. The displayed counts are recomputed from hash-bound rows and compared with the independent audit.

The intervention uses native paired K/V at target layers 0–19 and mapped K/V at layers 20–79, with fresh cache clones per request. It retains the selected hardest-record-color step-96 checkpoint, BF16 configuration and source GPU0 / target GPUs1–3 placement. No training or checkpoint selection occurs.

Native early layers introduce a second context path. Recall under source-zero/native-early-only or preference for the retained native context during source-only swaps must be reported as native assistance, not improved transfer. A joint cache intervention does not uniquely identify a defective mapper layer.

These are adaptive synthetic eight-record recall observations. Each length has eight shared fact sets with eight dependent questions; all 1K–8K lengths occur in training. No fresh-final, general-language, causal length-generalization or serving-speed conclusion follows. Plots show descriptive counts without confidence intervals. No partial-prefill runtime was implemented or timed.

Checkpoint SHA256: `e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425`. Audit SHA256: `a86be4c7551b1fc1720ddeea10394ebecf304bbfc063af542ba6560915acfc11`.

[Independent audit](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/early-layer-paired-v1/independent-validation.json); [raw rows](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/early-layer-paired-v1/rows.jsonl).
