# Llama 3.1 8B → Qwen2.5 72B: quality remains unresolved

The latest independently validated diagnostic replaced the first 20 target cache layers with native Qwen K/V. It scored **482/512**, below full mapped transfer's **493/512** and native Qwen's **506/512** across the same original/swapped development requests. It rescued **one** mapped error and introduced **twelve** regressions. At original-context 8K, the hybrid scored **59/64**, versus mapped **60/64** and native **64/64**. This fixed intervention does not justify adding native prefill or promoting a hybrid serving implementation.

Both zero-source mapping and literal zero upper-cache controls scored **0/512**, despite retaining the native first 20 layers. When only the Llama source changed on the 64 changed-answer cases, **57/64** answers followed the changed source, **0/64** followed the retained original native context, and **7/64** matched neither. The transferred context remains necessary in this diagnostic; the native early context did not repair its remaining errors.

All **2,816 rows**, **1,024 baseline anchors**, tokenization, observed EOS IDs, controls, cache geometry and immutable source/checkpoint bindings passed independent checks, including an original-host CPU decoding audit. This diagnostic used full native prefill and establishes **no speed gain**. The original 79 development gates remain unchanged and the final set remains unused. Results remain synthetic recall on trained context lengths, not general-language capability.

[Diagnostic report](DIAGNOSTIC-early-layer-paired-v1-RESULTS.md), [quality PNG](diagnostic-early-layer-paired-v1-quality.png), [quality PDF](diagnostic-early-layer-paired-v1-quality.pdf), [source-dependence PNG](diagnostic-early-layer-paired-v1-source-dependence.png), [source-dependence PDF](diagnostic-early-layer-paired-v1-source-dependence.pdf), [raw rows](remote-evidence/early-layer-paired-v1/rows.jsonl), [canonical validation](remote-evidence/early-layer-paired-v1/independent-validation.json).

The most recent validated pure-transfer quality/latency benchmark remains below. The campaign is still active; the diagnostic has not changed its acceptance status.

## Most recent pure-transfer benchmark

Llama 3.1 8B → Qwen2.5 72B sparse transfer scores **60/64 (93.75%) at 8K**, versus native Qwen's **64/64**. Median time to the first answer logit is **517.02 ms** versus **2178.44 ms** natively; median paired time saved is **76.27%**. Independent validation confirms **75/79 development gates pass**. This candidate is rejected; **the final set remains unused**.

Training candidate `hardest-record-color-v1` was evaluated by `hardest-record-color-evaluation-v1`. Update **96** is the selected checkpoint for quality and timing, scoring **496/512 (96.88%)** on the frozen short-context selector. Checkpoint SHA256: `e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425`.

## Quality and latency

- **1K:** native 63/64; dense 63/64; sparse 63/64 (98.44%). Median first-logit time: native 252.53 ms, dense 131.66 ms, sparse 129.26 ms. Paired sparse savings 48.84%.
- **2K:** native 63/64; dense 64/64; sparse 64/64 (100.00%). Median first-logit time: native 513.37 ms, dense 188.38 ms, sparse 178.75 ms. Paired sparse savings 65.16%.
- **4K:** native 64/64; dense 62/64; sparse 61/64 (95.31%). Median first-logit time: native 1039.34 ms, dense 326.82 ms, sparse 285.66 ms. Paired sparse savings 72.51%.
- **8K:** native 64/64; dense 60/64; sparse 60/64 (93.75%). Median first-logit time: native 2178.44 ms, dense 678.90 ms, sparse 517.02 ms. Paired sparse savings 76.27%.

![Development quality](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/development-hardest-record-color-v1-quality.png)

![Development latency](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/development-hardest-record-color-v1-latency.png)

## What changed and what failed

The single training intervention adds a hinge margin against the strongest non-gold record-color answer. It preserves the record-order predecessor's four contexts per update and the same 1K, 2K, 4K, and 8K training coverage. The comparison therefore holds context count per update fixed relative to that predecessor, while the frozen language models and development protocol remain unchanged.

The intervention does not change sparse development behavior. Sparse answer text matches the record-order candidate for **768/768 paired observations**, with the same eight errors across 256 questions. Wrong-source output also matches for **256/256 observations**, retaining the same 11 counterfactual errors. Native output is likewise unchanged for 768/768 observations.

Dense transfer changes one unique 4K question across its three repeats and fixes that question, reducing dense errors from eight to seven. The resulting dense/sparse mismatch creates one new failed parity gate; it is not a sparse recall improvement. The prior three failed gates remain unresolved:

- Dense and sparse saved outputs differ on one 4K question across three repeats, so exact generated-token/EOS parity fails (**765/768** matches).
- On changed-answer swapped-source cases at 4K, recall remains **14/16 (87.5%)**, below **90%**.
- At 8K, sparse accuracy remains **93.75%**, below the fixed **95%** minimum.
- The 8K gap from native remains **6.25 percentage points**, above the five-point maximum.

Native/split-native checks and finite-logit checks pass. Zeroed-source and zeroed-target controls each score 0/256; no-context scores 8/256. The selected step and selector correctness are unchanged from the record-order predecessor, although the selected checkpoint hash is candidate-specific.

## Verification and limits

The strict independent validator recomputed all **3,840 paired/control rows**, **2,560 selector rows**, checkpoint selection, exact saved answer tokens and termination flags, complete pair geometry, paired latency, and all **79 gates**. The independent raw-results review compared every output with the record-order campaign. Original-host CPU audits supplied **15 proof/receipt files** covering tokenization and answer/EOS supervision, checkpoints and frozen state, hardest-record-color preparation, private-input hashes, generated-token decoding, and forward/cache geometry. All 20 evaluation artifacts were retrieved. Private training arrays, checkpoint/model payloads, frozen dataset contents, and final artifacts were not transferred.

These are adaptive synthetic eight-record recall development results. Each length has 64 dependent questions from eight shared fact sets. All 1K–8K lengths occur in training. This does not establish general-language capability, extrapolation beyond trained lengths, or fresh-final performance. Multiple candidates have used this development set; it remains selection evidence.

Latency has three balanced paired repeats per question and includes fresh Llama source prefill, translated-cache construction, and cold metadata through the first answer logit. Native Qwen uses **three H100s**, while transfer uses **four H100s**. Model loading and full-answer decoding are excluded. This is not an equal-GPU-count throughput result. The plotted values are descriptive medians without confidence bands; questions within each fact set are dependent.

The producer omits terminal EOS IDs from saved generated IDs. Recorded termination and forward/cache geometry were checked, but omitted terminal IDs cannot be recovered. Selector rows omit per-row checkpoint/stage fields; all ten selector products are hash-bound to verified checkpoints and terminal supervisor evidence at the file level.

Canonical independent audit SHA256: `47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da`. Independent raw-results review SHA256: `559014779e4317363b9be98a1f0c6bb75951acdcaa2c3b345ac2cd1d0a5c3465`.

[Independent audit](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/hardest-record-color-evaluation-v1/independent-development-validation.json), [independent raw-results review](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/hardest-record-color-evaluation-v1-independent-raw-results-review.json), [raw paired rows](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/hardest-record-color-evaluation-v1/development/paired-rows.jsonl), and [selection](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/remote-evidence/hardest-record-color-evaluation-v1/development/selection.json). PNG and PDF figures were visually checked.
