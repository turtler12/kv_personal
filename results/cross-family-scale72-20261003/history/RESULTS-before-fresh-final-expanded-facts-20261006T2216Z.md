# Llama 3.1 8B → Qwen2.5 72B: development passes; fresh final pending

The expanded-facts candidate passes **all 79 unchanged development gates**, independently verified from the complete raw outputs and original-host CPU proofs. Sparse and dense transfer each score **250/256**, versus native Qwen **254/256**. At 8K, sparse transfer scores **61/64 (95.31%)**, with median first-answer-logit time **518.73 ms** versus native **2181.48 ms**, and **76.21% median paired time saved**. The first fresh final evaluation was launched at 2026-10-06 21:27:43 UTC; its results are pending. This is an accepted development result, not final success.

The selected mapper is expanded-facts-v1 update **512**, chosen from 0/128/256/384/512 by the frozen short-context rule: highest accuracy, then lower first-token NLL, then earliest step. It scored **499/512 (97.46%)** on that selector. The exact same checkpoint and configuration were used for quality and timing. Checkpoint SHA256: `6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2`.

## Quality and paired latency

- **1K:** native 63/64; dense and sparse 64/64. Median first-logit time: native 253.64 ms, dense 132.75 ms, sparse 130.63 ms. Paired sparse savings **48.53%**.
- **2K:** native, dense and sparse 63/64. Native 513.92 ms, dense 189.66 ms, sparse 179.98 ms. Paired sparse savings **64.96%**.
- **4K:** native 64/64; dense and sparse 62/64. Native 1040.01 ms, dense 328.00 ms, sparse 286.60 ms. Paired sparse savings **72.44%**.
- **8K:** native 64/64; dense and sparse 61/64. Native 2181.48 ms, dense 680.76 ms, sparse 518.73 ms. Paired sparse savings **76.21%**.

The 8K margin is narrow: one additional error would fail both the 95% accuracy gate and the five-percentage-point native-gap gate.

![Development quality](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/development-expanded-facts-v1-quality.png)

![Development latency](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/development-expanded-facts-v1-latency.png)

[Quality PDF](development-expanded-facts-v1-quality.pdf), [latency PDF](development-expanded-facts-v1-latency.pdf), [complete raw JSON](development-expanded-facts-v1-raw.json), [original paired JSONL](remote-evidence/expanded-facts-evaluation-v1/development/paired-rows.jsonl), [summary JSON](remote-evidence/expanded-facts-evaluation-v1/development/paired-summary.json), [selection](remote-evidence/expanded-facts-evaluation-v1/development/selection.json), [independent validation](remote-evidence/expanded-facts-evaluation-v1/independent-development-validation.json).

## Controls and validation

Dense and sparse generated IDs and recorded termination agree exactly across all paired observations. Source-zero and target-zero controls score **0/256**; no-context scores **8/256**. On all **64 changed-answer** swapped-source questions, outputs follow the changed answer. Across all 256 wrong-source questions, counterfactual accuracy is **250/256**; wrong-native scores **252/256**. Native and split-native agree. All timing logits are finite.

The independent validator checks all **3,840 paired/control rows**, **2,560 selector rows**, exact selector ranking, source/checkpoint/configuration hashes, training exclusions, complete arm/repeat/order geometry, saved outputs and termination flags, GPU placement, paired latency arithmetic and all 79 gates. Original-host CPU audits independently recheck tokenizer/answer-plus-EOS supervision, five checkpoint tensors and frozen state, all expanded preparation arrays, exclusions, generated-token decoding and forward/cache geometry. Both CPU phases exited zero. All 20 evaluation artifacts and 15 allowed CPU proof/receipt files are local; private arrays, final input cases, checkpoints and model tensors remain on the original host.

Canonical independent validation SHA256: `6f9dcd8ffad1b918bc0eb6a63e4bd72582c6496094b60ea625874796de96352b`. Validator SHA256: `7d083e0865b4da9fad9e306d3cc2d216a9ceb4e1b73ebae425e6c689730b85f4`.

## Interpretation and remaining work

These are adaptive **synthetic eight-record recall** development results. Each length has 64 dependent questions from eight shared fact sets; all 1K–8K lengths occur in training. They do not establish general-language capability, context extrapolation beyond trained lengths, or fresh-final performance. Repeated use of this development set makes it selection evidence.

Training retains 128 bases and adds 384, for 512 distinct bases, 2,048 contexts and 512 optimizer updates. Diversity, four times the predecessor's update/context count, and checkpoint-selection cadence changed together. This comparison does not isolate a causal diversity benefit.

Latency includes fresh Llama source prefill, translated-cache construction and cold metadata through the first answer logit. It uses three balanced paired repeats per question. Native Qwen occupies **three H100s**; transfer occupies **four H100s**, with identical target placement. Model loading and full-answer decoding are excluded. These descriptive medians are not an equal-GPU-count throughput result; the 192 timing observations per length are not 192 independent fact sets.

Saved generated IDs omit terminal EOS IDs. Exact saved IDs, recorded termination and forward/cache geometry were checked, but the omitted terminal ID cannot be recovered. Exact teacher-forcing EOS supervision is checked separately. Selector rows omit per-row checkpoint/stage fields; all ten products are bound to checkpoints and terminal receipts at file level.

The first disclosed fresh final evaluation of the frozen selected checkpoint is running, followed by its independent audit. No tuning or selection will use that final set. Campaign completion remains pending.

## Preserved prior outcomes

All rejected and diagnostic attempts remain intact. The previous pure-transfer candidate passed 75/79 gates and scored 60/64 at 8K. The native-early-cache diagnostic scored 482/512 versus full mapped 493/512 and native 506/512; it justified no speed claim. See the [preserved preceding report](history/RESULTS-before-expanded-facts-20261006T2125Z.md) and [diagnostic report](DIAGNOSTIC-early-layer-paired-v1-RESULTS.md) for their complete evidence and limitations.
