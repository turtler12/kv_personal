# Llama 3.1 8B → Qwen2.5 72B: fresh final passes all 79 gates

The frozen expanded-facts candidate passes **all 79 unchanged gates on the completed fresh final**, independently verified from raw results and original-host CPU proofs. Dense and sparse transfer each score **249/256 (97.27%)**, versus native Qwen **256/256**. At 8K, sparse transfer scores **61/64 (95.31%)**, with median time to the first answer logit **518.47 ms** versus native **2181.84 ms**, and **76.23% median paired time saved**. Transfer uses **four H100s**; the native baseline uses **three**.

The exact same mapper checkpoint, expanded-facts-v1 update **512**, supplies both quality and timing. It was selected before final evaluation from updates 0/128/256/384/512 by the frozen development selector: highest accuracy, then lower first-token NLL, then earliest step. Its selector score was **499/512 (97.46%)**. No checkpoint selection, tuning, or retry used final outcomes. Checkpoint SHA256: `6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2`.

## Fresh-final quality and paired latency

- **1K:** native **64/64**; dense and sparse **63/64 (98.44%)**. Median first-logit time: native **252.65 ms**, dense **132.96 ms**, sparse **130.60 ms**. Paired sparse savings **48.30%**.
- **2K:** native **64/64**; dense and sparse **63/64 (98.44%)**. Median first-logit time: native **513.75 ms**, dense **188.96 ms**, sparse **179.32 ms**. Paired sparse savings **65.11%**.
- **4K:** native **64/64**; dense and sparse **62/64 (96.88%)**. Median first-logit time: native **1039.33 ms**, dense **327.47 ms**, sparse **286.04 ms**. Paired sparse savings **72.46%**.
- **8K:** native **64/64**; dense and sparse **61/64 (95.31%)**. Median first-logit time: native **2181.84 ms**, dense **680.85 ms**, sparse **518.47 ms**. Paired sparse savings **76.23%**.

Each length has 64 questions and 192 primary-arm timing observations from three balanced paired repeats per question. Paired savings are the median of matched case/repeat percentage savings. At 8K, one additional error would fail both the 95% accuracy minimum and the five-percentage-point gap limit.

![Fresh-final quality](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/fresh-final-expanded-facts-v1-quality.png)

![Fresh-final latency](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/fresh-final-expanded-facts-v1-latency.png)

[Quality PNG](fresh-final-expanded-facts-v1-quality.png), [quality PDF](fresh-final-expanded-facts-v1-quality.pdf), [latency PNG](fresh-final-expanded-facts-v1-latency.png), [latency PDF](fresh-final-expanded-facts-v1-latency.pdf). Root's separate [visual review](fresh-final-expanded-facts-v1-visual-review.json) passed for both PNGs and rendered PDFs.

## Controls and independent checks

Dense and sparse saved generated IDs, answer text, correctness, and recorded termination agree across **768/768** paired observations. Native and split-native also agree. Source-zero and target-zero score **0/256**; no-context scores **44/256 (17.19%)**. All **256** final questions have changed counterfactual answers: wrong-source follows the changed answer on **250/256**, and wrong-native on **256/256**; both score **0/256** against the original answer. There is no unchanged-answer final stratum. All timing logits are finite.

The fresh final contains **64 held-out bases × four lengths**, with **one question per base per length**, for 256 questions. The same base recurs across lengths, so those 256 questions and repeated timings are not independent fact sets. The original-host CPU audit verifies all **128 original/counterfactual factual identities** belong to the test split, with **zero overlap** with train/dev/warmup identities or historical exclusions. It also checks tokenization, **512 answer-plus-EOS supervision pairs**, exact generated-answer decoding, and arm-specific forward/cache geometry. Final input cases and private token arrays were not exported.

The local strict validator reproduces all **3,840 paired/control rows**, output and checkpoint provenance, quality/latency arithmetic, and all 79 gates without reading private final cases. GPU and CPU terminal receipts both report exit zero. The [independent delivery review](remote-evidence/independent-final-delivery-review-v1.json) also passes. The omitted terminal EOS ID remains a limitation: saved IDs exclude that token, so checks establish recorded termination and forward/cache geometry, while the omitted terminal ID itself cannot be recovered. Teacher-forcing EOS supervision is checked separately.

## Scope and timing boundary

This is **synthetic eight-record recall**. All **1K, 2K, 4K, and 8K lengths occur in training**; the final result does not establish context extrapolation or general-language capability. It supports performance on these held-out factual identities under the frozen protocol.

Latency includes fresh Llama source prefill, translated-cache construction, and cold metadata through the first answer logit. Model loading and full-answer decoding are excluded. Serving uses BF16 models with identical receiver placement; the extra transfer GPU hosts the source and mapper. The medians are descriptive first-logit latency results, with no equal-GPU-count throughput claim.

Expanded training retains 128 bases and adds 384, for **512 distinct bases**, **2,048 contexts**, and **512 optimizer updates**. Training diversity, the **4× update/context budget and associated compute**, and checkpoint cadence changed together. This comparison does not isolate a causal diversity benefit. The identity registry read held-out dev/test file bytes to project stored exclusion identities; those identities excluded training overlap, and held-out outcomes were not used for generation or selection.

## Development and preserved attempts

Before final admission, the selected candidate passed all **79 development gates**: dense and sparse scored **250/256**, versus native **254/256**; 8K sparse scored **61/64**, with **76.21%** paired savings. Development used eight shared fact sets per length and was reused adaptively across candidates, so it remains selection evidence. [Development quality PNG](development-expanded-facts-v1-quality.png), [quality PDF](development-expanded-facts-v1-quality.pdf), [latency PNG](development-expanded-facts-v1-latency.png), [latency PDF](development-expanded-facts-v1-latency.pdf), [raw JSON](development-expanded-facts-v1-raw.json), and [independent audit](remote-evidence/expanded-facts-evaluation-v1/independent-development-validation.json) remain available.

Earlier rejected and diagnostic attempts remain intact. The preceding hardest-record-color transfer candidate passed **75/79 gates**, with **60/64 at 8K**. The native-early-cache diagnostic scored **482/512**, below mapped **493/512** and native **506/512**, and justified no speed claim. See the [preserved pre-final report](history/RESULTS-before-fresh-final-expanded-facts-20261006T2216Z.md), [earlier report](history/RESULTS-before-expanded-facts-20261006T2125Z.md), and [diagnostic report](DIAGNOSTIC-early-layer-paired-v1-RESULTS.md).

## Complete evidence

[Complete raw JSON](fresh-final-expanded-facts-v1-raw.json) contains all 3,840 rows in saved order, the actual summary and provenance, canonical validation, CPU proof, selected checkpoint record, terminal receipts, and source hashes. Its rows round-trip byte-for-byte to the [original JSONL](remote-evidence/expanded-facts-fresh-final-v1/final/rows.jsonl). [Summary](remote-evidence/expanded-facts-fresh-final-v1/final/summary.json), [provenance](remote-evidence/expanded-facts-fresh-final-v1/provenance.json), [canonical final validation](remote-evidence/expanded-facts-fresh-final-v1/independent-final-validation.json), and [original-host CPU proof](remote-evidence/expanded-facts-fresh-final-v1/audits-v1/final-cpu-audit.json) are also linked separately.

- Raw delivery SHA256: `b907da15aeba8036cc7acb34a7fff569c4a032a8ef59172cba85d30f712c8f29`.
- Original rows SHA256: `6a18d671b876d7748d81e20144592398f413b825f15e0e79344659987d2c4177`.
- Canonical final validation SHA256: `95ed1757972c13601fe4544726913eb216619ad412a553c92d5b09138a243ca9`.
- Final validator SHA256: `be5ee0037018ee12b050e398e06d5055eaa6ebf1af190ae17e3cc716f6e5640e`.
