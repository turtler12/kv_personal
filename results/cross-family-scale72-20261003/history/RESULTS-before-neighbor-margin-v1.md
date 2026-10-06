# Lower-LR length adaptation v2: development quality target not met

Llama 3.1 8B → Qwen2.5 72B sparse KV transfer reached **58/64 (90.63%) at 8K**, versus native Qwen's **64/64**. Median time to the first answer logit was **517.14 ms**, versus **2179.38 ms** natively, giving **76.26% paired median time saved**. Four frozen development gates failed, so the final test remains unused.

The same selected checkpoint, adaptation update 64, was used for quality and timing. It scored **498/512** on the unchanged short-context selector. Checkpoint SHA256: `baac4dc5aaf4e5df99f44b7055361e83f0336888358830777eb5c1d97005f2d3`.

## Quality and timing

| Context | Native | Dense transfer | Sparse transfer |
| --- | ---: | ---: | ---: |
| 1K | 63/64 (98.44%) | 63/64 (98.44%) | 63/64 (98.44%) |
| 2K | 63/64 (98.44%) | 63/64 (98.44%) | 63/64 (98.44%) |
| 4K | 64/64 (100.00%) | 62/64 (96.88%) | 62/64 (96.88%) |
| 8K | 64/64 (100.00%) | 58/64 (90.63%) | 58/64 (90.63%) |

| Context | Native (ms) | Dense (ms) | Sparse (ms) | Paired sparse savings |
| --- | ---: | ---: | ---: | ---: |
| 1K | 252.73 | 132.13 | 130.02 | 48.63% |
| 2K | 513.45 | 188.64 | 178.95 | 65.11% |
| 4K | 1039.41 | 326.68 | 285.86 | 72.49% |
| 8K | 2179.38 | 678.85 | 517.14 | 76.26% |

![Development quality](development-lower-lr-adaptation-v2-quality.png)

![Development latency](development-lower-lr-adaptation-v2-latency.png)

Dense and sparse produced exactly the same saved answer-token sequences and recorded termination flags. The failed gates were changed-answer wrong-source accuracy at 1K and 4K, 8K sparse accuracy below 95%, and the 8K native-to-sparse gap above five percentage points. All finite-logit, negative-control, native/split-native, dense/sparse parity, and positive 8K speed gates passed.

Lowering the adaptation learning rate from 7.5e-6 to 3.75e-6 did **not** establish an improvement. Relative to the prior validated adaptation candidate, sparse recall changed by 0, 0, +1 and -1 answers at 1K, 2K, 4K and 8K. Both candidates failed the same four gates. Cross-run millisecond differences are also not evidence of an optimizer-induced speed change.

## Scope and verification

These are adaptive **synthetic eight-record recall development results**, not a fresh-final benchmark or evidence of general-language capability. Each length contains 64 questions from eight shared fact sets, so observations are dependent and no independent-question confidence intervals are claimed.

Each primary arm has 192 timing observations per length: 64 questions × 3 paired repeats. Transfer timing includes fresh Llama prefill and cold metadata. Native uses three H100s; transfer uses those three receiver H100s plus a fourth H100 for Llama and the mapper. The measurement ends at the first answer logit and excludes full-answer decoding and model loading.

The independent validator reproduced all 3,840 paired/control rows, all five 512-row selection products, every quality/control gate, paired timing, and the scientific rejection. Original-host CPU audits rehashed all five private checkpoints, verified frozen state and provenance, re-tokenized the frozen cases, and decoded the saved generated IDs with the pinned target tokenizer. The producer omits the terminal EOS ID from `generated_ids`; the audits verify the recorded termination flag and exact forward/cache geometry, but cannot recover that omitted ID.

Independent audit SHA256: `57c78ff73758d073280deb74dca7a30a157018ea0bcbfea50ca37b5df77db805`.

[Independent audit](remote-evidence/length-adaptation-evaluation-v3/independent-development-validation.json), [raw paired rows](remote-evidence/length-adaptation-evaluation-v3/development/paired-rows.jsonl), [selection](remote-evidence/length-adaptation-evaluation-v3/development/selection.json), [quality PDF](development-lower-lr-adaptation-v2-quality.pdf), and [latency PDF](development-lower-lr-adaptation-v2-latency.pdf).

## Campaign continues

The next prospective training change is specified in [dev-next-iteration-analysis-v9.md](dev-next-iteration-analysis-v9.md). It adds a train-only preceding-record margin while keeping the frozen evaluation protocol. No final test has run. Earlier reports and failures remain preserved under this directory and history/.
