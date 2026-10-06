# Length adaptation v1: valid development results, quality target not met

Llama 3.1 8B → Qwen2.5 72B sparse KV transfer reached **59/64 (92.19%) at 8K**,
versus native Qwen's **64/64**. Its median first-answer-logit time was **517.72 ms**,
versus **2180.17 ms** natively, with **76.25% paired median time saved**.
Four of 79 frozen development gates failed. The final test remains unused.

The same selected checkpoint, adaptation update 64, was used for quality and
all timings. It won the unchanged 512-question short-context selector with
496/512 answers correct and first-token NLL 0.167574. Checkpoint SHA256:
`7516199cf277d73854baf32d8c7f8dc1ca771cd3684f65726a517b17249d3174`.
Selection candidates at updates 0/32/64/96/128 scored 493/492/496/492/491 of 512.

## Quality and timing

| Context | Native | Dense transfer | Sparse transfer |
| --- | ---: | ---: | ---: |
| 1K | 63/64 (98.44%) | 63/64 (98.44%) | 63/64 (98.44%) |
| 2K | 63/64 (98.44%) | 63/64 (98.44%) | 63/64 (98.44%) |
| 4K | 64/64 (100.00%) | 61/64 (95.31%) | 61/64 (95.31%) |
| 8K | 64/64 (100.00%) | 59/64 (92.19%) | 59/64 (92.19%) |

| Context | Native (ms) | Dense (ms) | Sparse (ms) | Paired sparse savings |
| --- | ---: | ---: | ---: | ---: |
| 1K | 252.76 | 132.37 | 130.32 | 48.48% |
| 2K | 513.82 | 189.00 | 179.36 | 65.09% |
| 4K | 1039.34 | 327.62 | 286.37 | 72.44% |
| 8K | 2180.17 | 679.64 | 517.72 | 76.25% |

![Development quality](development-length-adaptation-v1-quality.png)

![Development latency](development-length-adaptation-v1-latency.png)

Dense and sparse generate exactly the same saved answer-token sequences and
recorded termination flags on every paired development case/repetition. Their
quality curves therefore overlap. Native/split-native equivalence, finite logits,
negative controls, and positive 8K paired speed savings pass.

The failed checks are changed-answer wrong-source controls at 1K and 4K (14/16,
versus the required 90%), 8K sparse accuracy (59/64, requiring at least 61/64),
and the 8K accuracy gap from native (7.8125 points, maximum 5 points).

## What changed and why the campaign continues

The prior validated V13 checkpoint trained on contexts up to 1K. This candidate
warm-started that same checkpoint, froze affine weights/normalization/layer mapping,
and trained only the existing rank-64 residual on live original/counterfactual
training pairs at 1K, 2K, 4K and 8K. It used 128 updates at LR 7.5e-6, one per
frozen training identity, with no new ridge fit or stored capture collection.
The selected update 64 had received 15/17/18/14 updates at those four lengths.
Thus these lengths are represented during adaptation, rather than unseen-length
extrapolation. This does not establish a causal length-training effect.

Compared with V13, sparse counts improved from 63/61/60/57 to 63/63/61/59, and
the dense/sparse mismatch disappeared. Millisecond timing differences between
these separate runs are not evidence of an optimizer-induced speed improvement.
Later adaptation updates reduced short-context development accuracy, so the next
predeclared experiment halves LR to 3.75e-6 while preserving the same parent,
128 updates, schedule, selection rule and every gate. See
[the next iteration plan](dev-next-iteration-analysis-v8.md).

## Scope and verification

These are **synthetic eight-record recall development results**, not a fresh-final
benchmark or evidence of general-language capability. Each length has 64 questions
from 8 shared fact sets; questions are dependent and no independent-question
confidence intervals are claimed. Actual target lengths are 1024–1031,
2048–2055, 4096–4103 and 8192–8199 tokens. The frozen development set has guided
multiple adaptive candidates; final data are reserved for subsequent accepted
independent development, and all failed outcomes remain preserved.

Each primary arm has 192 timing observations per length (64 questions × 3 balanced
repeats). Every transfer request includes fresh source prefill and cold metadata.
Native uses the same three-H100 receiver placement; transfer adds a fourth H100
for Llama/mapper work. This is per-request first-logit latency, not equal-GPU
throughput, and excludes full-answer decoding and model loading. Unrelated jobs
on GPUs 4–6 were preserved during evaluation; this is a shared-host measurement.

The independent validator reproduced the full 3,840-row paired/control product,
all five 512-row selection products, quality, paired timings and rejection.
Original-host CPU audits rehashed all five private checkpoints, verified frozen
state/placement/provenance, re-tokenized all 256 padded cases, and re-decoded all
2,560 selection plus 3,840 paired rows with the pinned target tokenizer.
The producer omits terminal EOS IDs: saved answer IDs, recorded termination flags,
and forward/cache geometry are verified, but omitted terminal IDs cannot be
recovered from these rows.

The first post-timing CPU audit failed because serialized `source_tokens` in the
inherited padded cases retained short-context counts. The repaired v2 audit keeps
those frozen bytes, binds all 256 stale IDs to the successful V13 audit, and checks
fresh token counts against every applicable raw row. No GPU result, dataset,
selection, precision or scientific acceptance rule was changed. The failed audit
and all repair receipts are preserved.

Independent audit SHA256: `01503a36264fdfbabe48b7d3630ab78455783298a3712f93604fe3a1ce02780b`.

[Independent audit](remote-evidence/length-adaptation-evaluation-v1/independent-development-validation.json),
[raw paired rows](remote-evidence/length-adaptation-evaluation-v1/development/paired-rows.jsonl),
[selection](remote-evidence/length-adaptation-evaluation-v1/development/selection.json),
[CPU audit receipts](remote-evidence/completed-length-adaptation-cpu-audits-v2-transfer-manifest.json),
[quality PDF](development-length-adaptation-v1-quality.pdf), and
[latency PDF](development-length-adaptation-v1-latency.pdf).
