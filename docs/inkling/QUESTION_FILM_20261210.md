# Question-conditioned fixed-grid value residual

This bounded experiment did **not** improve held-out attention readout accuracy. It is not nominated for downstream QA or speed claims.

| Variant | Held-out native-query readout NMSE ↓ |
|---|---:|
| Frozen true-Mini compact mapper | 0.101248 |
| Matched learned unconditional gains | 0.101113 |
| Question-conditioned gains | 0.101387 |

The conditional variant beat the unconditional variant on 10 of 32 calibration documents. These are attention readout errors, not benchmark answer scores.

## Architecture and controlled comparison

The base is the frozen `compact-grid-query-true` mapper, using actual Mini6 features. Every request keeps the same opening and last eight tokens in every fixed block of 64; all original prefix tokens contribute through the existing Mini block features. No selector or question-dependent token routing is introduced.

For each of eight global banks, multiply the existing learned **value correction** by a scalar in `[0, 2]`. Keys, local attention caches, convolution histories, native opening and physical cache membership remain unchanged. Arithmetic is native BF16 V promoted to FP32, plus the FP32 correction times its gain, followed by one BF16 cast. Gain one reproduces the frozen mapper exactly.

The conditional model has 136 learned parameters: eight affine functions of a 16-dimensional question feature plus an intercept. The matched unconditional model learns eight constant gains using the same documents, queries, objective and regularization. Frozen Mini token embeddings and a fixed random projection produce the question feature; fitting-document statistics alone standardize it.

## Boundaries and supervision

- Training uses the existing 128 fit / 32 calibration documents and their pinned original token IDs.
- Conditioner positions come from the verified tokenizer-offset sidecar: only tokens fully contained in the user-question span. Teacher-forced continuation tokens are explicitly excluded, including on answer-query examples. Invalid or ambiguous boundaries fail closed.
- The feature averages normalized frozen Mini embedding rows for those question tokens. It reads no receiver queries, teacher K/V, generated answer, benchmark score or gold label at inference.
- Supervision uses the last two available actual Small query positions in each verified question/continuation category, balancing categories and TP ranks. The first fit document additionally replays the native attention kernel reference.
- Fit uses a linear readout-error approximation with fixed ridge strength `0.2`; calibration recomputes readouts from the actual BF16-rounded value caches. The 32 calibration documents are excluded from fitting.
- Nomination required at least a 1% calibration improvement over both frozen and unconditional controls. It failed this gate; no development answers were generated for this candidate.

## Reproduction and artifacts

Training: `scripts/inkling_question_film_fit.py`; serving arithmetic: `kvt_vllm/inkling_question_film.py`; focused checks: `tests/inkling/test_question_film.py`.

Inkling checkpoint, per-document metrics, question-token boundaries and audit:
`/home/ubuntu/quality-hillclimb-20261210/candidates/question-film-v1/`.

R2 prefix:
`r2:onetriangle-research/inkling-2/mini-to-small/quality-hillclimb-20261210/candidates/question-film-v1/`.

This tests a small scalar V-conditioning hypothesis. Its negative result does not rule out richer question-conditioned K/V residuals. The separately scheduled actual receiver-logit calibration remains unchanged.
