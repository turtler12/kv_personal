# Public benchmark results: Llama 8B → Qwen 72B

Completed October 12, 2026 UTC (October 11 Pacific). **The existing mapper does
not preserve useful answer quality on these public tasks.** Earlier 97.27%
synthetic recall accuracy did not generalize here. This result applies to the
frozen step-512 checkpoint and adapted prompts tested, not all possible KV
translation methods.

## Fresh results

Each comparison uses identical selected questions. Scores below are
**native Qwen 72B / mapped Llama 8B → Qwen 72B / Qwen 72B without document**.
Runtime failures count as zero; capped answers remain scored and are reported.

- **LongBench v1 QASPER, 32 questions:** 46.87 / **9.85** / 9.38 token F1.
  Mapped: zero runtime errors; four generation caps (128 tokens).
- **LongBench v1 HotpotQA, 26 questions:** 69.05 / **0.81** / 41.44 token F1.
  Mapped: eight runtime errors; 16 of the 18 generated answers hit the 32-token cap.
- **LongBench v2, 32 questions:** 25.00% (8/32) / **0%** / 31.25% (10/32)
  under the frozen strict complete-answer parser. Mapped: 14 runtime errors;
  all 18 generated outputs invalid, with 17 reaching the 32-token cap.

The LongBench v2 native comparison is sensitive to answer formatting:
16 native outputs were rejected for not consisting solely of an answer label
or a short answer phrase, and nine hit the output cap. A **post-hoc diagnostic**
accepting an unambiguous initial A–D label followed by whitespace/punctuation
raises native to **46.875% (15/32)**; mapped remains **0/32**, and no-context
remains 10/32. This diagnostic is separate from the frozen primary score.
These are adapted, length-filtered pilots, not official full leaderboard scores.

## What failed

All 22 runtime failures occurred in token alignment before learned translation:
17 in source-tokenizer offsets and five in target-tokenizer offsets. A CPU
reproduction recovered the offending spans for every failure. Real Unicode
text can produce overlapping character spans that the aligner rejects. For
example, Qwen tokenized the space plus `Š` with spans `[18059,18061]` and
`[18060,18061]`. Exact duplicate spans are allowed; these unequal overlapping
spans are not. See `offset-diagnostics.json`.

Alignment is not the only problem: QASPER had no runtime failures, yet mapped
F1 was only 9.85, and 27/32 mapped outputs were `unanswerable` (with optional
punctuation). Other tasks produced repetitive box/color language unrelated to
the questions. This is evidence consistent with specialization to the synthetic
training task. Fixing offsets alone would not establish general QA quality.

## Timing and scope

Successful-request median instrumented first-logit times, native → mapped:

- QASPER: 1,011.75 → 336.30 ms; median paired ratio 3.26×, 32 pairs.
- HotpotQA: 1,437.07 → 366.48 ms; median paired ratio 3.66×, 18 pairs.
- LongBench v2: 7,487.03 → 1,654.41 ms; median paired ratio 4.62×, 18 pairs.

Native medians cover all selected cases; mapped medians exclude execution
failures. Paired ratios use only cases with both timings. These numbers do not
establish a useful speed/quality tradeoff given the answer failures. Mapped
timing includes fresh source prefill and transfer, but excludes model loading,
HTTP transport, and scheduling. Models were resident on four H100s: source on
one and target on three. This is neither a serving SLA nor an equal-GPU cost claim.

QASPER and HotpotQA use full documents admitted within an 8,192-token formatted
input-plus-output budget under both tokenizers. LongBench v2 target prompts
range from 10,162 to 30,469 tokens and test extrapolation beyond 8K training.
No documents were truncated. Selection was frozen before inference; no weights,
alignment implementation, or prompts were tuned using these outcomes.

## Previously requested same-family results

**Llama 8B-guided Llama 70B:** the historical system selects text and builds
native target KV, with source-choice blending. It is not learned KV translation.

- HELMET / InfiniteBench LongQA: native 45.85% (105/229), selected-context
  system 59.83% (137/229). Official 10-token greedy audit.
- LongBench v2 clean2 holdout: native 28.33% (17/60), selected-context system
  33.33% (20/60). Constrained A–D scoring; a small selected subset.

**Qwen3 8B → Qwen3 32B:** no completed LongQA or LongBench-v2 result was found.
Its separate 32-question QASPER validation diagnostic yielded native 42.57 F1
versus mapped 23.57 F1. This is not the LongBench QASPER test set.

Historical sources: `../benchmark-quality-latency-20261006/README.md` and
`../onetriangle-qwen-generalization-20261004/QASPER-RESULTS.md`.

## Verification and reproducibility

- Evaluator: `../../research/public_cross_family_benchmark.py`; protocol in
  `PROTOCOL.md`; frozen model/data/checkpoint/code identities in
  `evidence/prepared-final/manifest.json`.
- All 90 frozen cases and 270 expected unique arms were recorded, including
  errors; case hashes and result bindings verified independently.
- Six native-versus-split controls passed cache-length, finite-logit, token
  boundary and KL checks. Maximum KL: 0.000564707 nats, threshold 0.01.
  All six also had identical greedy output IDs; logits were not bit-exact.
- All 68 successful mapped traces process only the target query suffix,
  then single tokens; none prefills target document context.
- Independent F1/strict-MCQ recalculation matched all published scores,
  errors, caps and completion counts. Local evaluator recomputation exactly
  matched the GPU report (`recomputed-report.json`).
- Targeted harness and existing runtime tests: 63 passed. Compilation and
  lint checks passed before the frozen run.
- Evidence archive SHA-256:
  `0e96509be31c3453ec90df52765c8dd471841d45983ade30d50c11d86da78bfd`.
  All 19 member hashes in `evidence/evidence-sha256.json` verified locally.
- Final scored run exited zero; all four GPUs were empty/idle afterward.
  Temporary restricted transfer key and source-host authorization were removed.
- A data-only preparation retry and an initial Pillow import failure are
  retained in evidence. Neither produced scored benchmark predictions.

Raw predictions: `evidence/evaluation-v2/predictions.jsonl`.
Machine report: `evidence/evaluation-v2/report.json`.
Official LongBench reference:
https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench
