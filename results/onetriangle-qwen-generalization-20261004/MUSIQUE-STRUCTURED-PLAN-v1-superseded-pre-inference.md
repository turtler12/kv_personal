# MuSiQue structured-answer replication

**Status:** frozen protocol for one disjoint development replication. This document does not revise the completed original MuSiQue metric, cases, outputs, or failed receiver-headroom gate. It authorizes only the fixed four-case format calibration before review; fresh-case execution remains conditional on that review.

## Motivation and interpretation

The complete original 64-case native run remains the primary frozen result. A post-hoc format diagnostic found that native Qwen3-32B often included a normalized reference span inside a longer response while failing full-answer exact match. Literal span presence is only a string-format diagnostic; it is not semantic accuracy, correctness, or an acceptance criterion. This replication tests one preregistered output protocol on new cases. It does not repair or replace the original result.

The prompt requires the model to reason privately and, after exactly one actual `</think>` token, emit exactly one nonempty `<final_answer>short answer</final_answer>` field and nothing else. The parser accepts surrounding whitespace only. Missing or duplicate closing-think tokens, missing or duplicate tags, text outside the field, and an empty field are retained parse failures scored as zero. Official MuSiQue normalized F1 and exact match are computed only on the extracted field.

## Frozen data and selection

The source, official scorer, Qwen3 revisions, tokenizer, session cap, sampling controls, and 4,096-token output budget are the pins in [MUSIQUE-PLAN.md](MUSIQUE-PLAN.md). The renderer still includes all provided paragraphs in source order and never truncates. The new namespace is `onetriangle-musique-structured-generalization-20261005-v1`.

Exclude all 64 IDs from `data/musique-selection.json` before ranking. After schema and full-session admission, rank each hop stratum by SHA-256 of `namespace NUL id` and select 22 two-hop, 21 three-hop, and 21 four-hop cases. The resulting 64 cases must be disjoint from the original 64. The manifest freezes the complete 2,417-row eligibility population, every selected context and annotation, exact prefix/question/query/suffix token IDs and hashes, generation seeds, the structured instruction and parser contract, and the seven-token no-context prefix before any structured model request.

Seeds are the big-endian first eight bytes of SHA-256 of `namespace NUL generation NUL id`, masked to 63 bits. Sampling is fixed at temperature `0.6`, top-p `0.95`, top-k `20`, with at most `4096` generated tokens. Every output, token ID, preparation, timing, finish reason, EOS state, truncation state, parse failure, and forward audit is retained.

## Fixed format calibration

Before any request for a new selected case, run both native arms on exactly the first four cases in the original frozen selection order. These eight requests are format development on cases whose original outputs were already observed. They do not contribute to the new quality comparison or gate. If coverage or strict parser compliance is inadequate, preserve the calibration artifact and stop; any protocol change requires a new versioned manifest and receipt before any fresh request.

Calibration uses the main worker because both native models must execute:

```bash
python demos/onetriangle-transfer/musique_structured.py \
  --manifest results/onetriangle-qwen-generalization-20261004/data/musique-structured-selection.json \
  --receipt results/onetriangle-qwen-generalization-20261004/data/musique-structured-receipt.json \
  --phase calibration \
  --base-url http://127.0.0.1:8776 \
  --tokenizer-cache /dev/shm/onetriangle-qwen-cache \
  --output results/onetriangle-qwen-generalization-20261004/musique-structured-calibration.json
```

## Fresh native comparison and gate

After calibration review, run native Qwen3-8B and Qwen3-32B on all 64 new cases. Require exactly `64 × 2 = 128` unique case-arm rows and fail closed on runtime, identity, token, seed, sampling, prefix-forward, or suffix-forward mismatches. Parser failures count toward coverage and score zero. No incomplete artifact receives an aggregate.

Compute the gate from unrounded full-precision official F1 means:

`native_32B_mean_F1 - native_8B_mean_F1 >= 0.05`.

This is a new gate on the new disjoint cases. It does not change the failed original gate. If it fails, stop before any mapped arm.

## Matched structured no-context control

As a separate optional phase, run native Qwen3-32B on the same new 64 cases with literal context `Answer the question.`. The canonical chat prefix is exactly seven pinned tokens. Query, structured suffix, sampling policy, seed, parser, and 4,096-token budget match the contextual Qwen3-32B arm exactly. This phase runs only on the dedicated control worker at `127.0.0.1:8777`, never forwards Qwen3-8B, and requires a zero source-telemetry delta. It is descriptive and cannot change the native gate.

## Conditional mapped arms

Only after the fresh native gate passes, run V4 mapped transfer on the same 64 cases with the same query, suffix, seeds, sampling, and parser. Require the exact expected mapper SHA-256, zero target-prefix forwards, complete 64-row coverage, and a pinned complete native artifact. Report mapped-minus-8B, 32B-minus-mapped, and recovered headroom without a new mapped acceptance threshold.

The natural-continuation candidate may run only after it has been selected solely by its preregistered held-out Nemotron development KL rule, never by MuSiQue outcomes. It then uses the same fresh 64 cases and a separately pinned mapper identity. V4 and the candidate must not be compared on different cases or prompts.

## Stop conditions

Stop on a manifest, receipt, tokenizer, model, mapper, query, suffix, seed, sampling, parser, forward-audit, or coverage mismatch. Preserve partial artifacts with raw rows and failures, but do not report their quality aggregate. Do not inspect or use sealed MuSiQue test data. Do not select another dataset or another format after observing this replication.
