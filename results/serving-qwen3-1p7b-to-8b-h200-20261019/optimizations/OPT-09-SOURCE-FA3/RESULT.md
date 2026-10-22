# OPT-09 result: thresholded FlashAttention-3 source prefill

Status: **REJECTED_SEMANTIC_MISMATCH**
Date: 2026-10-21 PDT, 2026-10-22 UTC
Acceptance hardware: NVIDIA H200
Production baseline: OPT-08 unchanged

## Decision

Reject FA3 for the exact Lily 1.7B-to-8B production path. It produced a substantial long-context speedup, but changed deterministic generated outputs in 8 of 55 valid cases in the 100-case differential. The default-off implementation was removed before commit and the isolated candidate service was stopped.

## Direct H200 source-forward evidence

| source tokens | SDPA p50 | FA3 p50 | ratio, SDPA / FA3 | cache max error | logit max error | first top-1 |
|---:|---:|---:|---:|---:|---:|---|
| 32 | 19.694 ms | 28.042 ms | 0.702x | 3.5 | 0.1875 | equal |
| 1,024 | 18.878 ms | 27.278 ms | 0.692x | 3.0 | 0.125 | equal |
| 8,192 | 98.972 ms | 90.692 ms | 1.091x | 5.0 | 0.0625 | equal |
| 13,350 | 179.807 ms | 148.455 ms | 1.211x | 37.75 | 0.125 | equal |

The 8,192-token FA3 sample contained one 178.4 ms outlier among three measurements, but its p50 remained faster. The 13,350-token result was stable across three samples and reduced source-forward p50 by 31.352 ms.

Internal source cache and logits were not bitwise equal at any measured length. That was treated as a risk requiring an end-to-end generated-output gate, not immediate rejection by itself.

## Paired service evidence

The source backend was switched to FA3 only at query lengths of at least 8,192. The target model, Lily mapper, tokenizer, target boundary, and decode path were unchanged.

- Standard 13,351-token long prefix, output cap 1, 30 alternating pairs: exact outputs in all pairs; TTFT p50 improved from 332.841 ms to 287.949 ms, **13.49%**.
- Long fixed decode, output cap 64, 10 alternating pairs: exact outputs in all pairs; TTFT p50 improved from 335.443 ms to 306.404 ms, **8.66%**.
- Nine varied prompts from 6,859 to 17,639 tokens: exact outputs in all cases; median paired saving 35.393 ms.
- Three near-limit prompts at 22,039, 26,439, and 32,439 tokens: exact outputs in all cases; paired savings were 82.895 to 167.007 ms.

These results established a real performance opportunity but were not broad enough for promotion.

## Decisive 100-case differential

The broader test generated varied long prompts, colors, objects, lengths, and eight-token continuations. Forty-five requests exceeded the 32,768-token service limit and were correctly skipped. Of the 55 valid paired cases spanning 14,257 to 32,617 prompt tokens, 8 changed generated output:

`13, 16, 42, 49, 55, 65, 87, 95`

The mismatches changed actual text and often completion length. Examples:

- Case 13: baseline `saffron canyon`; FA3 `The verification color is saffron and`
- Case 16: baseline `The verification color is amber and the object`; FA3 `amber harbor`
- Case 49: baseline `violet quartz`; FA3 `The verification color is violet and the object`
- Case 95: baseline `The verification record 95 states that`; FA3 `The verification color is crimson and the object`

This is a 14.5% mismatch rate among valid cases. It violates the exact-output requirement even though some FA3 answers were subjectively better. Quality preference is irrelevant to this gate because the requested system must preserve Lily's output.

## Code and production disposition

- The experimental `kvt/serve.py`, `kvt/cli.py`, and focused test changes were restored to committed OPT-08.
- The isolated FA3 service on port 8004 was stopped.
- Production port 8000 remained healthy on PID 22210 with the exact frozen model, mapper, tokenizer, and template identities.
- No FA3 runtime code or dependency was committed or promoted.

## Next exact-by-construction direction

The best next source-prefill hypothesis is eliminating Transformers DynamicCache's empty-cache first-write copies without changing model arithmetic. A contiguous-only first-write adoption path could remove up to roughly 730 MiB of logical K/V copy traffic at 13,350 tokens while retaining the existing PyTorch SDPA reductions. It requires bitwise source-cache, mapped-cache, boundary-logit, and generated-token gates before service integration.
