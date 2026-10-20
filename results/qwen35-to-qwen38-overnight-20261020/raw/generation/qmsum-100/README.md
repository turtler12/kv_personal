# QMSum 100-item canonical scoring

Scored: 2026-10-20

The four completed QMSum generation arms were judged with the repository's canonical `qmsum-score-v1` workflow. Key facts were extracted once for all 274 evaluation items using pinned `google/gemini-2.5-flash` settings, then frozen. The 100 generated items in each arm were judged against the same key-fact file. Every arm has 100 score rows, zero missing judgments, and zero unscored rows.

| arm | deployment | key-fact recall | ROUGE-L | mean words |
|---|---|---:|---:|---:|
| native Qwen3.5-9B | native | 0.456167 | 0.197403 | 71.65 |
| stage-1 transfer | replay 2,048 | 0.180512 | 0.157943 | 68.58 |
| attention-stage-2 transfer | replay 2,048 | 0.183940 | 0.162525 | 70.58 |
| native Qwen3.8-27B | native | 0.475071 | 0.196006 | 71.90 |

Stage 2 improves key-fact recall over stage 1 by 0.003428 and ROUGE-L by 0.004582. This is far smaller than the MATH improvement and leaves stage 2 0.272227 recall below native 9B. QMSum therefore remains a major transfer failure even with a 2,048-token native replay.

`keyfacts_gemini-2.5-flash.json` has SHA-256 prefix `be9093ad7084faf9`, contains 274 items, and has 2 to 8 facts per item with mean 5.22. `SHA256SUMS` covers the frozen key facts, all generation outputs, all score files, and judge logs. The OpenRouter credential was supplied only through the scoring process environment and is not stored in this archive.
