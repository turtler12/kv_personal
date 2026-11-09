# Qwen3.5-4B to Qwen3.8-27B CowText results

Date: 2026-11-09

## Scope

This is a **text-only proxy derived from CoW-Bench**, not the official media-generation benchmark. It evaluates whether a model's textual response satisfies the visual-state request described by each CoW-Bench item. Results should not be compared directly with official CoW-Bench image or video generation scores.

## Dataset

- Source: all 1,435 available CoW-Bench rows.
- Sample: deterministic 100-row subset chosen by the lowest SHA-256 values of `cowtext-v1\0` plus canonical selected text fields.
- Categories represented: 17.
- Artifact: `cowtext-eval-v1.json`.
- Artifact SHA-256: `f40151c5f2d061d7ca8359b770ff41186f00a787b5a773f484aa5546dcdd35af`.
- Input fields: category, input text, input image description, and expected output.

## Evaluation

All three arms ran through the public KVT pipeline at n=100. Responses were scored by the pinned `cowtext_judge@v1` rubric using Gemini 2.5 Flash through the requested OpenRouter integration. Scores are 0, 0.5, or 1. Confidence intervals are 95% cluster-bootstrap intervals over the 17 categories.

| Arm | Mean | 95% CI | n |
|---|---:|---:|---:|
| Qwen3.5-4B source native | 0.700 | [0.577, 0.821] | 100 |
| mapped cache `sup1k_s2_tok` | 0.475 | [0.385, 0.570] | 100 |
| Qwen3.8-27B receiver native | 0.545 | [0.426, 0.662] | 100 |

The source-native arm scored highest on this proxy. The mapped arm scored 0.225 below source native and 0.070 below receiver native. The confidence intervals overlap for mapped and receiver, while the mapped interval does not overlap the source mean.

## Acceptance evidence

- Source native: completed KVT generation, endpoint judging, aggregation, and plotting.
- Exact mapped cache: restored the exact staged map, widened generation from one GPU after OOM, completed on tensor parallel 2, then completed endpoint judging, aggregation, and plotting.
- Receiver native: completed KVT generation, endpoint judging, aggregation, and plotting.
- Both final graph CSVs contain exactly three CowText rows in source, map, receiver order.
- The final main and breakdown PNGs were rendered through `kvt.analysis.plot.draw` and visually inspected.

Raw plot artifacts are stored as `source-screen.json`, `mapped-screen.json`, and `receiver-screen.json` in this directory.
