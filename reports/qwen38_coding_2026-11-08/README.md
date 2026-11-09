# Qwen3.5-4B to Qwen3.8-27B coding benchmark campaign

Run date: 2026-11-08 PST (2026-11-09 UTC)

## Configuration

- Pair: `qwen3.5-4b__qwen3.8-27b`
- Exact map: `sup1k_s2_tok`
- Map artifact digest directory: `bde6c40991a72115`
- Pilot size: 20 deterministic examples per benchmark
- Selected expansion: HumanEval, 100 deterministic examples
- Arms:
  - source: native Qwen3.5-4B on Hugging Face weights
  - mapped: Qwen3.5-4B prefill mapped into Qwen3.8-27B
  - receiver: native Qwen3.8-27B through its pinned OpenRouter endpoint

## Pilot results

| benchmark | source | mapped | receiver | mapped-source | mapped/receiver |
|---|---:|---:|---:|---:|---:|
| BigCodeBench | 0.5000 | 0.5500 | 0.5500 | +0.0500 | 100.0% |
| HumanEval | 0.7500 | 0.9500 | 0.9500 | +0.2000 | 100.0% |
| MBPP | 0.7000 | 0.7500 | 0.8000 | +0.0500 | 93.8% |

HumanEval was selected because it had the largest mapped-versus-source gain in the pilot.

## HumanEval n=100 results

| source | mapped | receiver | mapped-source | mapped/receiver |
|---:|---:|---:|---:|---:|
| 0.7700 | 0.9000 | 0.9600 | +0.1300 | 93.8% |

The exact mapped-cache arm improves pass@1 by 13 percentage points over the 4B source model and retains 93.8% of the native 27B receiver score. Generation resumed from checkpoints and completed with tensor parallelism across two H100s. Tensor parallel degree is a speed-only setting and does not alter artifact keys.

## Reproduction artifacts

- `pilot20/manifest.json`: exact generated campaign commands and configuration
- `pilot20/*-screen.json`: machine-readable plot inputs for each arm
- `pilot20/*-screen.csv`: tabular plot outputs for each arm
- `pilot20/summary.json` and `summary.md`: deterministic selection summary
- `humaneval100/manifest.json`: exact n=100 expansion configuration
- `humaneval100/summary.json` and `summary.md`: n=100 score summary
- `humaneval100/*-screen.json` and `*-screen.csv`: machine-readable n=100 outputs

Integrity audit: the pilot source and receiver plot files were regenerated
through the original n=20 campaign after the first package was found to contain
their later n=100 HumanEval plots. The repaired JSON and CSV files match the
live project runner outputs. All pilot and n=100 sample counts and means were
then checked against their summaries.

## CowBench status

The only identifiable public benchmark named CoW-Bench is a multimodal world-model benchmark whose required outputs are generated images or videos. Qwen3.8-27B can consume visual inputs through OpenRouter but returns text only, and the exact Qwen3.5-4B endpoint is absent from the current OpenRouter catalog. No separate text benchmark or repository named CowBench was present in this repository, adjacent workspaces, prior sessions, or supplied object storage. Running a substitute would not be a valid result. See `cowbench-discovery.md` for the complete discovery record and remaining unblockers.
