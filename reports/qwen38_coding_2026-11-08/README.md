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

## Reproduction artifacts

- `pilot20/manifest.json`: exact generated campaign commands and configuration
- `pilot20/*-screen.json`: machine-readable plot inputs for each arm
- `pilot20/*-screen.csv`: tabular plot outputs for each arm
- `pilot20/summary.json` and `summary.md`: deterministic selection summary
- `humaneval100/manifest.json`: exact n=100 expansion configuration

## CowBench status

The only identifiable public benchmark named CoW-Bench is a multimodal world-model benchmark whose required outputs are generated images or videos. These Qwen text-generation endpoints cannot produce the media artifacts that benchmark scores. No separate text benchmark or repository named CowBench was present in this repository, staged object storage, or supplied context. Running a substitute would not be a valid result. An exact repository or dataset identifier is required if a different internal CowBench was intended.
