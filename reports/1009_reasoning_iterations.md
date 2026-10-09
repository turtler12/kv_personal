# Reasoning with KV transfer (1.7B → 8B, Qwen3 thinking on): iteration log (2026-10-09/10)

Goal: A→B with reasoning at ≈ A-native accuracy. Dev set: ZebraLogic (mc_mode, Medium+Large, one question per puzzle),
first 64 items in `kvt.reason_benches` order; context ~330 tokens; 8192-token thinking budget; sampled (t 0.6 / p 0.95 /
k 20). Harness: `kvt/reason.py` (StaticCache + grouped-query decode attention + CUDA graphs; loop diagnostic: tail block
repeated ≥3×, stops the row, scored wrong; loops are never a training signal).

## Baselines (before iterations)
| arm | acc | finished | notes |
|---|---|---|---|
| B native (8B) | .875 (48) | .88 | |
| A native (1.7B) | .583 (48) | .65 | **target** |
| B question-only | .146 (48) | 1.00 | floor |
| A→B ridge 200×16k (FineWeb) | .109 (64) | .58 | hallucinates clues |
| A→B Recolor+calib 200×16k (FineWeb) | .016 (64) | .17 | hallucinates clues, loops |

## Iterations
