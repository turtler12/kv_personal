# Reasoning with KV transfer (1.7B → 8B, Qwen3 thinking on): iterations and findings (2026-10-09/10)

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

### Iteration 0: what fails (independent reader, 96 transfer traces + 48 per native arm)
- **No harness bug; the context gets through, the relations do not.** Transferred traces state the right number of
  houses in 100% (question-only: 6%), recall attribute values absent from the options (HeteroFold .69, ridge .34,
  question-only .01), and quote clue 1 verbatim (HeteroFold .80, ridge .20). Prompt/split token counts identical to B.
- **Verbatim clue recall by clue position** (≥60% of a clue's 4-grams appear in the thinking):

  | arm | first | early | late | last | invented clue numbers | re-check phrases / trace | finished |
  |---|---|---|---|---|---|---|---|
  | B native | .50 | .44 | .36 | .40 | 0 | 2.0 | .88 |
  | A native | .46 | .45 | .45 | .46 | 0 | 2.4 | .65 |
  | A→B HeteroFold | .80 | .52 | .30 | .24 | 6 | 31 | .18 |
  | A→B ridge | .20 | .04 | .02 | .01 | 125 | 28 | .61 |
  | B question-only | 0 | 0 | 0 | 0 | 26 | 0.4 | 1.00 |

  Natives recall every clue position equally; HeteroFold's recall decays with position (gist + the first clues),
  ridge keeps "which values exist" but invents the relations (templated clues, the classic Einstein riddle in 10/96).
  Both then notice the inconsistency ("typo", "not part of the problem") and re-check endlessly (≈30 re-check phrases
  per trace vs ≈2 native) until the budget runs out -- degenerate re-reading, not exact token loops (2-3%).
- Early transfer numbers were on the SHORTEST puzzles (the harness length-sorted items, so a partial run was biased);
  on the 24 items common to all arms: B .958, A .792, Bq .167, ridge .125, HeteroFold .000. Fixed: items now run in
  their hashed order (length-sorted only within 4-batch windows).
- **Principle for the iterations:** the mapped prefill must retain the information B actually READS during reasoning
  (exact clue relations at every position), not just the distributional gist that next-token prediction on FineWeb
  rewards. A cheap proxy for that is the per-clue verbatim recall above / the held-out KL on B's own reasoning traces.
- **Harness check (identity control):** 8B→8B through the exact identity mapper (`ridge@identity-control`) on the
  same split-prefill/bridge/static-cache path: **.781** vs 8B native .844 (n=32, sampling noise; 0 loops). The pipeline
  is sound; the failure is the maps.
