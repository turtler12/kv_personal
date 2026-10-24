# Qwen3.5-4B -> Qwen3.8-27B, sup1k_s2_tok (v4 multichat mix), screen9 n=100: PARTIAL (2026-10-24)

Pod stopped by the user at ~08:40 UTC (credits); everything pushed to /workspace/kvt-q38 (maps, results, scores,
policy, runs; 0 files missing). Code: lily bc965ed2 (chunked mapped prefix), runner on qwen3.5-4b-q38-tok.toml.

Map: stats c2244ba0 (tok, 306 GB, NOT pushed: deletable cache), stage-1 held-out NRMSE pooled .385,
stage 2 early stop at 215, best held-out KL .0789 @ 195 (step 0: .323); map dir maps/qwen3.5-4b__qwen3.8-27b/bde6c40991a72115.

| eval | 4B native | map 4B->27B | 27B native | 27B no context |
|---|---|---|---|---|
| DevEval | .38 | .42 | .49 | .23 |
| RULER | .86 | .82 | .90 | .02 |
| MRCR | .78 | (n=2) | .82 | .01 |
| LoCoMo | .41 | .39 | .52 | .12 |
| ARC | .48 | .49 | .61 | - |
| QuALITY | .79 | .80 | .86 | .39 |
| LongBench v2 | .39 | not run | .52 | .29 |
| MATH-500 | .94 | .95 | .96 | - |
| ZebraLogic@on | .57 | .80 | .91 | - |

Point means on each eval's first 100 answered items (D29); no paired CIs yet. 27B generate natives on OpenRouter
deepinfra bf16 (D40), choice natives local hf (D41).

Remaining: mapped MRCR (98 items) + LongBench v2 (first GPU run of bc965ed2's chunked prefix at ~256k), MRCR
prefix-only (<= 12 tokens) counts vs qonly, the pair plot + by-length plot into final_plots/; then 2B -> 27B.
Resume: restore /workspace/kvt-q38 to the hot root, then `kvt run configs/pipelines/qwen3.5-4b-q38-tok.toml --takeover --replan`.
