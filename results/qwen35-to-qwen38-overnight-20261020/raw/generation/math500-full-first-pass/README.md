# MATH-500 full first-pass archive

Checkpoint: 2026-10-20 09:40 PDT

This directory contains the complete 500-item first-pass outputs and canonical `math_verify` score rows available before the preliminary-report deadline. Stage 1 completed at 10:19 PDT and was added before the final report commit.

| arm | unique rows | first-pass passes | accuracy | nonstandard rows |
|---|---:|---:|---:|---|
| native Qwen3.5-9B | 500 | 445 | 0.890 | 44 out of budget, 2 looped |
| stage-1 transfer | 500 | 242 | 0.484 | 54 out of budget, 6 without a boxed answer, 18 looped |
| attention-stage-2 transfer | 500 | 410 | 0.820 | 27 out of budget, 12 without a boxed answer, 4 looped |
| native Qwen3.8-27B | 500 | 468 | 0.936 | 27 out of budget |

The native arms were merged only after reaching 500 unique IDs. The attention-stage-2 arm was assembled from its primary run and range shards. Independently sampled overlap rows can differ despite identical model settings, so the merge uses deterministic primary-first source precedence and adds shard rows only for IDs not already present. At collection time, 45 overlapping stage-2 IDs had different sampled text. They are not double-counted and do not replace primary rows. This is disclosed because it prevents describing the union as a byte-identical-overlap merge.

`SHA256SUMS` covers every JSONL output and score file. Each result has one settings header followed by exactly 500 unique item rows. Each score file has exactly 500 rows.

Budget retries were still active when this first-pass archive was frozen. Final retry-merged scores, if completed, must be archived separately rather than replacing these files.
