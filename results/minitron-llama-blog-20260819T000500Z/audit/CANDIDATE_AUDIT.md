# Yesterday's Llama 4B to 8B candidate audit

## Selection firewall

Selection used only ridge calibration, learned screen/validation, and disjoint three-seed confirmation artifacts. RULER, LongBench v2, and final blog-test results were excluded.

## Inventory

- Direct baseline: preserved, no fitted mapper.
- Ridge candidates: k=1, 2, and 4. The complete rows are in `candidate-audit.json`.
- Learned screen configurations: 20.
- Validation checkpoint/scale rows: 120.
- Confirmation step rows across three seeds: 12.
- Confirmation step/scale rows: 20.

## Ridge choice

| k | selection NLL | attention cosine | mapping ms | SHA-256 |
|---:|---:|---:|---:|---|
| 1 | 0.899231 | 0.826949 | 23.816 | `52a3880f12ea5907493820fa95cfc9cc766d2afa2877cb8069ffa93bcd586c50` |
| 2 | 0.953735 | 0.736491 | 17.322 | `046d76ebf43f51a55d8b2cb3caa241b73b82b26ee7db1e471fb4fca0c862702f` |
| 4 | 1.650513 | 0.386939 | 20.133 | `af8cfacd7ee8b6441244998a64fc878ad8bb368fa39f6f18eca131240cad82c9` |

Ridge k=1 wins the frozen rule: lowest selection NLL, then highest attention cosine, then mapping time. It remains the `ridge_mapped` baseline.

## Optimized learned choice

| parameter | selected value |
|---|---|
| stable name | `optimized_mapped` |
| screen arm | `s03` |
| base mode | `direct` |
| feature mode | `base` |
| residual | linear same-layer low-rank KV residual |
| rank | 8 |
| ridge k metadata | 1, used for provenance but not as the residual base |
| learning rate | 0.001 |
| schedule / minimum LR | cosine / 0.0001 |
| optimizer / KV warmup | 5 / 20 steps |
| weight decay | 1e-5 |
| checkpoint step | 120 |
| residual scale | 0.75 |
| deploy seed | 20260818, fixed by the prior final protocol |
| source checkpoint SHA-256 | `cf48109e20114b028d42df4132441dad7b7be28e8d2926fc4e17d19d148f43ca` |
| frozen packaged checkpoint SHA-256 | `08823ce07f75815d1b628eebc3a78fea910ffefb3201506938e2458de6b3e32f` |

## Confirmation evidence

| seed | direct-base KL32 | optimized KL32 | top-1 agreement |
|---:|---:|---:|---:|
| 20260818 | 0.081757 | 0.069763 | 0.853516 |
| 20260819 | 0.081757 | 0.070847 | 0.853516 |
| 20260820 | 0.081757 | 0.069397 | 0.859375 |
| **mean** | **0.081757** | **0.070002** | **0.855469** |

The winner reduced confirmation KL32 on every seed. Its mean of 0.070002 was lower than the next scale of the same rank-8 candidate (0.070272) and the best rank-16 candidate (0.070450). Rank 8 also wins the frozen size tie-breaker. The runner must therefore reproduce `base_mode=direct`; labeling or executing this checkpoint as ridge-plus-residual is incorrect.

## Prior held-out verification, not selection evidence

The earlier 64-sample final artifact verifies the reported approximate KL32 values: direct 0.200508, learned 0.181377, and ridge 0.374886. These values did not affect the choice above.
