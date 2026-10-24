# Qwen2.5 3B→72B full benchmark campaign

Run date: 2026-10-24

## Design

Four arms were evaluated on identical canonical cases:

1. Qwen2.5 3B native
2. Qwen2.5 7B native
3. Frozen Qwen2.5 3B→72B KV-cache transfer
4. Qwen2.5 72B native, launched only after every transfer workload completed

The report uses 20,000 paired bootstrap resamples with seed `20261024`. No test-label tuning was performed.

## Scores

| Benchmark | n | 3B | 7B | 3B→72B | 72B | Transfer vs 3B | Transfer vs 7B |
|---|---:|---:|---:|---:|---:|---:|---:|
| HellaSwag | 500 | 0.676 | 0.662 | 0.466 | 0.822 | -0.210 | -0.196 |
| PIQA | 500 | 0.812 | 0.868 | 0.774 | 0.952 | -0.038 | -0.094 |
| ARC-Challenge | 500 | 0.830 | 0.894 | 0.256 | 0.960 | -0.574 | -0.638 |
| ZebraLogic | 200 | 0.140 | 0.290 | 0.400 | 0.445 | **+0.260** | **+0.110** |
| QuALITY | 500 | 0.678 | 0.746 | 0.692 | 0.878 | +0.014 | -0.054 |
| ContractNLI | 500 | 0.188 | 0.342 | 0.604 | 0.772 | **+0.416** | **+0.262** |
| BAMBOO PaperQA | 84 | 0.821 | 0.821 | 0.810 | 0.869 | -0.012 | -0.012 |
| LongHealth | 200 | 0.725 | 0.770 | 0.520 | 0.840 | -0.205 | -0.250 |
| LongBench v2 | 97 | 0.309 | 0.443 | 0.351 | 0.495 | +0.041 | -0.093 |
| MRCR | 293 | 0.221 | 0.287 | 0.086 | 0.302 | -0.134 | -0.201 |
| RULER | 200 | 0.967 | 0.977 | 0.057 | 0.987 | -0.910 | -0.919 |
| LoCoMo | 1,986 | 0.190 | 0.184 | 0.110 | 0.202 | -0.080 | -0.074 |

## Conclusion

The frozen transfer configuration does **not** satisfy the requested broad dominance criterion. It significantly beats both 3B and 7B on ContractNLI and ZebraLogic. It does not beat both baselines on the other ten benchmarks. Across all 5,560 paired cases, its case-weighted score is 0.348 versus 0.450 for 3B and 0.490 for 7B.

This is an honest negative result rather than a tuned win. The strongest positive results are ContractNLI and ZebraLogic. QuALITY is slightly above 3B, and LongBench v2 is nominally above 3B, but their paired 95% intervals include zero. Neither beats 7B.

## Validation and limitations

- Every benchmark has exactly the expected case count for all four arms, with no duplicate or missing case IDs.
- Native 72B was launched after all transfer result files reached their exact final counts.
- RULER used a 64-token generation cap. Truncation rates were 100% for 3B, 7B, and transfer, and 97% for 72B. The cap was identical across arms and RULER answers are scored from generated answer atoms, but this result should still be read as output-window-limited.
- LoCoMo truncation rates were 0.2% for 3B, 2.0% for 7B, 5.8% for transfer, and 3.1% for 72B.
- ZebraLogic truncation rates were 11.0% for 3B, 8.0% for 7B, 5.5% for transfer, and 4.0% for 72B.
- MRCR had no transfer, 7B, or 72B truncations. One 3B case truncated.
- Standard multiple-choice benchmarks do not use free-form generation and therefore have no generation truncation.

## Artifacts

- `q25-full.png`: paper-style score and paired-difference figure
- `q25-full.csv`: aggregate scores and paired bootstrap contrasts
- `q25-full.json`: full scored rows, aggregate results, and bootstrap metadata
