# OPT-09 raw evidence

All files were produced on the frozen NVIDIA H200 host with PyTorch 2.8.0+cu128, CUDA 12.8, Transformers 4.57.3, the pinned Qwen3 source and target revisions, and the exact Lily mapper digest.

## Machine-readable results

- `opt09-fa3-smoke.json`: direct source-forward screen at 32 tokens.
- `opt09-fa3-long.json`: direct source-forward screen at 1,024, 8,192, and 13,350 tokens.
- `opt09-fa3-paired-long.json`: 30 alternating long-prefix output-cap-1 service pairs.
- `opt09-fa3-paired-long-decode64.json`: 10 alternating long-prefix output-cap-64 service pairs.
- `opt09-fa3-varied-long.json`: nine varied prompt lengths and contents.
- `opt09-fa3-near-limit.json`: 22,039, 26,439, and 32,439-token paired cases.
- `opt09-fa3-output-differential-100.json`: decisive 100-request differential. It contains 55 valid requests, 45 correct context-limit skips, and 8 actual generated-output mismatches.

## Reproduction scripts

- `opt09_fa3_source_probe.py`: direct SDPA versus pinned FA3 source-forward timing and numerical comparison.
- `opt09_fa3_paired.py`: alternating paired service benchmark.
- `opt09_fa3_varied.py`: varied and near-limit paired prompts.
- `opt09_fa3_top1_100.py`: broad deterministic output differential.

The API key was read only inside the H200 process from the production service environment and is not present in these artifacts.
