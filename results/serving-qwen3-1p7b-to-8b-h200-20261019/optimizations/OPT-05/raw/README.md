# OPT-05 raw H200 evidence

`opt05-compiled-features.json` is the preserved machine-readable H200 result for the rejected compiled-feature formulation.

Recorded environment:

- GPU: NVIDIA H200
- PyTorch: 2.8.0+cu128
- CUDA: 12.8
- elapsed gate run: 27.389 seconds
- tested lengths present in the artifact: 32, 1,024, 8,192, 13,350, and 32,768 tokens

The artifact records shape, stride, dtype, finiteness, bitwise equality, numerical error, first-call latency, steady-state timing, output bytes, and measured peak-allocation deltas for the key and value paths.

Decision mapping:

- key max absolute error is `0.25` at 32 and 1,024 tokens, then `2.0` at 8,192, 13,350, and 32,768 tokens
- key mean absolute error exceeds `0.001` at every reported length of 1,024 tokens or greater
- values are bitwise equal with zero recorded error
- value p50 is 1.5x to 4.3x slower than reference and adds up to 1.75 GiB
- key p50 improves at 8,192 tokens and above, but adds about 101 MiB at 13,350 and 1,272 MiB at 32,768 tokens

These measurements map to `REJECTED_SEMANTIC_MISMATCH`, with additional memory and performance rejection evidence. See `../RESULT.md` for the preregistered gate interpretation.
