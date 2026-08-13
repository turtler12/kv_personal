# Forced k=4 H100 KV-cache transfer result

Date: 2026-08-09 UTC  
Run ID: `qwen3-0p6b-to-1p7b-k4-h100-20260809T181600Z`  
Forced configuration: `k_candidates: [4]`  
Source: `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`  
Target: `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`

## Verdict

**NO-GO. The complete forced k=4 experiment performed materially worse than k=1.**

The run completed all implementation, capture, fit, selection, and held-out quality
stages on one H100. It failed the quality gate, so the predeclared fail-fast workflow
did not run latency. The generated `1e12 ms` latency values are missing-data
sentinels, not measurements.

## Apples-to-apples k=1 versus k=4 comparison

The two runs used byte-identical capture and evaluation sample-ID manifests. Their
oracle, direct-injection, and target-cache reinjection results are also exactly
identical. The comparison therefore isolates the selected mapper width.

| Held-out metric | k=1 | forced k=4 | Change |
|---|---:|---:|---:|
| Next-token top-1 agreement | **61%** (95% CI 52% to 70%) | **0%** (95% CI 0% to 0%) | -61 pp |
| Top-5 overlap | 59.4% | 0.2% | -59.2 pp |
| Attention-output cosine | 0.7935 | 0.3166 | -0.4769 |
| KL from target oracle | 1.2606 | 14.0493 | +12.7888, worse |
| Prefix perplexity | 17.3496 | 5,738,823.4771 | +5,738,806.1275, worse |
| Mean floor-normalized task retention | 0.8511 | -0.0953 | -0.9464 |
| HellaSwag accuracy | 54.6% | 23.6% | -31.0 pp |
| PIQA accuracy | 70.2% | 46.4% | -23.8 pp |

The forced k=4 mapper improved attention cosine over raw direct injection from
0.1157 to 0.3166, but it made every other core quality metric worse than direct
injection. Its selection-set warning was already strong: mean NLL was 15.0175 and
mean attention cosine was 0.3292, compared with 3.9653 and 0.8286 for k=1 in the
original candidate sweep.

## Position and RoPE validation

Position handling was not the failure source. The workflow:

1. removed each checkpoint's native RoPE from source keys before fitting;
2. fit keys in position-independent content space while leaving values unchanged;
3. mapped source content-space keys using the four selected source layers;
4. applied the target checkpoint's native RoPE at the original zero-based position IDs.

Both checkpoints use `rope_theta=1,000,000`, no RoPE scaling, and a 40,960-token
maximum context. The controls passed:

| Control | Observed | Limit or expectation | Result |
|---|---:|---:|---|
| FP32 RoPE round-trip max error | 0.0000610 | numerical roundoff | PASS |
| BF16 RoPE round-trip NRMSE | 0.000453 | <= 0.001 | PASS |
| BF16 RoPE max absolute error | 0.25 | <= 0.5 | PASS |
| Position corruption max logit error | 34.75 | must be detected | PASS |
| Target-cache reinjection top-1 | equal | must be equal | PASS |

## Why this does not reproduce the paper's k=4 improvement

The earlier 61% TrustRouter result is **next-token top-1 agreement with the target
oracle**, not the paper's headline downstream-accuracy retention measure. The cited
paper did not evaluate this Qwen3 0.6B to 1.7B pair and fit its reported experiments
with 500 FineWeb-Edu sequences. This run retained the existing TrustRouter protocol
of 50 fit sequences, 25 selection sequences, and fixed ridge regularization 0.01 so
that k alone changed. The paper's percentages and this top-1 measurement are therefore
not the same metric or experimental setting.

The result does establish that simply forcing `k=4` in the current Qwen3 0.6B to
1.7B, 50-sequence linear-mapper protocol is not an improvement. A faithful paper
replication would need the paper's model pair, calibration scale, task metric, and
hyperparameters rather than only its k value.

## Execution and verification

- Hardware: NVIDIA H100 80 GB HBM3, CUDA 12.8, PyTorch 2.9.1+cu128, BF16.
- Final status: `quality_failure`, expected process exit code 1.
- Selected mapper: k=4, 947,278,096 bytes, SHA-256
  `9537328a9d632578a6eb407690204e24614c0bc12a85ea686041219eeaa79bef`.
- All 22 retained artifact checksum sidecars passed locally and on the H100.
- The canonical KV-transfer test suite passed on the H100 after completion.
- The first evaluation process was interrupted. A diagnostic-only checkpoint commit
  restarted the full workflow and completed it. The manifest records the launch
  commit `5bcacfda4109ad82d5d21d5e95405e755c3bd5a5`; the completion status records remote
  diagnostic commit `0199adb4eacd304041b8fc529c9abb0a602d13eb`.

## Retained artifacts

Compact evidence is retained in:

- `results/kv_transfer_k4_h100_20260809T181600Z/`
- `results/kv_transfer_k4_h100_20260809T181600Z/acceptance_comparison.json`
- `results/kv_transfer_k4_h100_20260809T181600Z/evaluation.json`
- `results/kv_transfer_k4_h100_20260809T181600Z/verdict.md`
- `results/kv_transfer_k4_h100_20260809T181600Z/positional_encoding.json`

The complete run, including cache shards and the 947 MB mapper, is retained on the
GPU host at:

- local disk: `/home/ubuntu/kv-transfer-local/artifacts/qwen3-0p6b-to-1p7b-k4-h100-20260809T181600Z`
- persistent NFS: `/home/ubuntu/kv/artifacts/qwen3-0p6b-to-1p7b-k4-h100-20260809T181600Z`
