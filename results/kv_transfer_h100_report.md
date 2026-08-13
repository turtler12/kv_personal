# H100 Qwen3 KV-cache transfer result

Date: 2026-08-09 UTC  
Run ID: `qwen3-0p6b-to-1p7b-h100-20260809T084345Z`  
Final harness commit: `b527f6d` (`fix: validate KV transfer on H100`)  
Source: `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`  
Target: `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`

## Verdict

**NO-GO for accurate cache transfer with the current 50-sequence linear mapper.**

One H100 was more than sufficient to execute the experiment. The implementation,
compatibility, self-cache, corruption, capture, fitting, serialization, perplexity,
direct-injection improvement, and task-retention gates passed. The mapped transfer
failed the deciding next-token agreement gate at **61% versus the required 80%**.
The fail-fast plan therefore correctly skipped formal latency acceptance testing.

## H100 environment actually exercised

| Item | Observed |
|---|---|
| GPU | 1 NVIDIA H100 SXM5, 80 GB HBM3, 81,559 MiB reported |
| Driver | 580.105.08 |
| PyTorch | 2.9.1+cu128 |
| CUDA runtime | 12.8 |
| BF16 | Supported and exercised |
| OS | Ubuntu 22.04, Linux x86-64 |
| CPU | 26 vCPU |
| RAM | 221 GiB |
| Local free disk at doctor | 2,697 GiB |
| Highest observed evaluation residency | about 6.96 GiB GPU memory |
| Doctor | PASS, with the expected warning that latency gates were calibrated for L40S |

The isolated H100 environment passed all **91 KV-transfer tests**. Ruff formatting,
Ruff lint, strict Pyright, and shell syntax validation passed on the final local code.
The actual root TrustRouter environment also passed **362 tests**, with 23 existing
hardware or optional-integration skips.

## Correctness controls

| Check | Observed | Result |
|---|---:|---|
| Model/tokenizer/cache compatibility | no incompatibility reasons | PASS |
| Serialized target-cache versus live cached decode max logit error | 0.0 | PASS |
| Full-prefill versus BF16 cached-decode NRMSE | 0.012618, limit 0.05 | PASS |
| Full-prefill versus cached-decode top-1 | equal | PASS |
| Layer corruption detected | max logit error 38.25 | PASS |
| Head corruption detected | max logit error 35.75 | PASS |
| Position corruption detected | max logit error 34.75 | PASS |
| FP32 RoPE round-trip max error | 0.0000610 | PASS |
| BF16 RoPE round-trip NRMSE | 0.000453, limit 0.001 | PASS |
| Mapper serialization | byte-deterministic for k=1,2,4 | PASS |

The cache save and reload path was bit-exact. The 0.375 maximum logit difference
between full BF16 prefill and incremental cached decode came from the model's own
SDPA execution path, not serialization. Its normalized error was 0.012618, its top-1
token was unchanged, and the saved cache reproduced the live cached decode exactly.

## Fitting and selection

The run captured 50 training sequences and 25 disjoint selection sequences. It fit
`k={1,2,4}` and selected `k=1` using the predeclared selection rule.

| k | Mean selection NLL | Mean attention cosine | Mean map time |
|---:|---:|---:|---:|
| 1 | 3.9653 | 0.8286 | 14.73 ms |
| 2 | 4.3455 | 0.7027 | 14.85 ms |
| 4 | 15.0175 | 0.3292 | 14.84 ms |

The map-time values above are selection diagnostics. They are not the synchronized
50-warmup, 100-repetition latency acceptance benchmark.

## Held-out behavior

| Variant | Perplexity | KL from oracle | Next-token top-1 | Attention cosine | HellaSwag | PIQA |
|---|---:|---:|---:|---:|---:|---:|
| Target full-prefill oracle | 15.2157 | 0.0000 | 100% | 1.0000 | 59.4% | 74.0% |
| Target-cache reinjection | 15.2119 | 0.000878 | 99% | 0.99993 | 58.8% | 74.0% |
| Direct source-cache injection | 44.2169 | 7.9755 | 2% | 0.1157 | 36.6% | 60.0% |
| Learned mapped transfer, k=1 | 17.3496 | 1.2606 | **61%** | 0.7935 | 54.6% | 70.2% |

Additional gates:

- mapped/oracle perplexity ratio: **1.1402**, passed the 1.25 limit;
- mapped improvement over direct KL: **6.7149**, passed;
- mapped improvement over direct perplexity: **26.8673**, passed;
- mapped improvement over direct attention cosine: **0.67785**, passed;
- mean floor-normalized task retention: **0.8511**, passed the 0.80 floor;
- mapped rollout collapse rate: **98%**, versus 82% for the oracle;
- mapped next-token agreement: **61%**, failed the 80% requirement.

The rollout label is deliberately conservative. A rollout is flagged when it shares
fewer than eight initial tokens with the oracle or when more than half of its tokens
are repetitions. The repetition rule also flags 82% of the oracle rollouts, so 98%
should not be read as 98% nonsensical output. The clearer fidelity observation is that
the mapped greedy continuations matched the oracle for only **2.04 initial tokens on
average** and 49 of 50 met at least one flag condition. Direct injection matched zero
initial tokens on average.

The mapper is substantially better than raw cross-model cache injection, but it is
not accurate enough to ship or to justify a confirmation allocation under the
predeclared plan.

## Comparison with the cited paper

Heo et al., [*Cross-Model KV Cache Transfer in LLM Families*](https://arxiv.org/abs/2608.03893),
did not test Qwen3 0.6B to 1.7B and did not declare an 80% next-token top-1
threshold. The paper fit on 500 FineWeb-Edu sequences, swept much larger `k` values,
and evaluated six larger matched-KV pairs on five downstream accuracy benchmarks.
Its headline claim is downstream accuracy retention, not exact target behavior:

- four of six pairs retained 73% to 98% mean standalone accuracy, while two retained
  only 42% to 44%;
- Qwen3 14B to 32B at `k=8` retained 97.6% raw and 96.3% floor-normalized accuracy;
- Qwen3 8B to 32B at `k=12` retained 87.5% raw and 80.7% floor-normalized accuracy;
- reported mapper speedups were 2.7x to 25x. At 8K on Qwen3 14B to 32B, the paper
  measured 67.8 ms mapping versus 1,154.8 ms re-prefill, a 17x speedup;
- multi-turn stability was demonstrated only on Qwen3 14B and 32B with CoQA.

This run's 85.1% floor-normalized retention on two tasks is within the paper's broad
useful-approximation range, but the protocols are not directly comparable. The pair,
calibration scale, selected width, task suite, and selection procedure differ. The
61% next-token agreement and worse rollout behavior also show that downstream
retention alone would overstate fidelity for TrustRouter's switching use case.

The 80% top-1 threshold was TrustRouter's predeclared POC safety screen, not a claim
from the paper. For a research POC, the existing combined gates remain a defensible
minimum: at least 80% floor-normalized task retention, at most 1.25x oracle
perplexity, improvement over direct injection, stable long rollouts, and at least 2x
prefill speedup. There is no universal paper-backed production threshold. Task-level
non-inferiority on representative traffic should be the primary production gate, with
next-token agreement and perplexity treated as supporting fidelity screens. A
reasonable initial policy is a lower 95% confidence bound of at least 90%
floor-normalized retention, no critical task losing more than 2 absolute percentage
points, at least 90% next-token agreement, at most 1.10x perplexity, no material
increase in rollout failure, and at least 2x speedup. These values must be calibrated
to the product's risk and cost tolerance. They are engineering recommendations, not
paper-reported thresholds.

An independent primary-source recheck against the arXiv v1 PDF, including section and
table references plus the PDF hash, is retained in
`kv_transfer_h100_20260809T084345Z/paper_claim_audit.json`. It found no discrepancies
in the paper claims above.

## Latency interpretation

Formal latency was not run because the quality stage failed. The `1e12 ms` entries
in the generated verdict are explicit missing-latency sentinels, not measurements.
Even if latency had run, H100 measurements would be hardware-deviation evidence and
would not establish the plan's L40S-specific 250 ms and 400 ms gates.

## H100 defects found and fixed

The real GPU workflow exposed issues that CPU simulation could not establish:

1. The uv installer returned HTTP 403 through Python `urllib`; bootstrap now uses
   official HTTPS `curl` installation.
2. Safetensor cache shards loaded on CPU and were not moved to the model device;
   boundary decode now moves the complete cache before creating `DynamicCache`.
3. BF16 SDPA full-prefill and incremental decode were incorrectly treated as
   elementwise-identical; serialization fidelity and bounded model-internal drift
   are now checked separately.
4. Redundant safetensors metadata keys produced nondeterministic header ordering;
   mapper files now use one canonical JSON metadata entry.
5. Torch cosine roundoff could return `1.000000119`; values within `1e-6` are now
   clamped while material out-of-range values still fail.
6. The deprecated `PYTORCH_CUDA_ALLOC_CONF` variable was replaced with
   `PYTORCH_ALLOC_CONF`.

## Retained artifacts

Small evidence artifacts are retained in:

- repository workspace: `results/kv_transfer_h100_20260809T084345Z/`
- final verdict: `results/kv_transfer_h100_20260809T084345Z/verdict.md`
- machine-readable evaluation: `results/kv_transfer_h100_20260809T084345Z/evaluation.json`

The complete 7.1 GiB run, including mapper tensors and cache shards, is retained on
the GPU host at:

- local disk: `/home/ubuntu/kv-transfer-local/artifacts/qwen3-0p6b-to-1p7b-h100-20260809T084345Z`
- persistent NFS copy: `/home/ubuntu/kv-transfer/artifacts/qwen3-0p6b-to-1p7b-h100-20260809T084345Z`
