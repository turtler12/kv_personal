# OPT-04 result: decode-specialized attention backend

Status: `REJECTED_BY_PROFILE`
Date: 2026-10-21
Branch: `optimization/qwen3-1p7b-to-8b`
Plan commit: `8cfb8dc5`
Production decision: no serving change, production remains on the verified OPT-00 eager runtime

## Decision

Do not integrate FlashInfer, FlexAttention, XQA, or a paged-cache decode backend in this card.

The production target decode already uses PyTorch's FlashAttention kernel through SDPA. FlashInfer 0.3.1 loaded on the frozen PyTorch 2.8.0 and CUDA 12.8 stack when installed into a disposable isolated directory with an isolated Ninja binary. Its contiguous HND single-decode kernel passed the preregistered numerical gate and was faster than same-run SDPA at medium and long cache lengths. However, it was slower at 32 cached tokens, and explicit attention kernels were only 2.49% of short-context full-model target kernel time. Even deleting all short-context attention cost would save less than the required 5% 128-token service wall. The preregistered immediate rejection rule therefore applies before serving integration.

## Frozen identity

- Source: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- Target: `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`
- Mapper semantic digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Tokenizer digest: `8f69e7e0b56b8bc284018da04d3536a7b76ed917acca2a72daebb7ff8d11a931`
- Chat-template digest: `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`
- Precision: BF16
- Hardware: one NVIDIA H200, compute capability 9.0
- Runtime: PyTorch 2.8.0+cu128, CUDA 12.8, Transformers 4.57.3
- Target geometry: 36 layers, 32 query heads, 8 KV heads, head dimension 128

## Existing backend

The unchanged Qwen3 target path uses Transformers SDPA with native grouped-query attention. For one-token decode, the automatic PyTorch selector dispatched to a `pytorch_flash::flash_fwd` kernel. Forcing the PyTorch FlashAttention selector produced identical output and timing within noise. The other built-in SDPA alternatives were either unavailable for the shape or substantially slower.

This means OPT-04 did not compare FlashInfer against an unfused generic attention implementation. It compared one decode-specialized FlashAttention implementation against another.

## Full-model profile

A synthetic exact-geometry 36-layer DynamicCache target profile measured roughly 34 to 37 ms per one-token model forward. The explicit FlashAttention kernel share was:

| Cached tokens | Attention share of profiled kernel time | DynamicCache copy/cat share |
|---:|---:|---:|
| 32 | 2.49% | 10.00% |
| 1,024 | 4.55% | 12.06% |
| 13,350 | 9.59% | 28.22% |

Generated GEMM kernels were not fully classified, so the residual category is not interpreted as non-GEMM work. The explicit attention and copy/cat classifications are sufficient for this decision.

At 32 cached tokens, the absolute upper bound from removing attention entirely is 2.49%, below the 5% service requirement before adapter, allocation, fallback, or Python overhead. A contiguous attention replacement cannot remove the measured DynamicCache concatenation cost.

## Isolated FlashInfer probe

FlashInfer 0.3.1 was installed under `/opt/opt04-flashinfer` only. The production virtual environment and service launcher were not modified. The first attempt identified a missing Ninja executable. Ninja 1.13.2 was then installed into the same disposable target and added to `PATH` only for the probe.

Probe shape and semantics:

- query `[32, 128]`
- key/value HND `[8, T, 128]`
- BF16
- position encoding `NONE`, because Qwen3 stores post-RoPE keys
- softmax scale `1 / sqrt(128)`
- 20 warmups and 100 CUDA-event repetitions per case
- same tensors and process for baseline and candidate

### Same-run p50 CUDA results

The faster FlashInfer mode at each length is shown.

| Cached tokens | PyTorch SDPA ms | FlashInfer ms | Attention speedup | Numerical gate |
|---:|---:|---:|---:|:---:|
| 32 | 0.04939 | 0.06707 | 0.74x | pass |
| 256 | 0.15086 | 0.05853 | 2.58x | pass |
| 1,024 | 0.12136 | 0.05886 | 2.06x | pass |
| 4,096 | 0.10952 | 0.04995 | 2.19x | pass |
| 13,350 | 0.09427 | 0.05574 | 1.69x | pass |
| 32,768 | 0.08709 | 0.05747 | 1.52x | pass |

The absolute SDPA values differ from the earlier standalone probe because this run occurred in a separate process and system state. The decision uses same-run ratios and the independently measured full-model attention share, not cross-run absolute timing.

### Numerical results

Every tested length and both FlashInfer execution modes passed:

- finite output
- maximum absolute error at most 0.0078125, below the 0.015625 gate
- mean absolute error at most 0.000260, below the 0.001 gate
- cosine similarity at least 0.999993, above the 0.9999 gate

Numerical feasibility passed. It is not the rejection reason.

## Why the card stops before implementation

The preregistered plan required immediate `REJECTED_BY_PROFILE` when the measured full-model attention share and candidate speedup imply less than a 5% possible 128-token decode-wall improvement.

- At 32 cached tokens, FlashInfer was slower, not faster.
- Even an impossible zero-cost short-context attention kernel could save only 2.49% of profiled target kernel time.
- At 1,024 cached tokens, a 2.06x faster attention kernel implies only about 2.34% full-model kernel savings from the measured 4.55% attention share.
- At 13,350 cached tokens, a 1.69x faster kernel implies about 3.92% full-model kernel savings from the measured 9.59% attention share.
- A serving adapter would add dispatch and fallback overhead while leaving DynamicCache concatenation unchanged.

The candidate therefore cannot satisfy the required 5% 128-token real-service wall improvement within this card's unchanged-cache scope. Building and exercising a public service candidate would consume time without a plausible path through the acceptance gate.

## Production verification and cleanup

No tracked serving code, model configuration, mapper, runtime package set, launcher, API key, or production process was changed. Production remained on the verified OPT-00 service throughout the probe.

The disposable `/opt/opt04-flashinfer` target and probe files are not production dependencies and may be removed without affecting the service.

## Routing

The bottleneck evidence routes work away from another attention-only replacement:

1. `OPT-05` for source-feature and inverse-RoPE fusion.
2. `OPT-06` for the mapper GEMM and launch pipeline.
3. A future cache-specific card may target DynamicCache concatenation or paged cache ownership, but only with a new exact cache-semantics hypothesis and stronger first-logit/full-generation gates than OPT-02.
4. Do not revive XQA or paged FlashInfer under OPT-04. Those require cache ownership and append-semantics changes and are not the measured minimal attention substitution.

## Evidence

- `PLAN.md`
- `raw/opt04_sdpa_probe.py`
- `raw/opt04-sdpa-probe.json`
- `raw/opt04_full_decode_profile.py`
- `raw/opt04-full-decode-profile.json`
- `raw/opt04_flashinfer_probe.py`
- `raw/opt04-flashinfer-probe.json`
- `environment.json`
