# KV-transfer + speculative-decoding experiment progress

## Objective

Test whether a Qwen3-8B draft model can bootstrap Qwen3-32B with a transferred approximate KV cache, while exact speculative verification recovers Qwen3-32B output behavior. Iterate on two H100 80GB GPUs until a useful result is found or the evidence establishes a no-go.

## Host

- Host: `ubuntu@68.209.74.213`
- GPUs: 2 × NVIDIA H100 80GB HBM3
- Draft/source: `Qwen/Qwen3-8B` on `cuda:0`
- Target/verifier: `Qwen/Qwen3-32B` on `cuda:1`
- Cached revisions: exact models already present on host
- Existing mapper: `/home/ubuntu/kv_cache/artifacts/qwen3-8b-to-32b-20260819T030800Z/fit/mapper-k1.safetensors`

## Success definitions

A result is reported as successful only if its exact claim passes:

1. **Pipeline success:** transfer bootstrap, speculative block verification, rejection rollback, correction, and cache resynchronization run end to end.
2. **Quality success:** exact verification output matches native target greedy output, or exact sampling preserves the target distribution.
3. **Latency success:** committed TTFT or committed-token TPS beats the corresponding native 32B baseline on equal hardware.
4. **Cost success:** total active GPU-seconds per committed token beats native 32B.

Approximate-cache provisional output may be reported separately, but is not target-quality committed output.

## Prior evidence incorporated

- Existing 8B→32B mapper: direct copy retained 41.7% top-1; ridge retained 27.6%; ridge+NN retained 28.1%. Deployment quality gate failed.
- At long prefixes, transfer reduced raw TTFT, but did not preserve 32B behavior.
- Existing 70B→8B warm TTFT was 341.0 ms versus 44.3 ms native 8B (7.69× slower).
- Metadata/tokenizer identity alone does not establish injection compatibility.

## Experiment sequence

- [x] Confirm host, GPUs, cached models, and existing mapper artifact.
- [ ] Audit current transfer runtime and cache API compatibility.
- [ ] Implement native 8B and native 32B baselines.
- [ ] Implement standard greedy speculative decoding (8B drafts, 32B verifies).
- [ ] Implement mapped-cache target bootstrap.
- [ ] Add exact target-prefill revalidation and takeover.
- [ ] Sweep draft block sizes and prompt lengths.
- [ ] Compare TTFT, acceptance, committed TPS, output equality, and GPU-seconds.
- [ ] Record final reproducible commands and output samples.

## Live log

### 2026-08-30 00:25 PDT

- Started the experiment on the user-provided 2×H100 host.
- Confirmed both GPUs idle with 80GB HBM3 each.
- Confirmed Qwen3-8B and Qwen3-32B are cached.
- Confirmed the prior 8B→32B ridge mapper is present remotely.
- Selected the existing exact model revisions and split-GPU placement to avoid new model downloads.
- Began auditing the existing runtime and designing the speculative verifier.
