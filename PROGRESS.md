# KV-transfer + speculative-decoding experiment progress

## Objective

Test whether Qwen3-8B can bootstrap Qwen3-32B with a transferred approximate KV cache while exact speculative verification recovers Qwen3-32B behavior. The experiment separates provisional first-token latency from committed, target-quality latency.

## Environment

- Host: `ubuntu@68.209.74.213`
- Hardware: 2 × NVIDIA H100 80GB HBM3
- Draft/source: `Qwen/Qwen3-8B` on `cuda:0`
- Target/verifier: `Qwen/Qwen3-32B` on `cuda:1`
- Runtime: Python 3.12.14, PyTorch 2.9.1+cu128, Transformers 4.57.3, NumPy 2.3.5
- Mapper: `artifacts/qwen3-8b-to-32b-20260819T030800Z/fit/mapper-k1.safetensors`
- Mapper SHA-256: `d6c31c552bfca511ac10fe5d0f31beae2b9e17e28d34a8ac6d905092ca3fa10a`

## Success definitions

1. **Pipeline:** mapping, speculative block verification, rollback, correction, and cache resynchronization run end to end.
2. **Quality:** committed greedy output equals native Qwen3-32B output for every case.
3. **Latency:** committed TTFT or committed TPS beats native Qwen3-32B on equal hardware.
4. **Cost:** active GPU time per committed token beats native Qwen3-32B.

Approximate mapped-cache output is never counted as target-quality output.

## Completed work

- [x] Verified both H100s and cached pinned checkpoints.
- [x] Repaired the remote runtime and verified Qwen3/DynamicCache imports.
- [x] Ran real 8B→32B KV mapping and injection.
- [x] Implemented native 8B, native 32B, standard speculative, mapped approximate, and mapped-plus-exact hybrid arms.
- [x] Added CPU state-machine tests, including mismatch, rollback, and exact revalidation.
- [x] Passed 11 local and 11 remote tests.
- [x] Swept proposal widths 1, 2, 4, and 8 on four short-to-long prompts, two measured repetitions, 24 tokens each.
- [x] Captured rather than discarded BF16 output-equality counterexamples.
- [x] Downloaded raw JSON artifacts under `results/kv-transfer-speculative-20260830/`.

## Iteration log

### Runtime and injection

The initial environment mixed an old Transformers installation and failed importing `GenerationMixin`. A clean reinstall of Transformers 4.57.3, Tokenizers 0.22.1, Hugging Face Hub 0.36.0, and NumPy 2.3.5 fixed it. The real mapped-cache injection then completed on both H100s.

### First four-arm smoke

The first smoke produced all four requested paths. Approximate mapping reduced its first committed-by-that-arm token time, but generated `" The sun emits light ..."` instead of native target `" The sky appears blue ..."`. Exact hybrid output matched in this smoke, but was much slower.

A timing-accounting bug was found because one reported speculative TTFT exceeded total latency. The target-prefill interval was being measured after generation due Python argument evaluation order. It was fixed before the full sweep.

### Proposal-width sweep

The first k=2 run stopped on a standard-speculative/native mismatch. The benchmark was changed to preserve the complete counterexample and continue, rather than hide the failed case. The mismatch was deterministic on the arithmetic prompt and depended on verifier block width, consistent with BF16 batched-versus-tokenwise near-tie sensitivity.

### Native draft baseline

A missing native Qwen3-8B arm was added and the k=1 suite was rerun. Median native 8B TTFT was 20.64 ms and TPS was 51.68, versus 37.22 ms and 28.86 TPS for native 32B.

## Result

- **Pipeline success: PASS.** Every cache path ran end to end on real models and GPUs.
- **Quality success: FAIL overall.** Approximate mapped output matched native 0/32 times. Exact standard speculation matched 28/32 rows, and hybrid matched 26/32 rows under BF16.
- **Latency success: FAIL.** Best exact standard arm, k=1, had 108.96 ms median TTFT and 12.14 TPS versus native target 36.93 ms and 29.22 TPS.
- **Cost success: FAIL.** Exact speculative paths occupied both GPUs and took more wall time per committed token than the one-GPU native target path.

The useful scientific result is a no-go for this implementation and mapper, not a deployment win. KV transfer can lower a provisional long-prompt boundary, but exact revalidation removes the benefit and adds substantial work.

## Extended campaign: making KV-assisted speculation useful

### 2026-08-30 01:12 PDT: restart from fundamentals

The initial custom loop established that naive serialized composition is not viable, but it did not exhaust the idea. The next campaign starts by removing implementation overhead before judging the mechanism.

Prior-art directions reviewed:

- Hugging Face assisted generation provides an optimized correctness reference with dynamic speculation lookahead.
- TriForce gets long-context wins by using a retrieval-compressed target KV cache as an intermediate drafter, then exact hierarchical verification.
- KVSpec feeds target KV semantic information into a trained draft model through cross-attention after inverse RoPE. This is materially different from injecting an inaccurate cross-model cache directly into the target.
- EAGLE predicts target features rather than only tokens, suggesting that the regression artifact is more promising as draft conditioning than as an authoritative target cache.
- QuantSpec uses the same target architecture with quantized weights/cache, avoiding cross-model representation mismatch.

Immediate hypotheses and next experiments:

1. **Optimized conventional baseline:** run upstream `assistant_model` generation and establish whether Qwen3-8B is a useful draft when framework overhead, rollback replay, and missing bonus-token optimization are removed.
2. **One-pass suffix revalidation:** have the draft propose a suffix, then run exact Qwen3-32B once on `prompt || suffix`. This avoids separately prefilling the exact target cache before verification and is the cleanest chance to turn long-prompt prefill parallelism into a win.
3. **Mapped-target proposer:** compare direct-layer and ridge mapped caches as provisional target-shaped proposers. Promote only if they improve accepted tokens per target verification over native 8B drafting.
4. **Agreement gating:** use native 8B and mapped-target agreement to choose a longer draft block only when confidence is high, without treating mapped KV as exact.
5. **Target-KV-conditioned drafter:** if simple mechanisms fail, train a small cross-attention/adapter draft head on de-RoPE target KV, following the KVSpec direction rather than direct cache injection.

Success remains exact committed output plus better committed latency/TPS. Provisional rendering is measured separately and cannot satisfy the quality gate.
