# Qwen2.5 3B → 72B long-context GPU campaign (2026-10-22)

## Visual summary

![TTFT and context scaling](figures/ttft-context-scaling.png)

![Production quality benchmarks](figures/quality-benchmarks.png)

Vector versions are available in the same directory as `.svg` files. Reproduce all figures with `python make_figures.py` from this results directory.

## Decision

For the current BF16 research path, **8× H100 80GB is a validated 524K-token configuration**, but it is not a safe 1M-token serving configuration. The 1M attempt completed source prefill and mapped-cache construction, then ran out of memory at the first 72B boundary token with the fullest target GPU at roughly 77.8 GiB allocated.

For a user-facing 1M deployment, the next configurations to validate are:

1. **8× H200 141GB in one NVSwitch node** as the lowest-risk BF16 candidate based on capacity headroom. This campaign did not have an H200 node to test.
2. **8× H100 80GB with FP8 KV cache and a serving engine with chunked prefill**, followed by transfer-quality revalidation. This was not tested here.
3. At least **9× H100 80GB worth of local device memory** if keeping BF16 KV and the current source/target separation, provided the topology and serving runtime can shard the 72B model and cache across those devices. This is a capacity estimate, not a measured configuration.

The configured model context window is **1,048,576 tokens** with static YaRN factor 32. That is a model/configuration limit, not a statement that the current 8×H100 BF16 runtime can serve the full window.

## Hardware and protocol

- Host: `deepseek_host`, 8× NVIDIA H100 SXM5 80GB.
- Source: Qwen2.5-3B on GPU 7.
- Target: Qwen2.5-72B sharded over GPUs 0–6.
- Mapper: Round-5 G2n8-XL, digest `3da94d4a9977`, file calibration id `268fe75a2b96`.
- Position scaling: static YaRN factor 32 on both models.
- Timing: same prompt, native 72B full prefill versus 3B prefill + cache map + one 72B boundary token.
- Repetitions: one per long-context point. These are acceptance measurements, not confidence intervals.

## TTFT measurements

| Context | Native 72B | 3B→72B transfer | Speedup | Transfer breakdown |
|---:|---:|---:|---:|---|
| 32,768 | 12.425 s | 1.458 s | **8.52×** | 0.885 s prefill + 0.357 s map + 0.215 s boundary |
| 65,536 | 32.221 s | 3.457 s | **9.32×** | 2.620 s + 0.611 s + 0.226 s |
| 126,976 | 93.844 s | 9.738 s | **9.64×** | 8.552 s + 0.998 s + 0.188 s |
| 262,144 | OOM | 36.452 s | native unavailable | 34.164 s + 2.020 s + 0.267 s |
| 524,288 | OOM | 136.696 s | native unavailable | 132.276 s + 4.004 s + 0.416 s |
| 1,000,000 | OOM | OOM at first target token | unavailable | source prefill + mapping reached the boundary, but BF16 target cache left insufficient transient memory |

The measured speedup increases from 8.52× at 32K to 9.64× at 127K. Beyond 127K the native HF baseline does not fit, while transfer remains operational through 524K.

## Quality evidence

The deployable quality arm is **m128 + sink1**, not the bare mapped cache used by the low-level TTFT harness. Existing benchmark results for this exact mapper digest are:

| Benchmark | Score |
|---|---:|
| QuALITY, n=300 | 0.703 |
| ContractNLI, n=300 | 0.687 |
| Pooled QuALITY + ContractNLI | 0.695 |
| Delta versus 7B native | **+0.078**, 95% CI **[+0.042, +0.115]** |
| LongHealth, n=150 | 0.580 |
| Bamboo PaperQA, n=84 | 0.810 |

A fresh n=30 rerun on the idle 4×H100 `hannah` host, using a new cache root and the exact production `m128+sink1` controls, measured **QuALITY 0.700** and **ContractNLI 0.600** for a pooled **0.650**. The intervals are wide at n=30, but the rerun exercises the real benchmark interface and is directionally consistent with the committed n=300 scores above.

A new bare-cache YaRN-32 smoke produced continuation KL 4.58 and 0/3 exact needles. This is not the production arm and confirms the prior finding that `sink1` and the target anchor are load-bearing. Do not ship the raw mapper-only path based on its TTFT numbers without integrating those quality controls.

## Limitations

- HF research forwards were used, not vLLM/SGLang/TensorRT-LLM. Production chunked prefill should materially change memory behavior and timing.
- The long points have one repetition each.
- Benchmark-grade datasets do not have 262K–1M variants. Long-range quality at those lengths still needs a production-arm synthetic suite with `m128+sink1` enabled.
- The 1M failure is a runtime-memory ceiling on this layout, not a model-config ceiling.

Raw outputs are under `results/3b72b-1m-20261022/raw/`.
