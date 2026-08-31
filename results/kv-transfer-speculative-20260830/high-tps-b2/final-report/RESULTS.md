# Approximate mapped KV transfer with a BF16 32B verifier

## Headline result

On the fixed eight-prompt, 256-token BF16 confirmation, mapped Qwen3-8B→Qwen3-32B produced **33.97 effective tokens/s**, versus 23.36 for native 32B BF16 and 50.11 for native 8B. Its prompt-paired geometric-mean latency ratio was **1.510×** versus native 32B BF16 (95% bootstrap CI [1.41, 1.61]) and **0.705×** versus native 8B (CI [0.66, 0.75]). A ratio above one favors mapped.

The mapped output is **approximate**, not native-target-equivalent. It matched native 32B in **0/8** runs and native 8B in **2/8**. Mean common prefixes were 4.25 tokens versus native 32B and 113.75 versus native 8B. The mapped arm accepted 1960/2200 draft proposals (89.09%).

| Arm | median TTFT (ms) | median total (ms) | median effective tok/s | mean target NLL |
|---|---:|---:|---:|---:|
| Native 8B | 295.9 | 5108.4 | 50.11 | 0.4286 |
| Mapped 8B→32B | 632.4 | 7537.0 | 33.97 | 0.4162 |
| Native 32B BF16 | 1142.6 | 10957.3 | 23.36 | 0.3251 |

![Throughput](figures/figure1_throughput.svg)

![Target-model NLL](figures/figure2_target_nll.svg)

![Paired latency ratios](figures/figure3_paired_latency.svg)

## Methodology

The headline artifact contains one free-running 256-token continuation for each of eight fixed long prompts under three arms: native Qwen3-8B greedy decoding, direct mapped 8B→32B approximate speculative decoding with an unquantized BF16 Qwen3-32B verifier, and native Qwen3-32B BF16 greedy decoding. The mapped configuration uses adaptive proposals up to 32 tokens, no target suffix repair, and the recorded mapper hash. Here, `mapping_mode=direct` intentionally means normalized-depth nearest-layer KV copy. It does **not** use learned mapper coefficients or `mapping_alpha`; the recorded mapper path/hash and alpha are inert metadata for this mode. All aggregate values are recomputed from saved JSON only. No model execution is performed.

`analyze.py` groups rows by arm, recomputes medians and arithmetic mean target NLL, aggregates accepted/proposed tokens, pairs rows by `(prompt_index, repetition)`, compares token IDs for exactness and common prefix, and computes paired latency/TPS ratios. It uses 10,000 nonparametric percentile bootstrap resamples with fixed seed 20260831. Geometric means are used for ratios. Hashes are SHA-256 over raw input bytes. `make_figures.py` reads `summary.json` and writes three dependency-free SVGs.

Target NLL is mean per-token negative log likelihood of each saved continuation under the pinned target. **It is a model-relative proxy, not a human-quality judgment.** In the BF16 confirmation, mapped NLL was 0.4162, native 8B was 0.4286, and native 32B BF16 was 0.3251. These values do not establish human preference, factuality, safety, or task success.

## Successes

- Mapped decoding was faster than native 32B BF16 on every paired prompt. The aggregate paired latency advantage was 1.510×.
- Proposal acceptance was high at 89.09%, and the mapped median throughput was 45.4% higher than native 32B BF16.
- The mapped target NLL was slightly lower than native 8B on this sample (0.4162 versus 0.4286). The paired native-8B-minus-mapped mean difference was +0.012455 NLL (95% fixed-seed prompt-bootstrap CI [0.001208, 0.025204]); equivalently, mapped minus native 8B was -0.012455. Native 32B BF16 remained lower at 0.3251.
- All three arms have target-NLL records for all eight prompts, including the newly available BF16 target-NLL artifact.

## Failures and negative evidence

- The mapped arm was slower than native 8B on every prompt. Its paired geometric-mean ratio versus native 8B was 0.705×.
- Native-32B exactness was 0/8. The mean native-32B common prefix was only 4.25 tokens, so this is not exact speculative decoding.
- The FP8 8B→32B 256-token ablation reached 32.99 tok/s with 83.24% acceptance and mapped NLL 0.4649; it is not directly interchangeable with BF16 because the target precision/model artifact differs.
- The 14B→32B FP8 64-token ablation reached 21.37 tok/s, 80.13% acceptance, and NLL 0.8562. Blend alpha 0.75 improved NLL slightly to 0.8482. Its median TTFT was substantially higher (1333.8 versus 861.7 ms), while median effective throughput was nearly unchanged (21.48 versus 21.37 tok/s), so it does not establish a practical speed improvement.

## Precise caveats

1. There are eight prompts and one timing run per prompt. Bootstrap intervals quantify resampling uncertainty only within these eight observations and are unstable at this sample size.
2. Prompts are fixed, long-context samples. They are not a representative application benchmark, and selection history elsewhere in the campaign can induce researcher degrees of freedom.
3. Arms were paired by prompt but executed sequentially. Pairing does not eliminate runtime ordering, thermal, contention, kernel, or clock variation.
4. Effective TPS includes the complete measured request. It is not isolated decode throughput.
5. NLL scores each arm's own continuation. Different continuations can vary in intrinsic predictability, so NLL is not a distance to native text and cannot support a human-quality claim.
6. Exactness and common prefix operate on saved token IDs. Native 32B's self-match is expected; the relevant mapped result is 0/8.
7. FP8 and 14B ablations differ in verifier precision/model, draft size, proposal length, and/or continuation length. They support mechanism-level interpretation only and are not pooled with the BF16 headline.
8. The report uses existing artifacts only. It does not independently rerun GPU inference or verify upstream model and mapper files beyond recorded identifiers and hashes.

## Reproduction

From this directory:

```bash
rm -rf figures summary.json
python3 analyze.py
python3 make_figures.py
```

Expected outputs are `summary.json` plus exactly three 900×520 SVG files with explicit white backgrounds. Both scripts use only the Python standard library.

## Provenance and checksums

| Input relative to `high-tps-b2/` | SHA-256 | bytes |
|---|---|---:|
| `scale/14b-to-32b-fp8-selection8.json` | `a8820cfdf0f18de06f6a7590543a9447dfb7b7bc9afb14ea4a1cac2bd3b352e5` | 44403 |
| `scale/14b-blend-0p75.json` | `faca18133365f327d6aa0a679a5c2ad2decac71fc68b5cdc9508ff132891300e` | 16995 |
| `scale/14b-blend-0p75-target-nll.json` | `e58ab0e87cb7e5de7b7fed1f664ab5da65aefc459a955149bd5022436502b380` | 2858 |
| `scale/14b-to-32b-fp8-selection8-target-nll.json` | `34db67774fc052d66e36b354e7b28fddef590d8527745d6520442f54c027378e` | 6521 |
| `long-decode/bf16-target-confirmation-k32-full.json` | `a396e69b4276af5364b80433ef4b7eb83efe1436eec1d797f62f39f4b6474fa2` | 84889 |
| `long-decode/bf16-target-confirmation-k32-full-target-nll.json` | `c38aedac55093729178841319bf7081030ffe8320930f4711b87b51185be7eee` | 6579 |
| `long-decode/confirmation-k64-full.json` | `b137ad76aaae7b67add99979545944103cae985c40e17bfa9e3b8c40e0d2ec1b` | 84957 |
| `long-decode/confirmation-k32-control.json` | `15a12fcfcddcaad45f0703c150ceec4d9a63f1a84ac07b7b3ca89a7e0607ecb7` | 31259 |
| `long-decode/confirmation-k32-control-target-nll.json` | `dd6b41667e72118eb84aa22e4a210844645a9c37bd41ffc1983247efacbfb4c9` | 2898 |
| `long-decode/confirmation-k64-full-target-nll.json` | `3b63686b46c42bb864a748921c841cc6392400a0f477a5135e640a2b09a193c5` | 6566 |
| `prompts/long-confirmation-manifest.json` | `058d767e28e5040bc8a7264b838a9e92c69df479f9a25db240c6ddb731a0a447` | 2082 |
| `prompts/long-confirmation-8k-prompts.txt` | `178d1bfdd09ff0f8a6746a3a3433438bcbd9ffec27648467b7fef1015188150b` | 296864 |

The full machine-readable metrics, CIs, definitions, source paths, byte sizes, and checksums are in `summary.json`.
