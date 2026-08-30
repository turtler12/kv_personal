# KV-cache transfer + speculative-decoding results

## Executive result

**The corrected 8B-prefill → mapped-32B-verifier mechanism now has a reproducible TTFT win, but not a target-quality or aggregate end-to-end win.** On four held-out 8K prompts, direct transfer plus 256-token target suffix repair reduced mapped-verifier TTFT by 2.089× on every prompt. It remained 14.9% slower by geometric-mean total latency and matched native-32B output 0/8 times. The best deployable result is still optimized conventional speculative decoding in vLLM with an 8B draft and 32B target: exact target output, 1.235× median paired speedup across four prompts, and faster total latency on 3/4 prompts.

The result therefore has four distinct verdicts:

1. **Corrected small-to-large mapped verifier: TTFT pass, quality/total fail.** Direct 8B→32B transfer with 256-token target repair delivered a 2.089× median TTFT improvement on four 8K prompts, but 0/8 native-target equality and 0.851× geometric-mean total-latency speedup.
2. **Inference acceleration: pass.** Optimized 8B→32B speculation reduced decode-heavy request latency while preserving the vLLM target output.
3. **Other raw online KV-transfer additions: fail.** The literal FP8-cache→8B-draft→BF16-target combination ran end to end and could preserve exact output through revalidation, but it took 1610.71 ms versus 584.54 ms native in the custom runtime.
4. **Learned target-KV proposer: quality signal, latency no-go.** The 64-trajectory version raised weighted proposal acceptance from 75.54% to 76.26% and came within 0.9% of ordinary speculation. Scaling to 256 trajectories raised held-out target agreement from 71.29% to 80.60%, but the best real matrix accepted only 212/277 proposals versus 210/278 and was 2.66% slower.
5. **High-fidelity cache campaign: tensor threshold pass, joint behavioral threshold fail.** Same-architecture Qwen3-32B-FP8→32B-BF16 direct transfer reached 0.9980 held-out value cosine, but transferred-cache generation matched only 2/64 native token positions in aggregate (1/32 in each identical repetition) and 0/2 complete outputs. Cross-scale 8B/14B→32B mappings reached only 0.6871/0.7020 on the held-out split.

## Corrected small-to-large mapped-verifier result

This is the direction the user requested: **Qwen3-8B prefills the full prompt, its prompt KV is mapped upward into Qwen3-32B, and the mapped 32B state verifies 8B proposal chunks without a native 32B prompt prefill.** The authoritative large-model state is approximate because the 36-layer 8B KV does not uniquely determine the 64-layer 32B KV.

### Fundamental 8K result

| Arm | Median TTFT | Median total | TPS | Draft/verifier agreement | Native-32B equality |
|---|---:|---:|---:|---:|---:|
| Native 8B | 310.83 ms | 594.28 ms | 26.92 | n/a | 0/3 |
| Native 32B | 1188.26 ms | 1763.55 ms | 9.07 | n/a | 3/3 |
| Ordinary exact custom speculation | 1254.20 ms | 2172.56 ms | 7.36 | 45/48 | 3/3 |
| Direct mapped 32B verifier | **470.94 ms** | 1997.21 ms | 8.01 | 15/48 | **0/3** |
| Ridge mapped 32B verifier | 603.48 ms | 2455.27 ms | 6.52 | 0/48 | **0/3** |

Direct transfer delivered a genuine **2.52× TTFT improvement** because it replaced the native 32B prompt prefill with 8B prefill, a 45 ms cache transfer/map, and one 32B boundary step. Ridge was slower and less faithful than direct mapping.

### Partial target repair

The large model recomputed the newest `W` prompt tokens as one causal chunk after mapping the older prefix. Width 256 was the best one-prompt point: 582.6 ms TTFT, 1642.8 ms total, and 9.74 TPS versus about 1200 ms, 1783 ms, and 8.97 TPS for native 32B. This is a 2.06× TTFT gain and 8.5% total-latency gain on that prompt.

The result was not target-quality output. Every repair width from 1 to 4096 was 0/2 exact. Even recomputing half the prompt left the first mismatch after one generated token because all later target queries still attended to erroneous mapped distant-prefix KV.

### Held-out four-prompt validation

Four pinned, non-overlapping 8192-token WikiText test chunks, two repetitions each, 32 generated tokens:

| Proposal width | Median TTFT speedup | Geometric-mean total speedup | Faster prompts | Agreement | Native equality |
|---:|---:|---:|---:|---:|---:|
| 1 | **2.089×** | **0.851×** | 0/4 | 194/256 | 0/8 |
| 2 | 1.886× | 0.759× | 0/4 | 194/296 | 0/8 |
| 4 | 1.781× | 0.833× | 1/4 | 194/380 | 0/8 |
| 8 | 1.599× | 0.774× | 1/4 | 194/604 | 0/8 |

The TTFT result reproduced on every prompt with per-prompt speedups from 2.085× to 2.093×. Wider speculative blocks could make one high-agreement prompt faster end to end, but did not produce an aggregate total-latency win. Native 8B itself tracked native 32B better than the mapped verifier on these continuations: native-8B common prefixes were 5–11 tokens versus 0–2 for the repaired mapped arm.

### Architecture-aligned control

Qwen3-32B-FP8 → Qwen3-32B-BF16 direct cache transfer removed the dimensional map and reached 100% FP8-draft/mapped-verifier agreement. It still diverged from native BF16 after the first generated token and the installed eager FP8 kernel was slower than BF16. At k=1, mapped TTFT/total were 2255.5/6121.9 ms versus native BF16 at 1188.9/2430.7 ms.

**Verdict:** the requested mechanism succeeds under the explicit TTFT criterion but is not deployable as native-32B inference. It robustly halves provisional mapped-verifier TTFT, while cross-size cache error destroys target authority and custom verification overhead erases aggregate total-latency gains. Exact quality requires native 32B prefill/revalidation, which removes the saved-prefill advantage.

## High-fidelity cache campaign

The follow-up campaign declared two separate gates before running its promoted experiments: held-out mean per-vector value-cache cosine above 0.90 and genuine autoregressive proposal agreement above 90% against an authoritative native-32B verifier. Training reconstruction and teacher-forced one-step agreement did not count.

### Cache reconstruction frontier

| Source → target | Best evaluation value cosine | Weakest layer/slice | Result |
|---|---:|---:|---|
| Qwen3-8B → Qwen3-32B, k=4 ridge | 0.6871 | 0.5596 layer | fail |
| Qwen3-14B → Qwen3-32B | 0.7020 held-out ridge; 0.7031 reused-validation hidden diagnostic | 0.5365 layer for held-out ridge | fail |
| Qwen3-32B-FP8 → Qwen3-32B-BF16, direct | **0.9980** | **0.9959 layer** | cache gate pass |
| FP8 → BF16, affine calibrated | 0.9972 | 0.9883 head | worse than direct |

The cross-scale campaign tested 24/8 and 224/32 prompt splits, linear ridge, source-layer selection, cross-head inputs, low-rank nonlinear maps, ridge-anchored residuals, source K+V, and full normalized 8B/14B hidden states. The best 14B held-out ridge result was only 0.7020; a later reused-validation hidden-state diagnostic reached 0.7031 and was not promoted. A residual-PCA oracle could represent 0.9419 cosine at rank 512 when given the *true held-out error coefficients*, proving output capacity was sufficient but source features could not predict the missing target state.

### Real autoregressive gate

The FP8→BF16 pair isolates the key failure. Its cache tensors pass 0.99 cosine, yet the injected cache still defines an approximate model state:

| FP8/BF16 arm, 8K prompt, k=1 | Proposal acceptance | Native positional agreement | Native equality | Median total |
|---|---:|---:|---:|---:|
| FP8 draft + exact native-BF16 cache | **60/64 (93.75%)** | 32/32 | 2/2 | 6032.3 ms |
| Affine-calibrated FP8 cache in BF16 verifier | 62/64 (96.88%) against mapped state | **2/64 aggregate; 1/32 each run (3.13%)** | **0/2** | 6101.1 ms |
| Native BF16 | n/a | 32/32 | 2/2 | **2372.4 ms** |

The 96.88% number is agreement between the FP8 drafter and the approximate mapped verifier, not agreement with native BF16. Native agreement remained one token per repetition, or 2/64 positions in aggregate. Per-layer/head calibration slightly worsened offline cache cosine and did not repair runtime behavior.

A partial-native-prefill control crossed 0.90 aggregate cache cosine only after computing 56 of 64 target layers exactly. Its eight mapped tail layers averaged just 0.3830 cosine, so the aggregate was dominated by the exact prefix and the design avoided too little target work to be useful.

### Architecture-closer speculative control

Optimized vLLM Qwen3-14B→32B conventional speculation at k=2 was exact and reduced a matched one-prompt median from 982.9 ms to 879.0 ms, a **1.118× speedup**. A custom-runtime measurement accepted 102/140 proposals (72.86%). This is useful confirmation that the 14B drafter can accelerate an exact native-cache verifier, but it contains no cross-model KV transfer and does not satisfy the cache-transfer gate.

**Joint verdict:** the requested >0.90 cache cosine was achieved for the same-architecture FP8/BF16 pair, but no transferred cache achieved >90% authoritative autoregressive agreement. High tensor cosine is therefore not a sufficient objective. The next credible research design is a jointly distilled, cache-compatible drafter/target pair trained on downstream attention and target-logit behavior, with cache geometry compatibility built in, rather than another post-hoc ridge sweep between independently trained model sizes.

## Hardware and acceptance contract

- 2 × NVIDIA H100 80GB
- Greedy, batch-one generation
- Pinned Qwen3-8B and Qwen3-32B checkpoints
- Optimized acceptance run: vLLM 0.28.0, target tensor parallelism 2 in both arms, prefix caching disabled, 64 output tokens, one warmup and three repetitions per prompt
- Correctness: speculative token sequence must equal the native target sequence for each prompt
- Performance: compare warmed TTFT and end-to-end latency under the same target GPU allocation
- Custom cache experiments: Transformers 4.57.3 with explicit cache injection, rollback, and exact-revalidation arms

## Best optimized result

### Four-prompt vLLM acceptance matrix

| Prompt | Native total | 8B k=2 spec total | Speedup | Native TTFT | Spec TTFT | Exact |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 983.61 ms | 754.85 ms | 1.303× | 21.23 ms | 35.14 ms | yes |
| 1 | 983.69 ms | 842.60 ms | 1.167× | 21.49 ms | 35.06 ms | yes |
| 2 | 984.07 ms | 697.08 ms | 1.412× | 21.53 ms | 34.56 ms | yes |
| 3, long context | 1216.39 ms | 1231.90 ms | 0.987× | 237.89 ms | 325.03 ms | yes |

- Exact native equality: **4/4 prompts**
- Deterministic within all measured cases: **yes**
- Faster total latency: **3/4 prompts**
- Median paired speedup: **1.235×**
- Geometric-mean speedup: **1.207×**
- Ratio of summed per-prompt medians: **1.182×**
- TTFT: worse on every prompt because verified output waits for both prefills

A one-prompt resource-matched run was stronger at 1.463×, but the four-prompt matrix is the primary result because it exposes workload sensitivity.

![Optimized per-prompt latency and speedup](results/kv-transfer-speculative-20260830/final_comparison.svg)

## Literal KV-transfer + speculation result

The strongest literal composition used three roles:

1. Qwen3-32B-FP8 produced a geometry-compatible prompt KV cache.
2. Qwen3-8B proposed tokens cheaply.
3. Qwen3-32B-BF16 verified or exactly revalidated output.

| Arm | Median TTFT | Median total | TPS | Native equality |
|---|---:|---:|---:|---:|
| Native BF16 target | **64.39 ms** | **584.54 ms** | **27.41** | 4/4 |
| Ordinary 8B speculative | 151.17 ms | 1058.82 ms | 15.18 | 3/4 strict BF16 match |
| FP8 cache + 8B approximate | 405.58 ms | 1262.37 ms | 12.68 | 2/4 |
| FP8 cache + 8B + exact revalidation | 316.93 ms | 1610.71 ms | 10.21 | **4/4** |

The transferred cache increased token-weighted proposal acceptance from 68.5% to 72.2%. That gain was too small to pay for quantized prefill, cache movement, boundary reconstruction, and exact revalidation. The exact hybrid was 2.76× slower than native.

This validates the integration idea but rejects the performance hypothesis for this implementation.

## Registered large-prefill/small-decode campaign

The repository also contains the registered **real two-H100 Qwen3-32B-prefill → mapped Qwen3-8B-decode campaign**, executed on 2026-08-25 across 1K, 4K, 8K, and 16K prefixes. This is the direct acceptance comparison against native 8B prefilling, separate from the later speculative-verification experiments.

| Prefix | Native 8B TTFT | 32B→8B TTFT | Native 8B total | 32B→8B total | Native / mapped decode TPS |
|---:|---:|---:|---:|---:|---:|
| 1K | 59.33 ms | 193.41 ms | 1375.55 ms | 1507.88 ms | 47.86 / 48.00 |
| 4K | 173.17 ms | 640.72 ms | 1486.96 ms | 1964.70 ms | 47.93 / 47.58 |
| 8K | 345.83 ms | 1364.03 ms | 1703.66 ms | 2679.93 ms | 46.40 / 47.94 |
| 16K | 747.28 ms | 3058.85 ms | 2091.08 ms | 4405.78 ms | 46.88 / 46.77 |

The mapped arm retained 8B-like decode throughput but never beat native 8B TTFT or total latency. It also failed the quality hypothesis: HellaSwag accuracy fell from 72.6% to 62.1% with paired 95% CI `[-12.9, -8.2]` points, PIQA fell from 78.3% to 76.3% with CI `[-4.0, +0.1]`, WikiText perplexity rose from 8.30 to 27.90, and next-token agreement was 48.4%. Therefore improvement over native small-model prefilling is **verified negative for this mapper and protocol**, not merely unmeasured.

The later speculative experiments do not reverse that result: target verification can restore target-authoritative output, but its verification and cache-handling costs remained above ordinary speculation.

## What each experiment taught us

| Experiment | Fidelity result | Performance result | Decision |
|---|---|---|---|
| 8B→32B ridge KV | Mapped output equal on 0/32 matrix cases | Approximate k=1 total 2280 ms vs 821 ms native | reject raw ridge injection |
| Direct 8B→32B layer mapping | Better proposal acceptance than ridge, still below native 8B draft | Mapping/screening overhead remained large | reject direct mapping |
| Ridge/direct interpolation | Best positive blend 71.9% acceptance vs 75.0% native draft | No mapped output equality | close interpolation branch |
| Ridge/direct scheduling gate | Did not rank useful prefixes correctly | Added 197–317 ms | reject online gate |
| Accepted-prefix cache cropping | Same algorithmic behavior | Custom k=2 improved 1886→1407 ms | retain implementation optimization |
| Parallel draft/target prefill | Correct | Long-prompt TTFT 463→389 ms | useful, not sufficient |
| Same-architecture AWQ cache | 3/4 approximate, 4/4 exact hybrid | 1629 ms approximate, 2253 ms hybrid vs 629 ms native | fidelity pass, cost fail |
| Same-architecture FP8 cache | 3/4 approximate, 97.1% proposal agreement | 2096 ms vs 592 ms native | fidelity pass, generic-kernel cost fail |
| FP8 source + 8B draft + BF16 verifier | 4/4 after exact revalidation | 1611 ms vs 585 ms native | functional pass, speed fail |
| Optimized vLLM 8B→32B speculation | 4/4 exact and deterministic | 1.235× median paired speedup | deployment candidate |
| Reverse 32B-ridge-KV→8B draft, k=1 | 3/4 exact vs 4/4 ordinary | 11.8% slower than ordinary, acceptance 69.1% vs 82.4% | close raw reverse mapping |
| LMCache exact target-cache reuse | Replay became nondeterministic after cache load | Apparent long-prompt gain invalidated | integration blocker |
| FineWeb learned KV proposer | Held-out top-1 74.90→77.44% | Acceptance 75.5→74.6%, 5.0% slower | reject domain-mismatched model |
| Instruction learned KV proposer, 64 trajectories | Held-out top-1 64.90→71.09%; one real run changed strict equality 3/4→4/4 | Acceptance 75.54→76.26%; 0.9% median overhead | promising signal, not a speed win |
| Scaled instruction learned proposer, 256 trajectories | Held-out top-1 71.29→80.60%; KL 1.8208→0.7277 | Acceptance 210/278→212/277; 2.66% slower; both arms 3/4 strict | data scaling improved offline quality, not latency |
| Scaled proposer with native-margin gate | Same frozen checkpoint and target authority | Best gate was 2.37% slower; 1/4 prompts faster | runtime overhead remains dominant |
| Scaled proposer at k=4 | 211/341 accepted vs 210/341 ordinary | 3.56% slower | wider blocks did not amortize overhead |
| Layer-preserving learned KV proposer | Held-out top-1 reached 80.47% in the 64-trajectory study | Only 211/277 accepted; 3.3% slower | offline score did not generalize |

## Why cache transfer lost

A transferred cache helps only if avoided target prefill and improved proposal acceptance exceed all new costs:

\[
T_{saved\ target\ work} > T_{cache\ source\ prefill} + T_{map/copy} + T_{boundary} + T_{extra\ verification}.
\]

No tested variant met that inequality:

- Cross-model 8B→32B caches were cheap enough but not faithful enough.
- Same-architecture 32B AWQ/FP8 caches were faithful but expensive to produce and transfer.
- Exact revalidation restored quality but duplicated target work.
- Long prompts did not produce an AWQ crossover. At about 8K input tokens, native TTFT was 1192 ms versus 1591 ms with direct AWQ cache continuation.
- Raw 32B→8B mapped state reduced rather than improved draft acceptance, even at k=1.
- Exact external target-cache reuse showed attractive latency but failed deterministic replay in the installed LMCache/vLLM/Qwen3 integration.
- Learned target-KV conditioning recovered a small acceptance gain, but Python-level adapter and synchronization costs still exceeded the saved verifier work. Scaling from 64 to 256 on-policy trajectories improved held-out agreement but increased the real median overhead from 0.9% to 2.66%; confidence gating and k=4 did not reverse it.
- Optimized conventional speculation won because vLLM fused scheduling and verification without inserting another online cache producer.

## Shared-trunk recovery result

The failure was not in cache transport. A same-checkpoint cross-GPU control transferred K/V with numerical cosine 1.0 and reproduced 32/32 continuation tokens. Quality was lost when an independently trained model's cache was treated as target state, especially through diffuse value-cache errors that compounded autoregressively.

A co-designed shared-trunk path fixes that authority problem. In the Qwen3-8B proof, GPU 0 computed the exact first 35 target layers and GPU 1 retained the final target layer's cache. A fixed draft exit that skipped final attention but retained the final MLP achieved **14,973/16,384 = 91.39%** target-token agreement on a fresh 256-document confirmation run. Real k=4 speculative decoding accepted **204/224 proposals (91.07%)** and matched native output in **8/8 runs**. It was **1.031-1.033x faster** on the two rejection-free prompts, but the four-prompt geometric mean was **0.961x**. These are observed two-repetition, two-GPU latencies, so this is an exact, conditionally faster proof rather than an aggregate production win.

## Quality caveat

“Exact” here means equality to the corresponding native greedy run in the same runtime. Custom Transformers block verification exposed BF16 numerical sensitivity on one arithmetic prompt at some proposal widths, so those arms are not claimed bitwise-equivalent to tokenwise Transformers generation. The final vLLM acceptance matrix was deterministic and exactly matched its native vLLM baseline on every prompt and repetition.

## Recommendation

Use **prewarmed vLLM 8B-draft, 32B-target speculation with k=2** as a limited-scope candidate for decode-heavy traffic, then validate it under representative load and concurrency before deployment. Route long-prefill or short-output traffic to native generation because speculation worsened TTFT and did not improve the long-context case.

Do not deploy raw online KV transfer in this form. The learned branch demonstrated a real, held-out target-KV signal and reached near break-even after window-1 transfer and top-32 fused scoring, but the scaled data experiment showed that data scaling alone was insufficient. A production continuation should fuse that proposer into the serving engine, eliminate Python-level cross-device synchronization, and gate promotion on representative end-to-end latency rather than offline teacher agreement. Do not spend another training sweep on the same eager-runtime architecture without first reducing its measured online cost.

## Artifact reproducibility boundary

The committed result bundle contains all metrics, logs, split manifests, identities, and SHA-256 references needed to audit the reported numbers. The five proposer checkpoints and 256 `example-*.pt` capture tensors remain on the experiment host under `artifacts/target-kv-proposer-8b-instruction-256-v1/` and are intentionally not committed because of their size. Consequently, the repository result is auditable but the scaled training run is not self-contained without those remote tensors. The primary vLLM result is also a four-prompt, batch-one study rather than a load or concurrency qualification.

## Reproduction

### Source and unit checks

```bash
cd /home/ubuntu/kv_cache
uv run --project research/kv-transfer python -m pytest -q \
  research/tests/real_kv_transfer/test_qwen3_speculative_greedy_benchmark.py \
  research/tests/real_kv_transfer/test_qwen3_target_cache_mapped_draft_benchmark.py \
  research/tests/real_kv_transfer/test_target_kv_bundle.py \
  research/tests/real_kv_transfer/test_target_kv_proposer.py \
  research/tests/real_kv_transfer/test_target_kv_draft_backend.py \
  research/kv-transfer/tests/test_benchmark_qwen3_assisted_generation.py \
  research/kv-transfer/tests/test_benchmark_vllm_speculative.py
```

### Optimized vLLM native arm

```bash
cd /home/ubuntu/kv_cache
.venv-vllm/bin/python research/kv-transfer/benchmark_vllm_speculative.py \
  --model /home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-32B/snapshots/9216db5781bf21249d130ec9da846c4624c16137 \
  --prompts-file results/kv-transfer-speculative-20260830/prompts.txt \
  --tensor-parallel-size 2 --max-new-tokens 64 --warmups 1 --repetitions 3 \
  --no-enable-prefix-caching \
  --output results/kv-transfer-speculative-20260830/vllm/native-matrix.json
```

### Optimized vLLM speculative arm

```bash
.venv-vllm/bin/python research/kv-transfer/benchmark_vllm_speculative.py \
  --model /home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-32B/snapshots/9216db5781bf21249d130ec9da846c4624c16137 \
  --spec-model /home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218 \
  --spec-tokens 2 \
  --prompts-file results/kv-transfer-speculative-20260830/prompts.txt \
  --tensor-parallel-size 2 --max-new-tokens 64 --warmups 1 --repetitions 3 \
  --no-enable-prefix-caching \
  --output results/kv-transfer-speculative-20260830/vllm/draft8b-k2-matrix.json
```

## Artifact index

- `PROGRESS.md`: chronological research log and next-experiment decisions
- `results/kv-transfer/qwen3-32b-to-8b-three-arm-20260825T212500Z/`: registered real two-H100 large-prefill/small-decode quality, TTFT, TPS, and cost evidence
- `results/kv-transfer-speculative-20260830/small-to-large/`: corrected 8B-prefill → mapped-32B-verifier baselines, repair sweeps, held-out proposal-width matrix, FP8 control, and machine-readable `summary.json`
- `results/kv-transfer-speculative-20260830/small-to-large/best_experiment_graph_gallery.html`: three-view visual gallery covering latency, throughput, acceptance, and output fidelity
- `results/kv-transfer-speculative-20260830/vllm/native-matrix.json`: primary native acceptance artifact
- `results/kv-transfer-speculative-20260830/vllm/draft8b-k2-matrix.json`: primary speculative acceptance artifact
- `results/kv-transfer-speculative-20260830/fp8/cache-fp8-draft8b-k2.json`: literal three-model combined run
- `results/kv-transfer-speculative-20260830/fp8/direct-cache-k2.json`: same-architecture FP8 cache run
- `results/kv-transfer-speculative-20260830/awq/direct-cache-k2.json`: same-architecture AWQ cache run
- `results/kv-transfer-speculative-20260830/{matrix-k1,matrix-k2,matrix-k4,matrix-k8}.json`: original ridge-cache matrix
- `results/kv-transfer-speculative-20260830/{kv-gate-ridge,kv-gate-direct}.json`: mapped-cache scheduling gates
- `results/kv-transfer-speculative-20260830/blend/`: ridge/direct interpolation sweep
- `results/kv-transfer-speculative-20260830/reverse/`: exact-target-cache to mapped-8B reverse-transfer diagnostics
- `results/kv-transfer-speculative-20260830/lmcache/`: exact external target-cache reuse and replay diagnostics
- `results/kv-transfer-speculative-20260830/learned/`: FineWeb, bounded-window, instruction-domain, and integrated learned-proposer evidence
- `results/kv-transfer-speculative-20260830/learned/instruction-256/`: scaled 224-train/32-heldout training, evaluation, gating, k=2, and k=4 artifacts
- `results/kv-transfer-speculative-20260830/high-fidelity/`: held-out cache-fidelity metrics, calibrated FP8/BF16 runtime, 14B speculative controls, partial-target control, and machine-readable `summary.json`
- `results/kv-transfer-speculative-20260830/mapping-recovery/`: exact cache controls, K/V/layer/position localization, learned early exits, and the exact two-GPU shared-trunk speculative matrix
- `results/kv-transfer-speculative-20260830/final_summary.json`: machine-readable aggregate verdict and primary metrics
- `results/kv-transfer-speculative-20260830/upstream-matrix/`: Transformers assisted-generation baseline
- `results/kv-transfer-speculative-20260830/final_comparison.svg`: final optimized comparison graph
