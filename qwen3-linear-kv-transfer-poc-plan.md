# Qwen3 cross-model KV-cache transfer proof-of-concept plan

**Paper:** Heo et al., *Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse*, [arXiv:2608.03893](https://arxiv.org/abs/2608.03893).

**Repository role:** This is the real-checkpoint, learned-mapper research track for TrustRouter. It does not replace the safer exact-layer reuse design in [`kv-cache-transfer-research-plan.md`](docs/kv-cache-transfer-research-plan.md). Full target prefill remains the fallback, and learned cache maps remain research-only until every gate in this document passes.

## Exact resource request

Provision this machine for the proof of concept:

| Resource | Required allocation |
|---|---|
| GPU | **1 x NVIDIA L40S with 48 GB VRAM** |
| GPU duration | **24 hours** for the 50-sequence pilot, plus **24 hours** only if the 200-sequence confirmation is approved |
| CPU | **16 vCPU** |
| Host memory | **128 GB RAM** |
| Local storage | **200 GB free local NVMe SSD** |
| OS | Ubuntu 22.04 or 24.04, x86-64 |
| GPU software | NVIDIA driver and a PyTorch build compatible with CUDA 12.x |
| Network | Outbound HTTPS to Hugging Face and dataset hosts, with at least 25 GB download allowance |
| Credentials | A read-only Hugging Face token is recommended for rate limits, but the selected checkpoints are public |

This is a single-GPU experiment. Do not provision multiple GPUs or an H100 for the first run.

A cost-constrained minimum is one RTX 4090 with 24 GB VRAM, 8 CPU cores, 64 GB RAM, and 100 GB free NVMe. It should fit, but reserve up to 36 hours for the pilot. An L4 or A10G with 24 GB also fits but may take longer. The recommended L40S specification provides enough margin to keep both models, mapper workspaces, and evaluation batches resident without optimizing around memory pressure.

The current 32 GB M2 Max is suitable for unit tests and tiny smoke runs. It is not the acceptance machine because it cannot reproduce the CUDA and FlashAttention serving path used for the latency claim.

## What success means

The proof of concept must establish both claims below on a real, held-out checkpoint pair:

1. **Quality:** A mapped source cache lets the target behave close enough to its own prefilled cache.
2. **Speed:** Mapping an already-resident source cache is materially faster than running the target's full prefill for the same prefix.

The POC passes only if all correctness gates pass and, at an 8,192-token prefix on the specified L40S:

- mapper plus target boundary-token decode has p50 latency at or below **250 ms**;
- mapper plus boundary-token decode has p95 latency at or below **400 ms**;
- p50 and p95 are each at least **2 times faster** than full target prefill;
- transferred-prefix perplexity is at most **1.25 times** target-prefill perplexity;
- mapped-cache next-token top-1 agreement with the target oracle is at least **80%**;
- mapped transfer beats direct source-cache injection on held-out KL divergence, perplexity, and attention-output cosine;
- mean floor-normalized retention is at least **80%** on evaluation tasks where the target is meaningfully above chance.

If latency passes but quality fails, the mapper is not a viable transfer. If quality passes but latency fails, the implementation requires profiling and is not yet a useful serving optimization.

These are TrustRouter's predeclared POC gates, not thresholds claimed by the paper. The paper does not report a next-token top-1 acceptance threshold and does not test Qwen3 0.6B to 1.7B. It reports downstream accuracy retention for larger matched-KV pairs. See [`results/kv_transfer_h100_report.md`](results/kv_transfer_h100_report.md) for the source-grounded comparison.

## Model pair

Use one paper-aligned, matched-KV pair:

| Role | Checkpoint | Immutable revision | Layers | KV heads | Head dimension |
|---|---|---|---:|---:|---:|
| Source | `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | 28 | 8 | 128 |
| Target | `Qwen/Qwen3-1.7B` | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | 28 | 8 | 128 |

The live repositories expose identical tokenizer, merges, and vocabulary objects for this pair. Both use dense full attention, the same 1,000,000 RoPE base, no sliding-window attention, and a 40,960-token maximum context. The experiment must still verify these properties from the pinned local artifacts before fitting anything.

Use the post-trained checkpoints in plain completion mode, matching the paper's Qwen3 setup. Do not mix a base checkpoint with a post-trained checkpoint. Do not use quantized weights for calibration or the acceptance run.

## Why this fits on one GPU

The initial production candidate is `k=4`, meaning each target layer draws from four selected source layers. The per-target-head input width is:

```text
4 source layers * 8 source KV heads * 128 dimensions = 4,096 features
```

The full K-plus-V mapper contains:

```text
2 * 28 target layers * 8 target heads * 4,096 inputs * 128 outputs
= 234,881,024 parameters
```

| Item | Size |
|---|---:|
| Source checkpoint weights | about 1.40 GiB |
| Target checkpoint weights | about 3.79 GiB |
| Both checkpoint weights | about 5.19 GiB |
| `k=4` mapper in float32 | 896 MiB |
| `k=4` mapper in bfloat16 | 448 MiB |
| One float32 `4,096 x 4,096` covariance matrix | 64 MiB |
| One 50-sequence float32 design matrix at stride 4 | 200 MiB |

The implementation must process target layers serially and release temporary matrices. Expected peak allocation is below 24 GB, but 48 GB avoids allocator and evaluation-batch pressure.

## Exact storage budget

### Calibration cache sizes

Store RoPE-stripped K and V in fp16 or bfloat16 disk shards for both models.

| Calibration scale | Token observations after stride 4 | Cache storage for both models |
|---|---:|---:|
| Smoke: 8 x 128 tokens | 256 | about 56 MiB |
| Pilot: 50 x 1,024 tokens | 12,800 | about 2.73 GiB |
| Confirmation: 200 x 1,024 tokens | 51,200 | about 10.94 GiB |
| Paper scale, not planned initially: 500 x 1,024 | 128,000 | about 27.34 GiB |

### Peak disk allocation

| Use | Budget |
|---|---:|
| Pinned model blobs and download staging | 12 GiB |
| Pilot and confirmation cache shards | 15 GiB |
| Mapper sweeps, including fp32 and bf16 copies | 8 GiB |
| FineWeb-Edu, WikiText, and task caches | 15 GiB |
| Python environment and compiled packages | 10 GiB |
| Metrics, profiles, logs, and plots | 10 GiB |
| Temporary solve and evaluation files | 40 GiB |
| Free-space safety margin | 90 GiB |
| **Provisioned total** | **200 GiB** |

Keep cache shards and mapper workspaces on local NVMe. Do not place the hot fitting path on object storage or a network filesystem. Upload final artifacts after the run.

## Expected time budget

These are planning estimates, not measured claims. Stage 1 records actual throughput and aborts if the projected run exceeds the allocation.

| Work | L40S estimate | 4090 estimate |
|---|---:|---:|
| Environment, pinned downloads, compatibility manifest | 30 to 60 min | 30 to 60 min |
| Real-model smoke and same-model controls | 30 to 60 min | 30 to 90 min |
| Capture 50 calibration sequences for both models | 30 to 90 min | 30 to 120 min |
| Layer scoring and `k={1,2,4}` ridge fits | 1 to 3 hr | 2 to 5 hr |
| Held-out quality evaluation | 1 to 3 hr | 2 to 4 hr |
| Latency sweep and profiling | 1 to 2 hr | 1 to 3 hr |
| **Pilot total after code is ready** | **4 to 8 GPU hr** | **7 to 15 GPU hr** |
| Optional 200-sequence confirmation | **8 to 16 additional GPU hr** | **12 to 24 additional GPU hr** |

Reserve 24 GPU hours for the pilot so one failed configuration can be corrected without reprovisioning. Do not start the 200-sequence confirmation unless the pilot passes the correctness gates and shows either the required quality or a clear, predeclared path to it.

Implementation is separate from machine time. Budget three to five engineering days to add the real-checkpoint adapter, cache capture, ridge fitter, evaluation, tests, and profiling to the existing deterministic TrustRouter probe.

## Paper-faithful mapper

For each target layer:

1. Fit a single-source, same-head OLS probe for every source layer.
2. Average R-squared over KV heads, then over RoPE-stripped K and V.
3. Select the top `k` source layers for that target layer.
4. Concatenate all eight KV heads from all selected source layers.
5. Fit independent centered ridge maps for every target `(layer, KV head, K-or-V)`.
6. Use `lambda=0.01` and solve in float32.
7. Strip source RoPE before key mapping and reapply target RoPE at the original absolute positions.
8. Map values directly.

Use `torch.linalg.solve` or a Cholesky solve. Never form an explicit matrix inverse. Fit `k={1,2,4}` in the pilot. Add `k=8` only if `k=4` is still improving materially and the remaining GPU allocation permits it.

The pilot uses 50 FineWeb-Edu sequences of 1,024 tokens with stride-4 sampling. The confirmation uses 200 sequences. This is smaller than the paper's 500-sequence run, but the paper reports a wide plateau after 200 sequences and only about a 1.6 percentage-point HellaSwag difference at 50 sequences on its ablation pair.

## Runtime handoff protocol

A cache alone does not provide the target hidden state needed for the first post-prefix logit. The acceptance path is:

1. Keep the canonical transcript and token IDs as the source of truth.
2. Map the source cache for `input_ids[:-1]`.
3. Insert the mapped tensors into the target's cache object at the exact original positions.
4. Run the target on `input_ids[-1:]` with the mapped prefix cache.
5. Use that output for the first next-token logits and append the target's native boundary-token KV.
6. Continue normal target cached decoding.

The active source cache must include every prompt and generated token processed before the switch. This paper-replication track does not require the separate boundary-hidden-state buffer used by TrustRouter's exact shared-layer method.

## Implementation location

Keep heavy research dependencies out of TrustRouter's default gateway install. Add an optional environment or separate lock file for PyTorch, Transformers, Datasets, Safetensors, lm-evaluation-harness, and plotting tools.

Suggested layout:

```text
research/router/research/real_kv_transfer/
  compatibility.py
  cache_capture.py
  rope.py
  layer_selection.py
  ridge.py
  cache_adapter.py
  evaluate.py
  latency.py
  cli.py
tests/real_kv_transfer/
configs/kv-transfer/qwen3-0p6b-to-1p7b.yaml
artifacts/kv-transfer/<run-id>/
```

Do not commit checkpoint weights, dataset shards, calibration caches, or mapper binaries. Commit configuration, checksums, metrics, plots, and a concise report.

## Execution stages and gates

### Stage 0: Preserve existing controls

Run the checked-in deterministic probe and tests:

```bash
uv run pytest research/tests/test_kv_transfer.py
uv run python -m router.research.kv_transfer --json
```

**Gate:** Existing same-model, shared-layer, changed-layer, and held-out mapping controls remain green.

### Stage 1: Compatibility and throughput smoke

1. Download the two pinned checkpoint revisions.
2. Hash tokenizer artifacts and record architecture, RoPE, dtype, and cache layout.
3. Run 8 sequences of 128 tokens through both models.
4. Measure tokens per second, peak VRAM, shard write speed, and one `k=1` solve.
5. Extrapolate pilot time from measured capture and solve throughput.

**Gate:** Token IDs are identical, cache shapes are `[batch, 8, sequence, 128]`, peak VRAM is below 36 GB on the L40S, and projected pilot time is below 12 hours. Otherwise stop and fix the pipeline before spending the allocation.

### Stage 2: Exact target-cache controls

1. Prefill the target normally.
2. Save and reload its own cache.
3. Inject the target cache through the transfer adapter.
4. Validate the boundary-token protocol against ordinary target prefill.
5. Check RoPE strip and reapply round trips in float32 and bfloat16.
6. Permute one head, layer, and position as negative controls.

**Gate:** The positive control preserves target top-1 outputs and matches logits within a measured same-runtime tolerance. Every negative control must be detected. No learned mapping runs until this passes.

### Stage 3: Pilot calibration and fitting

1. Select 50 immutable FineWeb-Edu example IDs for fitting.
2. Select 25 separate examples for mapper selection.
3. Capture stride-4 content-space K and V shards.
4. Produce source-to-target R-squared heatmaps.
5. Fit `k={1,2,4}` ridge mappers.
6. Select one `k` using only mapper-selection prefix NLL, attention-output cosine, and mapping time.

**Gate:** Held-out K and V R-squared are finite, mapped cache beats direct injection, and mapper serialization is deterministic.

### Stage 4: Held-out quality

Evaluate target prefill, target-cache reinjection, direct source injection, and mapped transfer on identical examples:

- 50 non-overlapping WikiText-2 chunks with a 1,024-token mapped prefix and 1,024-token scored continuation;
- 500 held-out HellaSwag examples;
- 500 held-out PIQA examples;
- at least 100 prompts for next-token KL, top-1 agreement, and attention-output cosine;
- 50 prompts with a 128-token greedy continuation to detect immediate rollout collapse.

Report absolute task deltas, raw retention, floor-normalized retention, bootstrap confidence intervals, prefix perplexity, KL divergence, top-k overlap, and per-layer attention-output cosine.

**Gate:** Meet every quality threshold in **What success means**. Do not select a new `k` after seeing these test results.

### Stage 5: Latency proof

Use batch size 1 and prefix lengths 128, 512, 2,048, and 8,192. Run 50 warmups and 100 measured repetitions per cell. Synchronize CUDA around every measurement.

The primary transfer timing starts with the complete source cache and mapper weights resident on the same GPU. It includes:

- source RoPE removal;
- feature concatenation;
- K and V mapping;
- target RoPE application;
- target cache-object construction;
- one target boundary-token forward pass.

The baseline includes target full prefill through the transformer and the equivalent first-logit work. Report mapper-only, boundary decode, baseline prefill, total TTFT, peak VRAM, p50, p95, and p99. Report cold mapper loading separately. Do not include source prefill in the transfer time because that work already occurred while the source model owned the session.

**Gate:** Meet the 8K absolute and relative latency thresholds in **What success means**. If not, profile one optimization round using batched per-layer matmuls, `torch.compile`, and CUDA graphs, then rerun the frozen benchmark once.

### Stage 6: Confirmation

Run 200 calibration sequences only when Stages 0 through 5 pass or when the pilot misses a quality threshold narrowly and its sample-scaling curve predicts a meaningful gain. Refit only the pilot-selected `k`. Repeat the frozen held-out quality and latency suites.

**Gate:** Confirmation must preserve both quality and latency. Report a negative result if more data does not close the gap.

## Required artifacts

The completed POC must produce:

- compatibility manifest with model and tokenizer hashes;
- exact calibration and held-out example IDs;
- environment lock and GPU/driver metadata;
- layer-selection heatmaps and selected layer lists;
- mapper checksums and sizes;
- correctness-control results;
- held-out quality metrics with confidence intervals;
- latency distributions and a prefill-versus-transfer plot;
- peak GPU and host-memory measurements;
- a one-page verdict: pass, quality failure, latency failure, or implementation failure.

## Safety and production boundary

- Preserve the complete transcript for every session.
- Fall back to full target prefill on any manifest mismatch, timeout, cache error, or low-confidence result.
- Do not expose partially mapped cache state to generation.
- Do not enable mapped cross-model caches in the TrustRouter gateway based on this POC alone.
- Keep exact shared-layer reuse plus target upper-layer recomputation as the production candidate until learned mapping passes broader held-out, long-context, multi-turn, and cross-worker tests.

## Go or no-go summary

**Provide:** one L40S 48 GB machine with 16 vCPU, 128 GB RAM, 200 GB local NVMe, and a 24-hour pilot allocation.

**Expected pilot:** four to eight GPU hours after the implementation is ready.

**Proof target:** at 8K context, map the Qwen3 0.6B cache into a usable Qwen3 1.7B cache in at most 250 ms p50 and at least twice as fast as target prefill, while retaining the predeclared held-out quality.

**Next spend:** approve a second 24-hour allocation for the 200-sequence confirmation only after the pilot gates pass.
