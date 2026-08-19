# Qwen3 8B → 32B KV-cache transfer results

**Conclusion: REJECT for quality.** The experiment found large time and cost savings at long prefixes, but none of the transfer arms preserved enough target-model behavior under the frozen quality gates.

## What each label means

- **Target (32B prefill):** directly prefill the final 32B model. This is the quality reference.
- **Direct layer copy:** copy the 8B cache without a learned feature map. Because depth differs (36 → 64 layers), each target layer takes the nearest normalized source layer.
- **Ridge:** map the 8B cache with the selected ridge mapper, `k=1`.
- **Ridge + NN:** apply a rank-8 linear residual NN on top of ridge, checkpoint step 40, scale 0.75.

## Provenance

- Source: `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`
- Target: `Qwen/Qwen3-32B` at `9216db5781bf21249d130ec9da846c4624c16137`
- Parameters: 8,190,735,360 → 32,762,123,264
- Layers: 36 → 64; KV heads: 8 → 8; head dimension: 128 → 128
- Both advertise 40,960-token context; tokenizer assets were byte-identical.
- Hardware: two NVIDIA H100 80GB GPUs; BF16; source on GPU 0 and target on GPU 1.

## Mapper selection

The frozen ridge sweep tested `k=1,2,4` on eight selection prompts. `k=1` won with mean next-token NLL 5.823 and attention-output cosine 0.281. `k=2` degraded to NLL 16.938 and cosine 0.020. `k=4` was invalid because its first selection sample produced non-finite NLL. The residual validation sweep selected rank 8 and scale 0.75 over rank 4.

## Quality retained

Quality uses 12 frozen WikiText test chunks and compares each transferred cache with native 32B behavior over a 32-token target-greedy forced rollout. Lower KL32 and higher top-1 agreement are better. Frozen acceptance required KL32 ≤ 0.20 and top-1 ≥ 75%.

| Method | KL32 ↓ | SE | Top-1 agreement ↑ | Gate |
|---|---:|---:|---:|---|
| Target (32B prefill) | 0.000 | 0.000 | 100.0% | reference |
| Direct layer copy | 2.574 | 0.134 | 41.7% | FAIL |
| Ridge (k=1) | 3.803 | 0.328 | 27.6% | FAIL |
| Ridge + NN | 3.719 | 0.325 | 28.1% | FAIL |

![Held-out quality](figures/01-quality-retention.png)

The learned residual slightly improved ridge on final KL32 (3.803 → 3.719), but both were worse than direct layer copy (2.574). Direct preserved 41.7% top-1 behavior; ridge preserved 27.6%; ridge + NN preserved 28.1%. This is a decisive quality failure, not a borderline result.

## Time saved

These are cold end-to-end TTFT measurements. Transfer paths include 8B source prefill, device transfer, mapping where applicable, cache injection, synchronization, and the first 32B token. Every completed cell uses 10 warmups and 30 repetitions.

- Ridge + NN latency break-even: about **1160 tokens**.
- At 8K: target = 1,235.5 ms, ridge + NN = 472.5 ms, saving **763.0 ms (2.61× speedup)**.
- At 16K: target = 2,864.4 ms, ridge = 919.9 ms; ridge + NN exceeded target-GPU memory during residual application.

| Prefix | Method | p50 ms | p95 ms | Mean ms | Saved ms | Speedup |
|---:|---|---:|---:|---:|---:|---:|
| 128 | Target (32B prefill) | 41.4 | 41.4 | 41.4 | +0.0 | 1.00× |
| 128 | Direct layer copy | 54.2 | 54.3 | 54.2 | -12.8 | 0.76× |
| 128 | Ridge (k=1) | 97.6 | 102.8 | 98.9 | -56.3 | 0.42× |
| 128 | Ridge + NN | 132.7 | 136.8 | 133.4 | -91.3 | 0.31× |
| 512 | Target (32B prefill) | 74.5 | 75.2 | 74.6 | +0.0 | 1.00× |
| 512 | Direct layer copy | 60.4 | 64.9 | 61.1 | +14.1 | 1.23× |
| 512 | Ridge (k=1) | 104.9 | 108.6 | 105.7 | -30.4 | 0.71× |
| 512 | Ridge + NN | 138.2 | 150.7 | 140.6 | -63.7 | 0.54× |
| 2,048 | Target (32B prefill) | 275.2 | 278.5 | 275.1 | +0.0 | 1.00× |
| 2,048 | Direct layer copy | 111.2 | 111.5 | 111.2 | +164.0 | 2.48× |
| 2,048 | Ridge (k=1) | 155.3 | 160.2 | 156.0 | +119.9 | 1.77× |
| 2,048 | Ridge + NN | 188.0 | 192.8 | 189.0 | +87.2 | 1.46× |
| 4,096 | Target (32B prefill) | 566.9 | 572.4 | 566.5 | +0.0 | 1.00× |
| 4,096 | Direct layer copy | 189.1 | 190.9 | 189.3 | +377.7 | 3.00× |
| 4,096 | Ridge (k=1) | 233.4 | 235.4 | 233.6 | +333.5 | 2.43× |
| 4,096 | Ridge + NN | 265.7 | 268.3 | 266.2 | +301.1 | 2.13× |
| 8,192 | Target (32B prefill) | 1235.5 | 1240.0 | 1234.2 | +0.0 | 1.00× |
| 8,192 | Direct layer copy | 361.8 | 362.9 | 361.9 | +873.7 | 3.41× |
| 8,192 | Ridge (k=1) | 429.6 | 430.8 | 429.7 | +805.8 | 2.88× |
| 8,192 | Ridge + NN | 472.5 | 473.7 | 472.5 | +763.0 | 2.61× |
| 16,384 | Target (32B prefill) | 2864.4 | 2868.3 | 2864.3 | +0.0 | 1.00× |
| 16,384 | Direct layer copy | 786.0 | 793.2 | 786.8 | +2078.4 | 3.64× |
| 16,384 | Ridge (k=1) | 919.9 | 920.8 | 920.0 | +1944.5 | 3.11× |
| 16,384 | Ridge + NN | OOM | OOM | OOM | OOM | OOM |

![Time saved](figures/02-time-saved.png)

## Cost saved

Dollar estimates use measured mean GPU-seconds and a configurable **$3.50 per H100-hour**. Active compute sums attributed source and target active time. Reserved capacity charges both GPUs for the full request wall time.

- Ridge + NN active-cost break-even: about **1179 tokens**.
- At 8K active compute: target = $1.1999/1K requests; ridge + NN = $0.4594/1K, saving about **61.7%**.
- At 16K active compute: target = $2.7848/1K; ridge = $0.8944/1K, saving about **67.9%**. Ridge + NN is unavailable at 16K on this 80GB target GPU.

| Prefix | Method | Active $/1K | Reserved $/1K | Total GPU-s mean | Transferred GiB |
|---:|---|---:|---:|---:|---:|
| 128 | Target (32B prefill) | 0.0402 | 0.0805 | 0.0414 | 0.000 |
| 128 | Direct layer copy | 0.0527 | 0.1054 | 0.0542 | 0.017 |
| 128 | Ridge (k=1) | 0.0961 | 0.1923 | 0.0989 | 0.017 |
| 128 | Ridge + NN | 0.1297 | 0.2594 | 0.1334 | 0.017 |
| 512 | Target (32B prefill) | 0.0725 | 0.1450 | 0.0746 | 0.000 |
| 512 | Direct layer copy | 0.0594 | 0.1188 | 0.0611 | 0.070 |
| 512 | Ridge (k=1) | 0.1028 | 0.2055 | 0.1057 | 0.070 |
| 512 | Ridge + NN | 0.1367 | 0.2734 | 0.1406 | 0.070 |
| 2,048 | Target (32B prefill) | 0.2674 | 0.5348 | 0.2751 | 0.000 |
| 2,048 | Direct layer copy | 0.1081 | 0.2162 | 0.1112 | 0.281 |
| 2,048 | Ridge (k=1) | 0.1516 | 0.3033 | 0.1560 | 0.281 |
| 2,048 | Ridge + NN | 0.1837 | 0.3675 | 0.1890 | 0.281 |
| 4,096 | Target (32B prefill) | 0.5508 | 1.1016 | 0.5665 | 0.000 |
| 4,096 | Direct layer copy | 0.1841 | 0.3682 | 0.1893 | 0.562 |
| 4,096 | Ridge (k=1) | 0.2271 | 0.4543 | 0.2336 | 0.562 |
| 4,096 | Ridge + NN | 0.2588 | 0.5176 | 0.2662 | 0.562 |
| 8,192 | Target (32B prefill) | 1.1999 | 2.3998 | 1.2342 | 0.000 |
| 8,192 | Direct layer copy | 0.3519 | 0.7037 | 0.3619 | 1.125 |
| 8,192 | Ridge (k=1) | 0.4178 | 0.8356 | 0.4297 | 1.125 |
| 8,192 | Ridge + NN | 0.4594 | 0.9188 | 0.4725 | 1.125 |
| 16,384 | Target (32B prefill) | 2.7848 | 5.5695 | 2.8643 | 0.000 |
| 16,384 | Direct layer copy | 0.7650 | 1.5300 | 0.7868 | 2.250 |
| 16,384 | Ridge (k=1) | 0.8944 | 1.7888 | 0.9200 | 2.250 |

![Cost saved](figures/03-cost-saved.png)

## Decision

**Reject this 8B → 32B mapper for deployment.** The economics are attractive at long prefixes, but the transferred state does not preserve the 32B model's behavior. The larger size and depth gap makes the cache transformation substantially more underdetermined than the earlier width-pruned 4B → 8B sibling case. A future attempt should use architecture-aligned distillation, richer nonlinear maps, more calibration data, or a source model explicitly trained to export target-compatible KV state.

## Limitations

- Quality is a 12-chunk teacher-forced behavior-retention test, not task accuracy.
- Only one model pair, dataset window, seed, H100 host, and ridge/residual protocol were tested.
- Ridge + NN exceeded one H100 80GB during residual application at 16K; other arms completed.
- Dollar costs are estimates from measured GPU-seconds at a configurable $3.50/H100-hour.
- Direct layer copy uses nearest normalized depth because 36 source layers cannot be copied one-to-one into 64 target layers.

## Reproduction

See `../reproduction/COMMANDS.md`. Raw JSON, sample hashes, selection diagnostics, checkpoint hash, logs, figures, and a repository-wide `SHA256SUMS` are included in this directory.
