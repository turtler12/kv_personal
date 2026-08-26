# Residual v2: large prefill, small decode

This is the authorized Qwen3-32B prefill → frozen ridge k=2 map → residual NN → Qwen3-8B decode campaign run on two H100 80GB GPUs. Every image and evidence file begins with `v2_` as requested.

## Quality

![Residual-v2 held-out quality](v2_quality_accuracy.png)

**Conclusion:** Residual v2 beat native 8B on PIQA by 3.2 points, 90.5% versus 87.3% with paired 95% CI +0.9 to +5.5, but gained 0.0 points on HellaSwag, 81.7% versus 81.7% with CI -2.6 to +2.5, so it failed the frozen requirement to recover at least 50% of the 8B→32B gap on both tasks.

| Task | Native 8B | Ridge k=2 | Residual v2 | Native 32B | Residual gap recovery |
|---|---:|---:|---:|---:|---:|
| HellaSwag, n=1,000 | 81.7% | 86.2% | 81.7% | 86.8% | 0.0% |
| PIQA, n=1,000 | 87.3% | 90.6% | 90.5% | 91.7% | 72.7% |

Residual v2 was also worse than the frozen ridge baseline on HellaSwag by 4.5 points, paired CI -6.4 to -2.6, and statistically tied on PIQA at -0.1 points, CI -1.0 to +0.7. Across both tasks it scored 86.1%, versus 84.5% native 8B, 88.4% ridge, and 89.25% native 32B.

These v2 values use one shared, constrained greedy multiple-choice scorer for all four arms. They are internally paired but should not be numerically mixed with the original graph's different scoring pipeline.

## Performance

![Quality-gated cold TTFT](v2_performance_ttft.png)

![Quality-gated decode throughput](v2_performance_decode_tps.png)

**Conclusion:** The frozen protocol stopped the residual-v2 systems sweep after the quality failure, so no residual TTFT or TPS is claimed; the earlier ridge-only comparator measured 193–3,059 ms TTFT and 46.8–48.0 decode tokens/s from 1K–16K tokens.

The plotted native/ridge/native-32B curves are measured context from the prior identical-model-pair systems run. The residual legend is intentionally marked “not run,” rather than estimating performance from training or inventing values.

## Cost

![Quality-gated active GPU compute](v2_cost_active_gpu_seconds.png)

**Conclusion:** Residual-v2 inference cost is intentionally unmeasured because it failed quality; the prior ridge-only comparator consumed 1.55–4.67 active GPU-seconds per request versus 2.37–5.42 for native 32B over 1K–16K prefixes.

No USD value is reported because no provider H100-hour price was frozen. For any chosen price `P`, convert a plotted value with `USD = active_GPU_seconds / 3600 × P`.

## What the residual did learn

The Stage A rank-16 MLP lowered source-teacher KL by 17.47% versus ridge on 8 held-out samples. After scaled training, the selected scale-1.0 candidate improved source-teacher KL by 22.64% on the 32-sample primary window and 21.16% on a second untouched window, with paired confidence intervals entirely below zero. At 1,024 tokens it repeated at 22.92% and 25.71% improvement on the two frozen windows. This mechanistic improvement did not reliably translate to end-task quality, especially HellaSwag.

## Frozen model and artifact pins

- Source: `Qwen/Qwen3-32B` revision `9216db5781bf21249d130ec9da846c4624c16137`
- Target: `Qwen/Qwen3-8B` revision `b968826d9c46dd6066d109eabc6255188de91218`
- Ridge mapper SHA-256: `be9a8e38244f046b334197351dbde0efe58d6baa27cfd13b2e6a9efca7564dca`
- Final residual checkpoint: rank-16 MLP, base features, scale 1.0, 28 MB
- Final checkpoint SHA-256: `e7b4c79952b57c3e737e409a2ef73cecbf1069a3a422331418fbf21523474006`
- Stage C cases SHA-256: `9ed3cd0f42f504e580580c90c9490e7b34a3548c77b554cbe536fc9276b63a9e`
- Stage C paired result SHA-256: `f0f5458a0066b1cfbf0eaff340d04a4f567b01706fe20a1f71392dd35e31ea9f`
- Quality report SHA-256: `95924c468da9ce23997e961ec4ffe24e5550a413d2c7db1ef6ef35ee99b3c167`

## Evidence and reproduction

- [`v2_stage_a_summary.json`](v2_stage_a_summary.json): complete seven-arm screen and 10,000-resample paired intervals.
- [`v2_stage_b_summary.json`](v2_stage_b_summary.json): two candidates, two fixed scales, and two frozen windows.
- [`v2_1024_confirmation_summary.json`](v2_1024_confirmation_summary.json): conditional long-prefix confirmation.
- [`v2_cases_manifest.json`](v2_cases_manifest.json): exact frozen HellaSwag and PIQA cases.
- [`v2_quality_results.jsonl`](v2_quality_results.jsonl): all 2,000 paired per-example predictions.
- [`v2_quality_report.json`](v2_quality_report.json): accuracies, disagreements, and paired 10,000-resample intervals.
- [`v2_generate_graphs.py`](v2_generate_graphs.py): deterministic graph generator.

Regenerate the images with:

```bash
uv run --project research/kv-transfer --locked python \
  results/prefill_big_decode_small/v2_generate_graphs.py
```
