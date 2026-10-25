# Q25 drift-mitigation campaign

This directory is self-contained orchestration around the frozen
`sweeps/1018_g2n8_3b.json` recipe. It does not change `kvt` or the frozen sweep and does not launch GPU work.

## Variants

- `baseline-replay`: exact JSON content of the frozen sweep, rewritten only with stable JSON formatting.
- `anchor-aware`: the frozen stage-1 fit followed by corpus self-distillation with `DistillStage.anchor_tokens=128`. The corpus objective is required by the current anchor-aware position bookkeeping and trains in the deploy-matched anchored configuration.
- `rollout-mlp`: the frozen reasoning-corpus recipe with a value-only MLP residual, configurable `onpolicy_frac`, and conservative auxiliary losses (`loss_attn_out=0.25`, `loss_hidden=0.1`) alongside the primary KL objective. It intentionally leaves `anchor_tokens=0` because rollout and per-layer auxiliary objectives do not currently compose with anchor-aware training.
- `smoke-anchor-aware` and `smoke-rollout-mlp`: bounded 16-train/4-held-out, 20-step real-GPU fits used to reject broken or unstable candidates before the full 640-step recipes. Anchor smoke uses 2K corpus documents; rollout smoke retains the 12K prompt cap required by the pinned reasoning rows.
- `adaptive-refresh.json`: evaluation-only policy. A deterministic weighted risk score selects native windows 128, 512, or 2,048. Disabled mode returns no override, preserving baseline behavior. The high-risk tier is backed by the paired smoke evaluation in `results/`, where a 2,048-token native refresh improved the four-task transfer mean from 0.3875 to 0.5375; 512 tokens did not improve the aggregate.

Derived candidates reuse the frozen stage-1 capture through the base-cache identity, but receive their own strict run-config `calib_key`, run hash, and campaign-specific store tag. `manifest.json` pins the source path, SHA-256, frozen run hash, frozen calibration key, and materialization parameter.

## Exact commands

Run all commands from the repository root. For recipes derived from the frozen stage-one mapper, set `KVT_STAGE1_MOMENTS=force` so the existing sufficient-statistics base cache is reused instead of attempting a full tensor refit.

Materialize the default campaign:

```bash
python campaign/q25-drift-mitigation/cli.py materialize \
  --base sweeps/1018_g2n8_3b.json \
  --output-dir campaign/q25-drift-mitigation/generated \
  --onpolicy-frac 0.25
```

Run the bounded real-GPU smoke fits before committing to the full recipes:

```bash
KVT_STAGE1_MOMENTS=force KVT_SHARD="q25-72B=cuda:1,2,3" python -m kvt --device cuda:0 learn \
  --prefill q25-3B --decode q25-72B --fit-device cpu \
  --run-config campaign/q25-drift-mitigation/generated/smoke-anchor-aware.json

KVT_STAGE1_MOMENTS=force KVT_SHARD="q25-72B=cuda:1,2,3" python -m kvt --device cuda:0 learn \
  --prefill q25-3B --decode q25-72B --fit-device cpu \
  --run-config campaign/q25-drift-mitigation/generated/smoke-rollout-mlp.json
```

Validate deterministic content and immutable provenance:

```bash
python campaign/q25-drift-mitigation/cli.py validate \
  --base sweeps/1018_g2n8_3b.json \
  --output-dir campaign/q25-drift-mitigation/generated
```

Select the staged smoke set:

```bash
python campaign/q25-drift-mitigation/cli.py select --stage smoke
```

Summarize JSON or JSONL candidate metrics:

```bash
python campaign/q25-drift-mitigation/cli.py summarize \
  --input campaign/q25-drift-mitigation/metrics.jsonl \
  --output campaign/q25-drift-mitigation/summary.json
```

Select promoted runs from the same metrics:

```bash
python campaign/q25-drift-mitigation/cli.py select \
  --stage promote \
  --metrics campaign/q25-drift-mitigation/metrics.jsonl \
  --output campaign/q25-drift-mitigation/promote.json
```

Choose a refresh window from measured signals:

```bash
python campaign/q25-drift-mitigation/cli.py refresh \
  --drift-score 0.70 \
  --attention-divergence 0.60 \
  --hidden-divergence 0.50
```

Preserve frozen baseline evaluation behavior explicitly:

```bash
python campaign/q25-drift-mitigation/cli.py refresh --disabled
```

Run focused CPU-only tests:

```bash
pytest -q campaign/q25-drift-mitigation/tests/test_campaign.py
```

Measure native 7B on the exact same deterministic 20-example selections used by the paired smoke screen:

```bash
python campaign/q25-drift-mitigation/native_baseline.py \
  --model q25-7B --examples 20 --device cuda:0 \
  --output campaign/q25-drift-mitigation/results/native7-eval.json
```

Regenerate both the mitigation summary and the grouped per-benchmark 3B/7B/transfer/72B figure:

```bash
python campaign/q25-drift-mitigation/plot_results.py
```

The grouped outputs are `results/drift_mitigation_by_benchmark.png` and `.pdf`. Every bar uses
the same benchmark implementation, letters scoring, deterministic prefix selection, and `n=20`.

Run the larger 100-example confirmation with the same benchmark and scoring contract:

```bash
python campaign/q25-drift-mitigation/native_baseline.py \
  --model q25-7B --examples 100 --device cuda:0 \
  --output campaign/q25-drift-mitigation/results/native7-eval-n100.json

python -m kvt --device cuda:0 --json evaluate-benchmark \
  --prefill q25-3B --decode q25-72B \
  --benchmarks arc_challenge quality contractnli longhealth \
  --examples 100 --transfer-split ctx --option-format letters \
  --mapper-file /path/to/frozen/mapper-without-safetensors-suffix \
  --native-sink 1 --native-window 2048 \
  > campaign/q25-drift-mitigation/results/baseline-win2048-eval-n100.json

python campaign/q25-drift-mitigation/plot_results.py \
  --paired-file baseline-win2048-eval-n100.json \
  --native7-file native7-eval-n100.json \
  --expected-examples 100 \
  --benchmark-output campaign/q25-drift-mitigation/results/drift_mitigation_by_benchmark_n100.png
```

The measured n=100 result is documented in `results/LARGE_SMOKE_RESULTS.md`. The 2,048-token
refresh raises frozen-transfer mean quality from 0.5100 to 0.6000 (+0.090 absolute, +17.6%
relative). It nearly reaches native 3B at 0.6075 but does not dominate native baselines.

## Routed system (nine benchmarks)

Transfer only helps when there is a long reusable context to amortize. The routing policy
sends everything else to plain native receiver decode:

```bash
python campaign/q25-drift-mitigation/cli.py route --context-tokens 180          # native-decode
python campaign/q25-drift-mitigation/cli.py route --context-tokens 9000        # transfer + 2,048 refresh
python campaign/q25-drift-mitigation/cli.py route --context-tokens 9000 --no-reusable-context
```

Build the routed nine-benchmark summary and figure from the measured artifacts:

```bash
python campaign/q25-drift-mitigation/build_nine_summary.py
python campaign/q25-drift-mitigation/plot_results.py \
  --paired-file baseline-win2048-eval-n100.json \
  --native7-file native7-eval-n100.json --expected-examples 100 \
  --nine-summary campaign/q25-drift-mitigation/results/nine-benchmark-summary-n100.json
```

The measured outcome is in `results/NINE_BENCHMARK_RESULTS.md`: the routed system scores
0.725 across nine benchmarks versus 0.577 for native 3B, 0.646 for native 7B, and 0.795 for
native 72B (91.2% of 72B). The round-5 XL mapper and fractional refresh windows were
evaluated and rejected (no aggregate gain; evidence in `results/xl-*.json`).

## Metrics and promotion gates

Each metric row must contain `variant`, `quality_ratio`, `drift_reduction`, and `latency_overhead`. `failure_rate` is optional and defaults to zero. JSON input may be a list, `{ "metrics": [...] }`, `{ "rows": [...] }`, or one row per line in JSONL.

A candidate is promoted only when its averaged metrics satisfy all gates:

- quality ratio at least `0.99`
- drift reduction at least `0.10`
- latency overhead at most `0.15`
- failure rate at most `0.01`

The baseline replay is always included in smoke and promote selections as the control.

## Adaptive refresh tiers

Risk is clamped to `[0, 1]` after computing:

```text
0.5 * drift_score + 0.3 * attention_divergence + 0.2 * hidden_divergence
```

The deterministic mapping is low (`<=0.33`) to 128, medium (`<=0.66`) to 512, and high (`>0.66`) to 2,048 native tokens. These tiers trade more receiver recomputation for less accumulated transfer error.
