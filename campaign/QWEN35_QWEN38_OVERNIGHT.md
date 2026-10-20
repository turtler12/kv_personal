# Qwen3.5 9B to Qwen3.8 27B overnight screens

This kit freezes the first public-screen pass from `scratchpads/1019_qwen35_9b_to_qwen38_27b_plan.md` without fitting or selecting a mapper.

## Inputs

- One immutable `qwen35-hybrid-v1` mapper artifact supplied by absolute path.
- Offline benchmark data already built under the configured Hugging Face cache.
- Two CUDA devices. The source uses `cuda:0`; the receiver uses `cuda:1`.
- DevEval's frozen harness and scorer environment.

The manifest runs:

- QuALITY and ContractNLI reasoning-off, all 500 canonical rows, with letter scoring and context-only transfer.
- ZebraLogic first screen, 50 rows, first pass at 4,096 tokens and out-of-budget retry at 8,192.
- DevEval screen, 50 rows, first pass at 1,024 tokens and out-of-budget retry at 4,096, followed by the frozen scorer.
- Canonical split-GPU TTFT on the existing `needle2s` x-axis at 1k, 8k, 16k, and 32k, with 10 warmups and 30 repetitions.
- M0 and M1024 mapped arms. M1024 maps before the final 1,024 context tokens and replays those tokens natively on the receiver.

## Dry run

```bash
python tools/qwen_campaign_overnight.py \
  --manifest campaign/qwen35-qwen38-overnight-v1.json \
  --mapper /absolute/path/to/selected-map.safetensors \
  --run-root /absolute/path/to/qwen-overnight \
  --repo "$PWD" \
  --dry-run
```

Dry-run mode expands and validates every command but does not load models, launch scorers, or write run artifacts.

## Overnight execution

```bash
python tools/qwen_campaign_overnight.py \
  --manifest campaign/qwen35-qwen38-overnight-v1.json \
  --mapper /absolute/path/to/selected-map.safetensors \
  --run-root /absolute/path/to/qwen-overnight \
  --repo "$PWD" \
  --keep-going
```

Each job writes `RUN_ROOT/runs/<job>.json` with the exact argv, selected environment, stdout/stderr, parsed final JSON payload, mapper digest, manifest digest, timestamps, and digests of discovered output artifacts. With `--keep-going`, the aggregate job still runs after failed screens and marks missing benchmark arms and TTFT points as pending. The final manifest job writes:

- `RUN_ROOT/report/report.json`
- `RUN_ROOT/report/REPORT.md`

To regenerate the report without GPU work:

```bash
python tools/qwen_campaign_report.py \
  --run-root /absolute/path/to/qwen-overnight \
  --mapper /absolute/path/to/selected-map.safetensors \
  --json-out /absolute/path/to/qwen-overnight/report/report.json \
  --markdown-out /absolute/path/to/qwen-overnight/report/REPORT.md
```

The report carries 95% bootstrap intervals, TTFT median and p90 intervals, mapper/run/output SHA-256 digests, and explicit pending states when a scorer or run is incomplete.
