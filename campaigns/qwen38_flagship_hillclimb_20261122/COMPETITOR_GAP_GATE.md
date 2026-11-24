# Frozen competitor gap gate

`competitor_gap_gate.py` is the local, deterministic release gate for the 13-evaluation Qwen3.8 flagship scorecard. It compares exact base-10 scores against `qwen38_competitor_targets_frozen_20261122.json`. Every source score must be **strictly greater** than its target. Equality fails.

## Scorecard contract

```json
{
  "format": "qwen38-source-scorecard-v1",
  "scores": {
    "parity_mbpp257@off": {"score": "0.83"},
    "parity_humaneval164@off": "0.91"
  }
}
```

All 13 frozen evaluation IDs are required for a passing result. Missing IDs are printed as `MISSING`. Unknown IDs, non-finite scores, symlinked inputs, a wrong format, or a modified target contract are hard errors. Decimal strings are recommended to preserve the scorecard's exact precision.

## Run locally

From the repository root:

```bash
.venv/bin/python -m campaigns.qwen38_flagship_hillclimb_20261122.competitor_gap_gate \
  /path/to/final-source-scorecard.json \
  --json-output /path/to/new-gap-report.json
```

Exit codes:

- `0`: all 13 targets are strictly beaten.
- `1`: the scorecard is valid, but one or more targets are tied, missed, or missing.
- `2`: the scorecard, frozen targets, or requested report output is invalid.

The tab-separated stdout report is target-ordered and includes exact `source`, `target`, `delta` (`source - target`), and non-negative `deficit` (`max(target - source, 0)`) values. The optional JSON report is no-clobber so an earlier gate artifact cannot be silently replaced.
