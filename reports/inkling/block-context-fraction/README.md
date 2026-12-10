# Native-context fraction and measured quality

Open `index.html` for the self-contained chart, metric definitions, per-benchmark
scores/lengths/caps and links to all three-arm answers. The standalone figure is
`quality-vs-native-context.png`. `data.json` retains per-question token counts,
source hashes and exact cohort metrics; `sources/` contains the frozen recipes
and full paired answers.

The horizontal coordinate is the arithmetic mean across questions of:

`unique original context positions presented to Small / original context positions`

Native block body, overlap and native document tail contribute to that union.
Repeated opening/overlap tokens count once for access and repeatedly for work.
Question/template suffix tokens are included in full-prompt work/access counts
but excluded from the context-only denominator. Context positions are distinct
even if their token IDs have equal values. This is not a measured latency axis.

The four completed development cohorts have n=12, comprising four examples each
from QuALITY, RULER and LongBench v2. They share exact source input IDs, output
budgets and native controls. Original plan, every input-token hash, paired-data
index, summary and recipe hashes are checked during generation. Both native
models happen to have equal aggregate scores, so their horizontal lines overlap;
their raw answers and generation lengths remain separate.

The calibrated quarter is excluded because its paired answers were not complete
at this snapshot. All-independent-blocks is a native-block diagnostic, not a
transfer result. Seeing all original text in separate blocks does not reproduce
one continuous native causal prefill.

Reproduce from the preserved development export:

```sh
.venv/bin/python scripts/inkling_block_fraction_report.py \
  --inputs /Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb/replication-dev12 \
  --output reports/inkling/block-context-fraction
```

Validation: four token-accounting tests pass; Ruff and compilation pass; all
relative links in all five HTML pages resolve. The PNG and rendered HTML were
visually inspected using headless Chrome. No GPU calls were made.
