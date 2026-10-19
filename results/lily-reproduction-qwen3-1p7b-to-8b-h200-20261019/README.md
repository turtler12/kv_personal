# Lily-protocol quality reproduction

**Verdict: this run exactly reproduces Lily's canonical thinking-off quality table.**

| benchmark | n | 1.7B observed / Lily | mapped observed / Lily | 8B observed / Lily |
|---|---:|---:|---:|---:|
| HellaSwag | 500 | 0.594 / 0.594 (+0.000) | 0.684 / 0.684 (+0.000) | 0.744 / 0.744 (+0.000) |
| PIQA | 500 | 0.734 / 0.734 (+0.000) | 0.768 / 0.768 (+0.000) | 0.790 / 0.790 (+0.000) |
| ARC-Challenge | 500 | 0.382 / 0.382 (+0.000) | 0.460 / 0.460 (+0.000) | 0.552 / 0.552 (+0.000) |
| QuALITY | 500 | 0.552 / 0.552 (+0.000) | 0.634 / 0.634 (+0.000) | 0.768 / 0.768 (+0.000) |
| ContractNLI | 500 | 0.478 / 0.478 (+0.000) | 0.652 / 0.652 (+0.000) | 0.636 / 0.636 (+0.000) |
| BAMBOO PaperQA | 84 | 0.679 / 0.679 (-0.000) | 0.833 / 0.833 (+0.000) | 0.869 / 0.869 (+0.000) |
| LongHealth | 200 | 0.675 / 0.675 (+0.000) | 0.675 / 0.675 (+0.000) | 0.815 / 0.815 (+0.000) |
| LongBench v2 | 97 | 0.258 / 0.258 (-0.000) | 0.464 / 0.464 (-0.000) | 0.443 / 0.443 (+0.000) |

Exact score matches: **24/24** source, mapped, and target cells.

Short QA uses text option scoring with 500 items. Long QA uses letter scoring, context-only transfer, and Lily's full available item counts under a 500-item cap.
