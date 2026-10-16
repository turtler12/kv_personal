# ROUND 3 — W-D: dominance replicates + paired statistics

Owner: dolphin. Branch `manifold-1015`. Hosts: megha (192.222.52.111), david (68.209.73.165),
lily (68.209.74.213), each 2×H100; 72B-needing rows queued on deepseek/hannah via W-A/W-B.

Tool: `tools/dominance_stats.py` — per-document paired deltas on the exact_id intersection,
10k document-clustered bootstrap (seed 0), per-bench + stratified pooled; CPU self-test green.
Doc clusters: `exact_id -> sha1(context)` dumped from the letters specs at n=500 on nipun
(QuALITY 500 rows/50 docs, ContractNLI 500/50, bamboo_paperqa_16k 84/22, longhealth_test 200/10).

**ID alignment verified, not assumed:** deepseek's n=150 native row ids are a strict subset of
megha's n=500 ids (prefix-resume confirmed for 7B/14B × QuALITY/CNLI), transfer-arm ids match
native ids 150/150, and per-row values agree 150/150 across hosts (14B QuALITY, megha vs deepseek).

## Dominance verdicts @ n=150 (letters, QuALITY+CNLI d50q10, seed 0, paired rows)

Raw: `raw/dominance-n150.json`. CI = 95% doc-clustered bootstrap of (transfer − native); P = P(transfer > native).

| champion arm | vs native | bench | arm | nat | Δ | 95% CI | P(>) |
|---|---|---|---|---|---|---|---|
| 7B ν4+sink1+anc1k | **14B** | QuALITY | .760 | .807 | −.047 | [−.107,+.020] | .08 |
| 7B ν4+sink1+anc1k | **14B** | CNLI | .720 | .680 | +.040 | [−.033,+.113] | .86 |
| 7B ν4+sink1+anc1k | **14B** | **pooled** | .740 | .743 | **−.003** | [−.050,+.047] | **.45** |
| 14B r64+anc1k | **32B** | **pooled** | .740 | .800 | **−.060** | [−.110,−.010] | **.007** |
| 14B r64+anc1k | 14B | pooled | .740 | .743 | −.003 | [−.050,+.040] | .45 |
| 32B r64s480+anc1k | **32B** | **pooled** | .750 | .800 | **−.050** | [−.107,+.000] | **.02** |
| 32B r64s480+anc1k | 72B | pooled | .750 | .823 | −.073 | [−.130,−.023] | .002 |
| 7B ν4+sink1+anc1k | 7B (own source) | pooled | .740 | .607 | **+.133** | [+.093,+.173] | **1.000** |

### Verdicts (n=150)

- **No champion arm dominates its dominance-target native on quality.** The two 1-step-up
  comparisons (7B-line vs 14B, 14B-line vs 14B) are statistical TIES (Δ −.003, P≈.45): the
  transfer arms sit exactly ON the native ladder point, .43–1.4s faster — a frontier match,
  not a strict win.
- The QuALITY/CNLI split is systematic: every champion loses QuALITY to its target (−.047 to
  −.127) and wins or ties CNLI (+.027 to +.040). Pooled dominance would need W-A's
  anchor-aware distill to close the QuALITY gap specifically.
- 14B→32B and 32B→32B are decisively non-dominant (P ≤ .02): the +.06 quality deficit vs 32B
  native is real, not noise.
- The 7B champion beats its OWN source decisively (+.133 pooled, CI [+.093,+.173], P=1.000):
  mapping 7B's cache into 72B + anchor adds quality over running 7B — the transfer mechanism
  works; it's the ladder gap that remains.

## n=300 / full-n row status

Natives (letters) already at full n and verified consistent across hosts:
- 72B: QuALITY 500, CNLI 500, bamboo 84 (all), longhealth_test 200 (all) — nipun cache.
- 7B / 14B / 1.5B: n=500 on all 8 benches — megha cache.
- 32B: MISSING everywhere beyond n=150 (QuALITY/CNLI only) → being computed (david/lily/megha).

Transfer arms at n=150; n=300 extensions queued with W-A (deepseek: 14B, 32B champions,
then 16k generalization benches) and W-B (hannah: 7B sink1 champion) — resume from row caches,
so each is ~150 new rows per bench.

*This file updates as n=300 rows land; tables above will be recomputed at n=300 and on the
4-bench pool (QuALITY, CNLI, bamboo_paperqa_16k, longhealth_test).*
