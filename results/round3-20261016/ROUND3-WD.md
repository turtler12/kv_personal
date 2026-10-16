# ROUND 3 — W-D: dominance replicates + paired statistics

Owner: dolphin. Branch `manifold-1015`. Hosts: megha (192.222.52.111), david (68.209.73.165),
lily (68.209.74.213), each 2×H100; 72B-needing rows via deepseek (raccoon/W-A gaps) and
hannah (flamingo/W-B gaps).

Tool: `tools/dominance_stats.py` — per-document paired deltas on the exact_id intersection,
10k document-clustered bootstrap (seed 0), per-bench + stratified pooled; CPU self-test green.
Doc clusters: `exact_id -> sha1(context)` dumped from the letters specs at n=500 on nipun
(QuALITY 500 rows/50 docs, ContractNLI 500/50, bamboo_paperqa_16k 84/22, longhealth_test 200/10).

**ID alignment verified, not assumed:** deepseek's n=150 native row ids are a strict subset of
megha's n=500 ids (prefix-resume confirmed for 7B/14B × QuALITY/CNLI), transfer-arm ids match
native ids 150/150, per-row values agree 150/150 across hosts (14B QuALITY, megha vs deepseek),
and `--examples 300` resume was confirmed live (hannah's n=300 run reused the 150 cached rows).

## HEADLINE: n=300 flips the 7B-champion "tie" to a significant deficit

n=150 pooled delta vs 14B native was −.003 (P=.45) — an apparent tie. With the doubled sample
(30 docs/bench, hannah run 07:24Z, raw `raw/dominance-7b-n300.json`):

| 7B ν4+sink1+anc1k vs | bench | arm | native | Δ | 95% CI | P(>) |
|---|---|---|---|---|---|---|
| **14B native** | QuALITY | .780 | .830 | −.050 | [−.100, .000] | **.027** |
| **14B native** | CNLI | .673 | .700 | −.027 | [−.090,+.037] | .20 |
| **14B native** | **pooled** | .727 | .765 | **−.038** | [−.078,+.003] | **.032** |
| 7B native (own source) | pooled | .727 | .617 | **+.110** | [+.075,+.145] | 1.000 |

**Verdict: the current champion recipe does NOT dominate the 14B native and more n will not
change that** — the n=150 tie was sampling luck on the first 15 documents. The transfer still
beats its own source decisively (+.110 pooled, P=1.000): the mechanism adds quality; the
ladder gap (~.04 pooled, concentrated in QuALITY) is real and must be closed by a better arm
(W-A anchor-aware distill).

## n=150 table (all champions, raw `raw/dominance-n150.json`)

| champion arm | vs native | pooled Δ | 95% CI | P(>) | verdict |
|---|---|---|---|---|---|
| 7B ν4+sink1+anc1k | 14B | −.003 | [−.050,+.047] | .45 | tie at n=150 → **deficit at n=300** (above) |
| 14B r64+anc1k | 14B | −.003 | [−.050,+.040] | .45 | tie (n=300 pending, deepseek queue) |
| 14B r64+anc1k | 32B | −.060 | [−.110,−.010] | .007 | decisively below |
| 32B r64s480+anc1k | 32B | −.050 | [−.107,+.000] | .024 | decisively below |
| 32B r64s480+anc1k | 72B | −.073 | [−.130,−.023] | .002 | decisively below |
| 7B ν4+sink1+anc1k | 7B (own source) | +.133 | [+.093,+.173] | 1.000 | transfer >> source |

Pattern: every champion loses QuALITY to its dominance target (−.047 to −.127) and ties or
wins ContractNLI (+.027 to +.040). The pooled gap is a QuALITY story.

## Native ladder at full n (letters; all four 2×H100-host models re-run/extended this round)

| bench (n) | 1.5B | 7B | 14B | 32B | 72B |
|---|---|---|---|---|---|
| quality_d50q10 (500) | .546 | .710 | .830 | .872 | .880 |
| contractnli_d50q10 (500) | .456 | .522 | .706 | .716 | .776 |
| bamboo_paperqa_16k (84) | .833 | .821 | .857 | .833 | .869 |
| longhealth_test (200) | .680 | .800 | .845 | **.875** | .860 |
| arc_challenge (500) | .764 | .894 | .940 | .967* | .960 |
| hellaswag (500) | .544 | .662 | .836 | .850 | .822 |
| piqa (500) | .794 | .868 | .908 | .926 | .952 |
| longbench2_28k (97) | .278 | .443 | .485 | .485 | .495 |

*32B arc is n=150 (deepseek); others n as shown. Notable: 32B beats 72B on longhealth_test
(.875 vs .860) and hellaswag; 1.5B beats 7B on bamboo. The 16k benches are much flatter than
QuALITY — generalization wins there are easier but worth less.

At full n the dominance thresholds tighten: a 14B-dominating arm needs pooled quality above
14B's QuALITY .830 / CNLI .706 (vs .807/.680 at n=150) — the n=500 14B native is stronger
than its n=150 subsample suggested.

## Infra / provenance notes

- david + lily bootstrapped from a 477MB git bundle (branch manifold-1015) + uv venv,
  weights pinned per kvt registry (setup script pattern = megha's setup-1015.sh).
- lily lost its GPU fabric mid-round (CUDA error 802, fabric manager dead); rebooted clean.
  Its bench slice was re-run on david. No timing was ever measured on these hosts (quality only).
- 32B runs sharded over both GPUs with `KVT_SHARD="q25-32B=cuda:0,1"`, native_eval resumable
  row caches; all caches rsynced to the Mac and recomputed locally (CPU) for the tables above.
- hannah's n=300 7B-champion eval had 3 failed shard workers; parent recomputed the remaining
  rows on cuda:3 — row validity unaffected (accuracy rows, no timing).

## Dominance restated with W-B's optimized TTFT (raw `raw/ttft-optimized-*.json`)

W-B's packed-map pipeline cuts measured e2e TTFT @32k: 7B+anc1k 3224 → **2720ms**, 14B+anc1k
4914 → **4448ms** (3×H100-class, same protocol). The TTFT half of every dominance condition is
comfortably satisfied (7B arm vs 14B native 2720 < 3267ms; 14B arm vs 32B native 4448 <
5805ms). **Dominance now rests entirely on the quality half** — which n=300 shows is a real
−.038 pooled deficit for the 7B champion. Equivalently: any future arm that closes the quality
gap inherits a ~550ms TTFT margin; quality, not speed, is the binding constraint everywhere.

## Pending at time of writing

- deepseek queue (raccoon): 14B champion n=300, 32B champion n=300, then champion rows on
  bamboo_paperqa_16k + longhealth_test (the 4-bench pooled dominance). Will be appended here
  + `raw/dominance-n300.json` when the caches land.
- W-A anchor-aware arms: when they produce eval rows, the same paired machinery gives their
  dominance verdict immediately (natives are all cached at n=500).
