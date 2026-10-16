# ROUND 3 — W-D: dominance replicates + paired statistics (FINAL)

Owner: dolphin. Branch `manifold-1015`. Quality hosts: megha (192.222.52.111), david
(68.209.73.165), lily (68.209.74.213), 2×H100 each; 72B-needing rows on hannah
(192.222.53.65, self-launched in W-B gaps) and deepseek (raccoon's queue).

Tool: `tools/dominance_stats.py` — per-document paired deltas on the exact_id intersection,
10k document-clustered bootstrap (seed 0), per-bench + stratified pooled, mapper-digest
disambiguation (`ARM#digest`, hard-error on duplicate ids); CPU self-test green.
Doc clusters: `exact_id -> sha1(context)` from the letters specs at n=500
(QuALITY 500 rows/50 docs, CNLI 500/50, bamboo_paperqa_16k 84/22, longhealth_test 200/10).

**Provenance checks (all passed, none assumed):**
- n=150 row ids are a strict subset of n=500 ids (prefix resume; verified 7B/14B × QuALITY/CNLI).
- `--examples 300` resume confirmed live (hannah n=300 runs reused all 150 cached rows).
- Cross-host value agreement: 14B native QuALITY megha vs deepseek 150/150; **14B champion
  n=300 independently replicated hannah vs deepseek: 600/600 rows identical**.
- One cache hazard found and reported: run-config label rc-764020038811 holds TWO mapper
  digests; the tool now refuses to mix them.

## FINAL dominance table — n=300, 4 benchmarks (raw `raw/dominance-n300-final.json`)

Letters, seed 0, paired rows; Δ = transfer − native; 95% doc-clustered bootstrap CI;
P = P(transfer > native). Pooled = stratified over all benches with rows (row-weighted).

| champion arm | vs native | QuALITY Δ (n=300) | CNLI Δ (n=300) | bamboo Δ (84) | longhealth Δ (200) | POOLED Δ | CI | P(>) |
|---|---|---|---|---|---|---|---|---|
| 7B ν4+sink1+anc1k | **14B (target)** | −.050 | −.027 | −.048 | **−.295** | **−.097** | [−.130,−.064] | .000 |
| 7B ν4+sink1+anc1k | 7B (own source) | +.060 | **+.160** | −.012 | −.250 | +.017 | [−.011,+.045] | .88 |
| 14B r64+anc1k | 14B (frontier tie?) | −.033 | +.003 | −.060 | **−.170** | **−.054** | [−.086,−.024] | .000 |
| 14B r64+anc1k | **32B (target)** | −.100 | −.010 | −.036 | −.200 | **−.086** | [−.120,−.053] | .000 |
| 32B r64s480+anc1k | **32B (target)** | −.147 | +.017 | — | — | −.065 | [−.107,−.025] | .000 |
| 32B r64s480+anc1k | 72B | −.130 | −.040 | — | — | −.085 | [−.127,−.045] | .000 |

(Per-bench accuracies, CIs and per-pair details in the raw JSON. 32B champion 16k rows not
run — its d50q10 verdict was already decisively negative.)

## Verdicts

1. **No existing champion arm dominates any pre-existing native model.** Every pooled CI
   excludes zero on the negative side at n=300/4-bench. The round-2 "we are .004 away"
   framing was an artifact of (a) n=150 sampling on the first 15 docs and (b) 2-bench
   evaluation: doubling n flipped the 7B-vs-14B tie to −.038 (2-bench) and the 4-bench pool
   makes it −.097 (P≈0).
2. **longhealth_test is the kill shot for the current recipe**: every champion collapses
   (7B arm .550 vs its own source's .800; 14B arm .675 vs 14B native .845). The mapped-cache
   + anc1k configuration fails on this format outright — worse than not transferring at all.
   Until that's understood (anchor size? patient-record structure? 16k window?), any
   "generalizing win" claim is limited to QuALITY/CNLI/bamboo.
3. The QuALITY deficit is systematic (−.03 to −.15 across all champions vs targets) and is
   the single lever for dominance; CNLI is already at parity everywhere.
4. **The transfer mechanism itself still pays**: 7B champion vs its own 7B source is +.060
   QuALITY / +.160 CNLI (both significant) — but bamboo is flat and longhealth negative, so
   even the vs-source win is 2-of-4 benches, pooled +.017 (P=.88, not significant).
5. With W-B's optimized TTFT (7B arm 2720ms vs 14B native 3267ms; 14B arm 4448ms vs 32B
   native 5805ms), **TTFT margins are comfortable everywhere; quality is the only binding
   constraint**. Any future arm with pooled Δ > 0 vs its target inherits a ~550–1350ms win.

## Native ladder at full n (letters; computed/extended this round on megha+david)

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

*32B arc n=150. Notable: 32B > 72B on longhealth and hellaswag; 1.5B > 7B on bamboo. At
full n the 14B native is stronger than its n=150 subsample (.830 vs .807 QuALITY), raising
the dominance bar.

## Raw artifacts (this directory, `raw/`)

- `dominance-n150.json`, `dominance-n150-fulln-natives.json` — early verdicts (hour 1).
- `dominance-7b-n300.json` — the tie-flip evidence (2-bench).
- `dominance-7b-4bench.json`, `dominance-aa14b.json` — 4-bench 7B + the dup-digest 14B arm.
- `dominance-n300-final.json` — the table above.
- Row-level caches live on the hosts (`~/kvt/cache`), mirrored to the analysis machine.

## Infra notes

- david + lily bootstrapped from a 477MB git bundle + uv venv + registry-pinned weights.
- lily lost GPU fabric mid-round (CUDA error 802); rebooted clean; david absorbed its slice.
- 32B natives ran sharded (`KVT_SHARD="q25-32B=cuda:0,1"`); no timing measured on W-D hosts.
- hannah n=300 7B run had 3 failed shard workers (parent recomputed; accuracy unaffected).

## W-C's 3B line, paired stats at max n (raw `raw/dominance-3b.json`)

| arm | vs native | QuALITY Δ | CNLI Δ | POOLED Δ | CI | P(>) | TTFT verdict |
|---|---|---|---|---|---|---|---|
| 3B ν4+anc128 (n=500!) | **7B (target)** | −.066 | **+.114** | +.024 | [−.007,+.054] | **.94** | 1377 < 1453ms ✓ |
| 3B ν4+sink1+anc1k (n=300) | 7B | +.003 | **+.153** | **+.078** | [+.042,+.113] | **1.000** | 2144 > 1453ms ✗ |
| 3B ν4+anc128 (n=500) | 3B (own source) | −.018 | **+.328** | +.155 | [+.122,+.188] | 1.000 | — |
| 3B ν4+sink1+anc1k (n=300) | 14B | −.107 | −.033 | −.070 | [−.113,−.028] | .000 | — |

- **Closest to true dominance in the whole campaign: 3B ν4+anc128 vs 7B native** — faster
  (1377 vs 1453ms, measured) AND pooled quality +.024 with P(transfer>native)=.94 at n=500
  (the full eval; no more rows exist to tighten this). It misses the pre-registered CI>0
  bar: the CI straddles zero ([−.007,+.054]) because QuALITY is significantly NEGATIVE
  (−.066) while CNLI is hugely positive (+.114) — a split decision, not uniform dominance.
  Claimable as: "matches-or-beats 7B native (P=.94) while strictly faster, with a
  significant CNLI win and a significant QuALITY loss."
- 3B ν4+sink1+anc1k vs 7B native is a **CI-grade pooled quality win** (+.078, CI
  [+.042,+.113]) but at 2144ms it is slower than the 7B's 1453ms — a quality-per-latency
  frontier point (5.7× faster than 72B), not dominance.
- vs own source the CNLI result is spectacular: the 3B source itself scores .308 (below
  chance) while its mapped cache in 72B scores .636–.667 — the transfer extracts context
  information the source cannot use.

## W-A anchor-aware arms, independent scoring (raw `raw/dominance-wa-arms.json`)

All four W-A anchor-aware 7B arms are pooled-NEGATIVE vs the 14B native at n=150
(best: m1024L4096+sink1+anc1k, −.013 [−.070,+.040] P=.32; worst −.087 P≈0). This
independently confirms raccoon's ROUND3-WA verdict with the same harness used for every
other arm. Anchor-aware distillation did not close the QuALITY gap this round.

Cross-validation: raccoon's independently-computed champion-vs-14B delta (−.038
[−.078,+.003], P=.032) matches this file's `dominance-7b-n300.json` to all reported digits.

## What would change the verdict

W-A's anchor-aware arms (or any new arm) can be scored against this exact harness in minutes
on CPU: natives are cached at full n for all 5 models × 8 benches; one
`tools/dominance_stats.py --pair` invocation per arm. A dominating arm needs pooled Δ > 0
vs the 14B native across the 4-bench pool, i.e. roughly QuALITY ≥ .83 AND no longhealth
collapse at ≤ 2.7s TTFT.
