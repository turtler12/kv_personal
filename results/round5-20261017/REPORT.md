# REPORT — Round 5: Data/context scaling for G2n8 mappers (2026-10-17/18)

Branch `round4-g2n8`. 8 workers, ~100 GPU-hours. Owner hypothesis: bigger sources ⇒ bigger
mappers ⇒ need more data/context. Method: XL corpus (4× self-study, zero-overlap stream side)
+ one declared knob per arm; identical eval protocol and gates as round 4 (all gates
reproduced exactly before any new number).

## 🏆 Headline: the 3B strict-dominance claim EXTENDED

**3B G2n8-XL m128+sink1 vs 7B native (n=300 paired): pooled Δ=+.078, CI [+.042, +.115],
P=1.000** (round-4: +.062 [+.027,+.097]) at the re-confirmed 1401.8ms < 1453ms.
QuALITY is now a clean tie (−.017 [−.067,+.033]); CNLI +.173 [+.120,+.227].
The project's flagship claim got stronger on 4× data.

## The scaling answer: INVERTED (with honest caveats)

| line | mapper params (ν8) | tokens/param @XL | Δ(XL − round-4), paired | verdict |
|---|---|---|---|---|
| 3B | 336M (rank16) | .0116 | **+.017** (dominance CI floor +.027→+.042) | helps |
| 7B | 671M (rank16) | .0058 | **−.005 [−.018, +.008]** | precise null |
| 14B | 1.34B (rank64) | .0029 | **−.187** (confound-verified: digests, gate, fold all clean) | hurts |

**Δ does not grow with mapper size — it falls.** The biggest mapper was supposed to be the
primary beneficiary (it had the underfit signature); instead 4× data actively regressed it.
Caveats stated in the write-ups: (1) rank is a covariate (16/16/64) — three points cannot
separate "distribution-sensitive capacity" from a rank interaction; the missing cell is
14B-rank16+XL. (2) Mechanism is NOT demonstrable as classic overfit (no train-side logs);
the observable is heldout-KL blindness: XL KL .1254 ≈ round-4's .1236 while evals dropped
.19 — the fourth KL-doesn't-rank demonstration of the project. (3) Early stop consumed only
0.4–0.5 passes of the XL corpus on every line (steps 120–250 of 1280) — the optimizer
saturates long before the data, which is itself the strongest single finding:
**stage-2 convergence is step-bound, not data-bound, at every mapper size tested.**

## 7B line: three clean one-knob closures

1. **Volume (4×): precise null** — Δ pooled −.005 [−.018,+.008]; early stop at the same
   step/KL as 1× (190 vs 200; .1232 vs .1221).
2. **Context cap 12k→24k: VACUOUS** — proven analytically (XL prompts cap at 8,192; the
   raised cap admits zero new tokens; doc sets byte-identical) and empirically (8-doc fit
   pair within GPU nondeterminism) for ~15 min of GPU instead of 8 h. Pitfall documented:
   `learned.context_len` only truncates, never extends.
3. **Prompt-length distribution (new long corpus, volume-matched within 2%): trend-positive
   but null** — n300 paired Δ pooled +.005 [−.010,+.020]; QuALITY +.0167 (P(>)=.922),
   LongHealth +.047 (n150). The gains sit exactly on the longest-context benches as the
   hypothesis predicted; the dominance residual vs 14B native narrowed −.057→−.040
   (P=.054, just shy). The line stands at parity with 14B native at 1.17× speed.

New corpus asset: generic-selfstudy-q25-long-v1 (prompts to 22.5k tokens; dialogue family
reuses XL meetings — MeetingBank stream side exhausted; documented exception with
train/heldout meeting-disjointness asserted).

## Process notes
- Two chain-launch failures (stale checkouts + a meta-filename mismatch + a prompt-cap
  semantics bug) were caught at the checkpoint and fixed within the hour; the harvester
  pattern (iwazaru) then supervised both chains to completion including a double-launch
  OOM triage.
- The vacuity catch (piglet) and the four-check confound verification (sabertooth) are the
  round's methodological highlights: no GPU-hours spent on provably-null arms, no headline
  claims resting on unverified digests.

## Recommended next steps (ranked)
1. **Stop pursuing stage-2 data volume.** Step-bound convergence says the lever is the
   optimizer (patience/min-steps/lr schedule) or the objective, not the corpus size.
2. The 7B line is one real improvement from strict dominance vs 14B native (−.040, P=.054):
   the length trend suggests length×optimizer arms (train longer ON long docs) over more data.
3. Fill the missing scaling cell (14B-rank16+XL) only if the rank-vs-distribution question
   blocks a decision; otherwise accept the inversion as measured.
4. The 3B line is the shippable artifact: strict dominance with CI floor +.042, two-rig
   TTFT, n=300. A seed-replicate of its fit remains the last hardening step.

## Artifacts
ROUND5-{DATA,3B,7B,7B-CTX24K,7B-LONG,14B}.md (14B incl. confound verification),
SUMMARY in this file, raws in results/round5-20261017/raw/{3b,7b,7b-ctx24k,7b-long,14b}/,
corpora generic-selfstudy-q25-{xl,long}-v1 + generic-mix-600 pinned with manifests.
