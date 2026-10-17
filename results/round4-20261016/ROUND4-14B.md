# ROUND 4 — W-FIT-14B: G2n8 port, q25-14B → q25-72B (nipun) — COMPLETE

Owner: hog (staging) → vole (fit/eval/verdict). Branch `round4-g2n8`. Host **nipun**
(192.222.53.87, 4×H100-80GB). Line history: `results/manifold-20261015/ROUND2-14B.md` (OLD-recipe
champion r64+anc1024 = .767/.713, capacity saturated at r64), `results/round3-20261016/ROUND3-WA2.md`.
Dominance bar: **pooled > .794 vs 32B native** (TTFT class 5805 ms).

## VERDICT: NO DOMINANCE. G2n8 rank16 is a large REGRESSION on the 14B line.

Best deployable arm (m1024+sink1) pools Q+CNLI **.587** — far below the .77 n=300 trigger, below
the OLD 14B champion (.767/.713 = pooled .740), and below the 7B G2n8 arm (.767) from a SMALLER
source. The r64 variant was NOT fired (brief: only if rank16 lands close; it did not — see below
for why r64 is nonetheless the obvious next probe if the integrator re-opens this line). No n=300,
no dominance test vs 32B native.

## Staging corrections (vs hog's commit 31775890)

1. **Config bug found and fixed**: hog's generator (`sweeps/overrides/gen_1018_g2n8_14b.py`)
   predated the q25 port (2355ede9) and emitted lily's stage-2 semantics — `data
   reasoning:generic-selfstudy` + `continuation_source=policy` (in-fit 72B sampling) — instead of
   the committed pre-generated corpus (`generic-selfstudy-q25`, `next`, PLAN decision 3). It would
   have silently diverged from the 3B/7B arms. Superseded by `tools/make_g2n8_14b_sweep.py` (the
   3B/7B generator with only line fields changed + the declared r64 one-knob variant). Hog's
   run_hash `13dcc3416a2c` is dead.
2. Suffstats tolerance gate: GREEN ruling from the 7B worker (platform-only macOS arm64 Accelerate
   issue; tolerance 2e-4→5e-4 in 9d69f7d1). `test_suffstats.py` 8/8 on nipun post-pull.

## Configs (final, pool pin b446e0d3)

| file | run_hash | calib_key | store_tag | knobs |
|---|---|---|---|---|
| `sweeps/1018_g2n8_14b.json` | `83a7699e5f5d` | `012b909f3be4` | `g2n8-14b-67ebbd70` | G2n8 verbatim + declared port knobs (ν8, generic-mix base, selfstudy-q25 stage-2 next/natural cont2048, rank 16, early-stop cap 640 p4, lr 3e-4 constant, seed 0) |
| `sweeps/1018_g2n8_14b_r64.json` | `2f2679dbc092` | `a13db8cba6d5` | `g2n8-14b-569063f4` | ONLY `learned.rank` 16→64 — **not run** |

## Fit (2026-10-17, nipun; 72B cuda:0-2, 14B cuda:3, stage-1 CPU)

- Stage-1: `KVT_STAGE1_MOMENTS=force --fit-device cpu`; B-side capstore 134.2 GB (/dev/shm),
  ν-independent fp64 suffstats 104.4 GB as predicted (885 GB box, no pressure); statistics+solve
  3,936 s.
- Stage-2: supervised 961,481 tok (1280+100 docs, tokens 97–9,559), 23.6M trainable params,
  38.5 s/step, gpu_peak 63.7 GiB. Base heldout KL **1.4206** → EARLY STOP 185/640, best
  **KL 0.1009 @ step 165**. Digest `c186ff46e96b`, k=8.
- Note: base KL 1.4206 is far below the 7B line's 5.9924 (14B starts much closer to 72B), and the
  converged KL 0.1009 is the lowest of the three lines — **yet evals are the worst. Heldout
  selfstudy KL does not rank the lines' eval quality.**

## Evals (letters n=150, ctx split, seed 0; bamboo n=84; raw/14b/)

| arm (A→B) | QuALITY | CNLI | pooled(Q,C) | LongHealth | bamboo_paperqa_16k |
|---|---|---|---|---|---|
| m=0 | .253 | .213 | .233 | .427 | .333 |
| anchor m=1024 | .273 | .327 | .300 | .180 | .238 |
| **anchor m=1024+sink1** | **.567** | **.607** | **.587** | **.553** | **.810** |
| (ref) 14B native A→A | .807 | .680 | — | .860 | .857 |
| (ref) 72B native B→B | .880 | .767 | — | .860 | .869 |
| (ref) OLD 14B champion (r64+anc1024, round 2) | .767 | .713 | .740 | — | — |

**Findings**

1. **The sink1 interaction FLIPPED, as the brief suspected it might**: round-2's "sink1 hurts 14B
   QuALITY" was an OLD-mapper (ν2/FineWeb) result. Under ν8+mix the bare arms are chance-level
   (m0 .233 pooled, m1024 .300) and sink1 recovers +.29 pooled — same position-0 pathology
   mechanism as the 3B/7B lines (W5-diag). sink1 is mandatory on ALL three G2n8 lines.
2. **G2n8 rank16 badly underperforms the 14B line's old recipe** (−.15 pooled vs round-2 champion)
   even though it improved the 3B and 7B lines. Consistent with round-2's capacity finding: the
   14B→72B map was saturated at r64 on the old recipe — rank16 is the recipe's weak point for this
   (largest, 48-layer) source. The 7B arm beating the 14B arm (.767 vs .587 pooled) with the same
   recipe is the smoking gun: this is NOT a data/corpus failure, it is a capacity failure at the
   mapping layer. **If this line re-opens, r64 (`sweeps/1018_g2n8_14b_r64.json`, staged and
   final-keyed) is the single declared knob to fire**; skipped here per the brief's gating (rank16
   landed nowhere near .794).
3. LongHealth .553 (vs old universal-collapse .550 at m0-class arms): barely moved, unlike 7B
   (.727) — at this accuracy level it reads as the same capacity ceiling, not coverage.
   bamboo .810 ≈ the other lines (n=84, mostly format-robust).

## TTFT @32k (ttft_bench.py, 10 reps p50, nipun cuda:3 idle; raw/14b/ttft_g2n8_14b.json)

| arm | p50 ms | note |
|---|---|---|
| transfer m=0 | 3,789 | ν2-line pipeline measured 3,530 → ν8 map cost ≈ +260 ms |
| transfer m=1024 | 4,691 | ν2 line 4,448 → +243 ms |
| native 72B (same box) | 12,103 | speedup 3.2× / 2.6× |
| (ref) 32B-native class | 5,805 | both arms still well under the class bar |

TTFT headroom vs 32B native survives ν8 (≥1.1 s at m1024), so the dominance failure is purely
on the accuracy axis.

## Deliverables

- raw: `raw/14b/anchor-*.json` (12 cells), `raw/14b/ttft_g2n8_14b.json`.
- Mapper: nipun `~/kvt/mappers/q25-14B-to-q25-72B/mapper-k8-l0.01-s16-std0-012b909f3be4-ridge_distill.safetensors`
  (digest `c186ff46e96b…`), store_tag `g2n8-14b-67ebbd70`.
- Fit/eval logs: nipun `~/r4logs/` (fit-14b-1018_g2n8_14b.log, eval-14b-r16*, ttft-14b.log).
