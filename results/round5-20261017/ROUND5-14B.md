# ROUND 5 — W-14B5: q25-14B → q25-72B G2n8 r64 + XL corpus (2026-10-17/18)

Owner: iwazaru (harvest; original worker expired, chain fixed+relaunched by coordinator
23:05Z). Host nipun (192.222.53.87, 4×H100), branch `round4-g2n8`. Question: round 4 left
the 14B line capacity-restored at r64 but data-starved (tokens/mapper-param .0007, the
lowest of the three lines) — does 4× stage-2 data break the ≈.74 pooled ceiling?
This was the PLAN's predicted primary beneficiary of the XL corpus.

Config `sweeps/1018_g2n8_14b_r64_xl.json` (rc-`1c4d405aa8bf`, store_tag `g2n8-14b-8d3184a3`,
pool pin b446e0d3; one knob vs round-4 `1018_g2n8_14b_r64`: data →
reasoning:generic-selfstudy-q25-xl, n_train 1280→5120, n_heldout 100→400, steps cap
640→1280). Protocol: letters, n=150, `--transfer-split ctx`, seed 0 (round-4 identical).
Relaunch fixes: stale-checkout sync (/tmp/r5sync2.bundle), corpus registry pin, precondition
check patched max_prefix=None (the 2048 cap is a layout param, not a row filter).

## Discipline

- Stage-1 ν8 base: cache hit `71ba12a9b17c` (held-out NRMSE .3980, unchanged from round 4).
- Gate: round-4 r64 CNLI m1024+sink1 reproduced EXACTLY (.720 ✓,
  `raw/14b/gate-r64-cnli-m1024sink1.json`) before any XL number.
- Stage 2: supervised 3,872,804 tok (5120+400 docs), 94.37M trainable, 159 s/step,
  gpu_peak 42.7 GiB. Base heldout KL 1.4469 → EARLY STOP **120/1280**, best
  **KL 0.1254 @ step 100**. Digest `80076cce625d`, k=8.
- Fit wall time 23:04→04:38Z = 5h34m on 4×H100 ≈ **22.3 GPU-h** (round-4 r64: ~1.2h ≈ 4.9 GPU-h;
  the 4× heldout set and 4× data dominate).

## Results (n=150, seed 0; bamboo n=84; A→B accuracies, rc-1c4d405aa8bf)

| arm | QuALITY | CNLI | pooled(Q,C) | LongHealth | bamboo |
|---|---|---|---|---|---|
| bare m1024 (doc point, Q only) | .240 | — | — | — | — |
| m0+sink1 | .640 | .547 | **.593** | **.627** | .762 |
| **m1024+sink1 (round-4 champion arm)** | .587 | .520 | **.553** | .500 | .774 |
| (round-4 ref) r64 m1024+sink1 | .760 | .720 | .740 | .733 | .821 |
| (round-4 ref) r64 m0+sink1 | .740 | .653 | .697 | .753 | .821 |
| (ref) OLD 14B champion (round 2) | .767 | .713 | .740 | — | — |

## Δ(XL − round-4 r64) and dominance

**Δ(pooled) = .553 − .740 = −.187** on the champion arm (m0+sink1: −.104). Every cell
regresses: Q −.173, CNLI −.200, LongHealth −.233, bamboo −.047. Pooled ≪ .77 trigger →
**no n=300 extension, no dominance test vs 32B native (bar .794)**. Dominance remains
NOT achieved on this line; the gap widened.

## VERDICT: XL DATA REGRESSES THE 14B LINE — data-starvation hypothesis REFUTED here

1. The line the PLAN predicted would benefit most from 4× data got **worse by .19 pooled**
   with everything else pinned (gate row reproduced, stage-1 cache hit, one-knob config).
   Whatever limited round-4's 14B line at ≈.74, it was not stage-2 data volume.
2. **Heldout selfstudy KL again fails to rank evals** (third data point on this line):
   XL KL .1254 ≈ round-4 r64's .1236, evals −.19. The XL heldout is a different (4× larger,
   stream-side) set, so the match is not even apples-to-apples — but nothing in the fit
   signals the regression.
3. Early stop at 120/1280 (2.0 passes/doc configured, ~0.2 passes consumed): with 4× data
   the mapper sees each doc at most once before patience fires. The XL corpus may be
   effectively changing the data DISTRIBUTION (scaling-stream side) more than the data
   VOLUME at the point of early stop — candidate mechanism for the regression, and a
   confound for the "more data" reading on all three lines.
4. Position-0 pathology unchanged: bare m1024 .240 (chance). sink1 stays mandatory.

## Scaling-law point (tokens-per-param at XL)

14B: 3.87M supervised tok / 1.34B mapper params = **.0029 tokens/param**, Δ(pooled) =
**−.187**. (3B at XL: .0116 tokens/param — see ROUND5-3B.md; 7B: puppy's line.)
The three-point "Δ grows with mapper size" curve is REFUTED at the large end: the
largest mapper shows the most negative Δ.

## TTFT

Not re-run: geometry identical to round-4 r64 (same ν8 bands, rank 64, anchor arms) →
inherit m0 3,793 / m1024 4,691-4,679 ms @32k vs 32B class 5,805 (headroom stands;
the dominance failure is purely accuracy-side, now by a wider margin).

## Raw

`results/round5-20261017/raw/14b/`: gate-r64-cnli-m1024sink1.json, anchor-*.json
(9 cells), sweep-1018_g2n8_14b_r64_xl.json, fit-14b-1018_g2n8_14b_r64_xl.log.
Mapper: nipun `~/kvt/mappers/q25-14B-to-q25-72B/mapper-k8-l0.01-s16-std0-06e22378e47a-ridge_distill.safetensors`
(digest `80076cce625d`). Logs: nipun `~/r5logs/`.

## Confound verification (2026-10-18, post-harvest; worker on nipun)

The harvester exited before the coordinator's confound checks ran. All four were executed
after the fact; **all pass — the −.187 point STANDS** (no digest mixup, no eval-path drift,
checkpoint fold correct).

1. **Eval-row digest — PASS.** Committed raws only carry rc hashes, so verification went to
   the per-example transfer cache (`~/kvt/cache/transfer/q25-14B-to-q25-72B/`, keyed by
   `components.mapper_digest`) plus `store.find`: calib `06e22378e47a` (XL) → digest
   `80076cce625d` and calib `a13db8cba6d5` (round-4 r64) → `e277c0ff6cfb` (NOT the rank16
   `c186ff46e96b`; the round-4 addendum confirms `e277c0ff6cfb` is the r64 digest). Every
   XL cell (`@rc-1c4d405aa8bf`) resolves to `80076cce625d` and every cached-row recount
   reproduces the table EXACTLY per digest: XL m1024+sink1 Q .5867/C .5200/LH .5000/
   bamboo .7738; XL m0+sink1 .6400/.5467/.6267/.7619; r64 (`e277c0ff6cfb`) .7600/.7200/
   .7333/.8214 and m0+sink1 .7400/.6533/.7533/.8214. No row with a wrong digest exists.
   Committed raws are byte-identical (sha256) to the chain outputs in nipun
   `~/r5logs/eval-14b-xl/`. Selection file `selection-…06e22378e47a-ridge_distill.json`
   pins `selected_digest` 80076cce625d… at the exact mapper path in this report.
2. **Post-chain gate — PASS.** Round-4 r64 gate row (CNLI m1024+sink1, n=150,
   `sweeps/1018_g2n8_14b_r64.json`) rerun 09:22Z under a FRESH cache root
   (`~/kvt/cache_verify1018`, true recompute: both models loaded, 450 new per-example rows,
   all digest `e277c0ff6cfb`): **.720** (108/150), A→A .68, B→B .7667 — identical to the
   pre-fit gate and round 4. The eval path did not drift across the 5h34m chain.
   Raw: `raw/14b/postchain-gate-r64-cnli-m1024sink1.json`.
3. **Train-vs-heldout KL — PASS with a caveat.** `kvt.distill` logs NO train-side loss
   (held-out final-logit KL only, every 5 steps), so a literal train/heldout divergence
   check is not possible from the fit log. The full ES curves (safetensors metadata
   `distill_es_curve`) show no overfit signature in the observable window: XL descends
   1.4469 → .1254@100 then oscillates (.1389/.1529/.1493/.1299 at 105–120) — a plateau
   with eval noise, not a train-down/heldout-up divergence; round-4 r64 is the same shape
   (1.4206 → .1236@75, then .1254–.1272). Capacity-overfit-to-corpus in the strict sense
   is therefore NOT demonstrable from these logs; what IS established is that held-out
   selfstudy KL (.1254 vs .1236, statistically a tie) fails to detect a −.19 eval
   regression — reinforcing verdict point 2 (heldout-KL/eval decoupling) rather than a
   train-side overfit mechanism. If the mechanism line is wanted, a refit logging train
   KL (or an eval of the step-50/75 checkpoint) is the follow-up.
4. **Checkpoint sanity — PASS.** Mapper metadata: `distill_es_best_step` 100,
   `distill_best_step` 99 (0-indexed internal), `distill_es_stop_step` 120,
   `distill_es_stopped_early` true, best KL .1254 = the curve's minimum at step 100.
   The folded weights are the step-100 best state.

Conclusion: the −.187 is a real effect of the one-knob XL data change, not an artifact.
No rerun of the champion cell needed. Mechanism wording in the verdict should prefer
"distribution shift at early stop + heldout-KL blindness" over "capacity overfit"
(train-side evidence unavailable).
