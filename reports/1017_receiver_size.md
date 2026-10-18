# 1017: one generic map per receiver size (1.7B → 4B / 8B / 14B / 32B), G2n8-sup1k recipe

*2026-10-17, in progress.* Plan: `/home/xqsun/.claude/plans/snug-imagining-nautilus.md`. Live state / resume commands:
`scratchpads/1017_receiver_state.md`.

**Question.** The source is fixed at Qwen3-1.7B. Does the canonical generic recipe (G2n8-sup1k, `rc-8660e1807241`, 1016)
work for other receiver sizes? How much of each 1.7B → M gap does the map recover?

## 0. Protocol (what is held fixed, what changes)
- **Recipe = `sweeps/1017_receiver_sup1k.json`** (byte-identical to rc-8660e1807241). The only change per receiver is
  the pair (`kvt learn --prefill 1.7B --decode M`).
- **Stage 2 data = the receiver's OWN answers** (user decision) to the same 1,380 `generic-selfstudy-v1` prompts
  (sha256 41ee9cde…). Same per-row thinking flags, sampling (thinking T .6 / top-p .95 / top-k 20; non-thinking
  T .7 / .8 / 20) and per-row seeds (`item_seed(0, str(fit index))`). Continuation 1,024 (turn cap 1,019 thinking-on,
  1,015 thinking-off).
  - These answers are generated once (`tools/gen_policy_answers.py`, the fit's own code path), then cached.
  - Cache: `/workspace/lambda_OT/kvt/policy_answers/<M>/cap1024/`, with a manifest from
    `tools/policy_answers_manifest.py`.
  - The 8B reference (G2n8-sup1k) used 8B's cap-4,096 turns cut to 1,024. The other receivers sample at cap 1,024
    directly. Token t of a row is drawn from the row's own stream whatever the budget, so the two are the same
    distribution.
- **Couplings forced by the receiver (declared):**
  - the map's output space (layers × 8 KV heads × 128);
  - the relative-depth bands c(t) = t·27/(L−1), with 8 source layers each;
  - the map size (L × 2 matrices of 8,192 → 1,024).
- **Natives reused:**
  - 1.7B and 8B: the 1013 plot rows.
  - 4B: all five core benches already exist under the identical protocol (`--extra-native 4B` rows of the plot).
  - 32B: QuALITY-off 500, LB2-off 97 and ZebraLogic 100 are reused. ZebraLogic is extended to 200 under the same
    result key.
- **Hardware (declared):**
  - 1.7B / 8B natives and the 1013 rows ran on H100. 4B / 32B rows from earlier pods: the GPU is not recorded in the
    rows (the campaign pods were H100).
  - The 8B sup1k map and its evals ran on H200.
  - Everything new here runs on one 4×H200 pod.
- **ZebraLogic sampler mix (declared):**
  - The 1.7B / 8B rows and the first 100 32B rows come from the former static-batch sampler.
  - The 4B / 14B rows and 32B items 100–199 come from the continuous sampler (`continuous-v1`).
  - Both use the same sampling distribution and settings; the random streams differ.

## 1. Natives (Phase 1 readout, 2026-10-17 20:50 UTC)

Five core benches, the plot's own items / prompts / budgets / scorers (`tools/receiver_sweep_table.py`; the same per-item
readers and cluster bootstrap as `plots/1013_p1_accuracy.png`). Clustered 95% CIs; n (clusters) per row.
- **New runs (H200):** 14B on all five benches; 32B DevEval, QMSum and ZebraLogic items 100–199.
- **Reused:** the rest (§0).
- **Scoring:** DevEval under `deveval-score-v2-clean`, QMSum under judge `qmsum-score-v1` (Gemini 2.5 Flash). For
  14B / 32B: 274 / 274 judged, 0 missing.

| eval | n (clusters) | 1.7B | 4B | 8B | 14B | 32B |
|---|---|---|---|---|---|---|
| QuALITY, off | 500 (50) | .552 | .706 | .768 | .788 | .812 |
| LongBench v2, off | 97 (96) | .258 | .381 | .443 | .392 | .423 |
| ZebraLogic, on | 200 (200) | .595 | .800 | .790 | .860 | .865 |
| DevEval (pass@1) | 500 (76) | .274 | .356 | .380 | .422 | .456 |
| QMSum (key-fact recall) | 274 (34) | .322 | .380 | .395 | .414 | .429 |

Paired differences (same items, same resamples; * = CI excludes 0):

| eval | 4B − 1.7B | 8B − 4B | 14B − 8B | 32B − 14B | **32B − 8B** |
|---|---|---|---|---|---|
| QuALITY, off | +.154* | +.062* | +.020 [−.010, +.052] | +.024 [−.010, +.058] | **+.044 [+.012, +.076]*** |
| LongBench v2, off | +.124* | +.062 [−.031, +.155] | −.052 [−.135, +.041] | +.031 [−.072, +.135] | −.021 [−.122, +.082] |
| ZebraLogic, on | +.205* | −.010 [−.060, +.040] | +.070 [+.025, +.120]* | +.005 [−.030, +.040] | **+.075 [+.030, +.120]*** |
| DevEval | +.082* | +.024 [−.008, +.055] | +.042 [+.008, +.077]* | +.034 [+.004, +.064]* | **+.076 [+.039, +.114]*** |
| QMSum | +.058* | +.016 [−.012, +.043] | +.019 [−.012, +.051] | +.015 [−.019, +.051] | **+.034 [+.010, +.059]*** |

**Gap to close (M − 1.7B, the denominator of "gap recovered"), all significant:**

| eval | 4B | 8B | 14B | 32B |
|---|---|---|---|---|
| QuALITY, off | +.154 | +.216 | +.236 | +.260 |
| LongBench v2, off | +.124 | +.186 | +.134 | +.165 |
| ZebraLogic, on | +.205 | +.195 | +.265 | +.270 |
| DevEval | +.082 | +.106 | +.148 | +.182 |
| QMSum | +.058 | +.073 | +.092 | +.107 |

**Readout.**
- **Most of the 1.7B → 32B gap is already there at 4B.**
  - The 1.7B → 4B step is the largest one on every bench. It is 45–76% of the 1.7B → 32B gap:
    QuALITY .59, LB2 .75, ZebraLogic .76, DevEval .45, QMSum .54.
  - 8B − 4B is a tie on 4 of 5 benches (QuALITY +.062* is the exception). On ZebraLogic the 4B equals the 8B
    (.800 vs .790).
- **Is 32B much better than 8B? Better, but not by much.**
  - 32B − 8B is +.03 to +.08 and significant on 4 of 5: QuALITY +.044, ZebraLogic +.075, DevEval +.076, QMSum +.034.
  - LB2-off is a tie (−.021).
  - Most of the 8B → 32B gain is already at 14B. 32B − 14B ties on 4 of 5; DevEval +.034* is the exception.
  - So a 32B map has 4–8 points more headroom than an 8B map on DevEval / ZebraLogic / QuALITY. That is a
    wider gap to recover, not a different regime.
- **Gaps are small on QMSum (.06–.11) and LB2 (n 97).** A ratio there will have wide CIs. Gap recovered is
  reported with its CI and is defined only where M − 1.7B is significant, which holds for all 20 cells here.
- **32B letter-mass caveat (thinking off; `reports/1014_8b32b_headroom_and_benchmarks.md` §1.2).**
  - With the raw `…⏎Answer:` cue, the 32B puts only 6–51% of its next-token mass on the option letters; the 8B
    puts 73–96%.
  - Its thinking-off letter scores therefore understate it, most on LongBench v2. Thinking on, 32B scores .526 vs
    .454 for 8B there; thinking off, .423.
  - Read the 32B LB2-off (and to a lesser degree QuALITY-off) native as a floor. The 14B LB2-off dip (.392, a tie
    with 8B at n 97) has not been checked for the same artefact.
- **ZebraLogic halves** (1.7B / 4B / 8B / 14B / 32B):
  - first 100: .630 / .820 / .800 / .880 / .880;
  - items 100–199: .560 / .780 / .780 / .840 / .850.
  - The 32B extension behaves like every other model (the second half is .03–.07 harder). The reused first 100 are
    unchanged (.880, as in 1014).

## 2. Maps (Phase 2–3)

### 2.1 Fits (rc-8660e1807241, `kvt learn --prefill 1.7B --decode M`, H200, answers from the cache)
| receiver | map | held-out KL base → best (step) | stop | stage-2 s / step | notes |
|---|---|---|---|---|---|
| 4B | 72 × (8,192 → 1,024) | .4084 → .1396 (60) | early, step 80 | 10.7 | flat for 4 checks after step 60 |
| 8B (1016) | 72 | — → .10 (≈115) | early | — | reused |
| 14B | 80 | .3184 → .0998 (175) | early, step 195 | 14.4 | |
| 32B | 128 | .3550 → .1122 (145) | early, step 165 | 27.8 | peak 93 GiB allocated; 1 h 54 min including the 32B capture |

Code note (declared): the 4B fit ran on the code before 4325b76 (another session's FUSION change: new fields, hashed
only when set). The 14B / 32B fits ran on the code after it. The first 14B attempt crashed at the start of stage 2,
because a mid-run pull changed `kvt/reason.py`'s imports; it was re-run from the shared base cache.

### 2.2 Core 5: map vs natives (paired, clustered; gap recovered = (map − 1.7B) / (M − 1.7B))
| eval | 1.7B | map→4B | 4B | map4B − 1.7B | gap rec. 4B | map→8B | 8B | map8B − 1.7B | gap rec. 8B |
|---|---|---|---|---|---|---|---|---|---|
| QuALITY-off | .552 | .590 | .706 | +.038 [−.012, +.088] | .25 [−.09, .50] | .634 | .768 | +.082* | .38 [.19, .55] |
| LB2-off | .258 | .330 | .381 | +.072 [−.041, +.186] | .58 [−.60, 1.67] | .464 | .443 | +.206* | 1.11 [.68, 2.0] |
| ZebraLogic | .595 | .515 | .800 | −.080 [−.155, .000] | −.39 [−1.03, .00] | .500 | .790 | −.095* | −.49 [−1.08, −.12] |
| DevEval | .274 | .296 | .356 | +.022 [−.013, +.054] | .27 [−.18, .63] | .336 | .380 | +.062* | .59 [.28, .87] |
| QMSum | .322 | .315 | .380 | −.006 [−.036, +.022] | −.11 [−.91, .35] | .316 | .395 | −.006 | −.08 [−.54, .25] |

- **1.7B → 4B ties 1.7B on all five.**
  - It is significantly below the 4B native on four of them (QuALITY −.116, ZebraLogic −.285, DevEval −.060, QMSum
    −.064); LB2 is a tie.
  - ZebraLogic shows the familiar long-reasoning failure: 90 / 200 run out of budget at 8,192 tokens.
- **Recovery is lower at 4B than at 8B** on the benches where both are defined (QuALITY .25 vs .38, DevEval .27 vs
  .59). The CIs overlap.
  - The map costs about as much as at 8B (map − M ≈ −.06 to −.13 on QuALITY / DevEval / QMSum).
  - The 4B's gap over 1.7B is smaller, so less of it is left after that cost.

**1.7B → 14B (core 5):**

| eval | 1.7B | map→14B | 14B | map − 1.7B | map − 14B | gap rec. 14B |
|---|---|---|---|---|---|---|
| QuALITY-off | .552 | .644 | .788 | +.092 [+.042, +.142]* | −.144* | .39 [.21, .54] |
| LB2-off | .258 | .423 | .392 | +.165 [+.051, +.281]* | +.031 | 1.23 [.50, 3.6] |
| ZebraLogic | .595 | .565 | .860 | −.030 [−.100, +.040] | −.295* | −.11 [−.46, .13] |
| DevEval | .274 | .322 | .422 | +.048 [+.011, +.084]* | −.100* | .32 [.09, .52] |
| QMSum | .322 | .348 | .414 | +.026 [+.004, +.047]* | −.066* | .29 [.05, .49] |

### 2.3 Measured prefill cost (fused apply, `tools/receiver_maptime.py`, H200, synthetic ids, median of 10)

All times are ms per 1k context tokens.

| receiver | map params | tokens | 1.7B prefill | fused apply | receiver prefill | speedup (receiver / (1.7B + map)) |
|---|---|---|---|---|---|---|
| 4B | 0.60B | 1k | 18.2 | 5.0 | 27.0 | 1.16× |
| 4B | 0.60B | 8k | 12.1 | 4.6 | 26.9 | 1.61× |
| 14B | 0.67B | 1k | 16.0 | 5.5 | 59.0 | 2.74× |
| 14B | 0.67B | 8k | 12.1 | 5.1 | 62.9 | 3.66× |
| 8B (G2n8-sup1k file) | 0.60B | 1k | 16.5 | 5.0 | 36.6 | 1.70× |
| 8B | 0.60B | 8k | 12.2 | 4.6 | 38.1 | 2.27× (1016: 2.2×) |
| 32B | 1.07B | 1k | 16.4 | 8.4 | 131.9 | 5.32× |
| 32B | 1.07B | 8k | 12.1 | 7.8 | 146.6 | 7.38× |

## 3. Scaling summary: how usable is 1.7B as a source cache, up to 32B?

*(2026-10-18 00:20 UTC.)* All 18 plot evals, one generic map per receiver (rc-8660e1807241; the 8B column is the 1016
G2n8-sup1k map). The protocol, items and scorers are those of `plots/1013_p1_accuracy.png`.
- Plots: `plots/1013_p1_accuracy_{4B,14B,32B}.png`, also in `/workspace/lambda_OT/kvt/plots/`.
- Paired, cluster-resampled 95% CIs (* = the CI excludes 0).
- Gap recovered = (map − 1.7B) / (M − 1.7B) as a ratio on the same resamples. "n.d." = M − 1.7B is not significant.

**Headline.**
- **1.7B is a usable source cache all the way to 32B.** Recovery does not shrink with receiver size. It grows from
  4B to 14B and holds at 32B.

| receiver | beats 1.7B / ties / loses (of 18) | pooled recovery Σ(map − 1.7B) / Σ(M − 1.7B) | median gap recovered | mean gain over 1.7B | median map − M | prefill speedup (1k / 8k ctx) |
|---|---|---|---|---|---|---|
| 4B | 7 / 11 / 0 | .37 | .46 | +.042 | −.059 | 1.16× / 1.61× |
| 8B (1016) | 12 / 5 / 1 (ZebraLogic) | .51 | .59 | +.077 | −.052 | 1.70× / 2.27× |
| 14B | **14 / 4 / 0** | **.57** | **.69** | +.096 | −.056 | 2.74× / 3.66× |
| 32B | 12 / 6 / 0 | .53 | .52 | **+.099** | −.085 | **5.32× / 7.38×** |

- **Why recovery grows.**
  - The map costs roughly a fixed amount against its own receiver: median map − M ≈ −.05 to −.06 at 4B / 8B / 14B,
    and −.085 at 32B.
  - Meanwhile the receiver's gap over 1.7B grows: median .13 at 4B, .15 at 8B, .18 at 14B and 32B.
  - So a larger share of the gap survives the map's cost. At 4B the gap is too small for that, and the map ties 1.7B
    on 11 of 18 evals.
- **32B vs 14B.**
  - The mean absolute gain is the same (+.099 vs +.096). The 32B's extra headroom over 14B is small (Phase 1), and the
    map's cost against 32B is slightly larger.
  - 32B's distinctive result is ZebraLogic. It is the only generic map that does not trail 1.7B there: +.035
    [−.035, +.105], against −.095* (8B) and −.080 / −.030 (4B / 14B). On the fresh 274 puzzles it is again a tie,
    +.040 [−.026, +.106] (below).
- **Cost / benefit.**
  - Prefill speedup grows from 1.2–1.6× (4B, where transfer barely pays) to 5.3–7.4× (32B).
  - So the largest receiver gives the best trade: about the same accuracy gain over 1.7B as 14B, at 2× the speedup.
- **Where no receiver helps:** LongHealth (off and on: ties at every size; exact-detail lookup, 10 clusters). QMSum
  turns positive only at 14B (+.026*).
- **Deliverable 3 (iterate on 32B if it recovers badly) is not triggered.** The 1.7B → 32B recovery is in line with
  8B and 14B: pooled .53 vs .51 / .57; 12 / 18 beats and 0 losses.

**Accuracy per eval (map / native):**

| eval | n | 1.7B | map→4B / 4B | map→8B / 8B | map→14B / 14B | map→32B / 32B |
|---|---|---|---|---|---|---|
| HellaSwag, off | 500 (500) | 0.594 | 0.648 / 0.660 | 0.684 / 0.744 | 0.728 / 0.776 | 0.752 / 0.806 |
| PIQA, off | 500 (500) | 0.734 | 0.758 / 0.764 | 0.768 / 0.790 | 0.780 / 0.802 | 0.774 / 0.808 |
| ARC-C, off | 500 (500) | 0.382 | 0.420 / 0.512 | 0.460 / 0.552 | 0.458 / 0.568 | 0.446 / 0.566 |
| ZebraLogic, on | 200 (200) | 0.595 | 0.515 / 0.800 | 0.500 / 0.790 | 0.565 / 0.860 | 0.630 / 0.865 |
| QuALITY, off | 500 (50) | 0.552 | 0.590 / 0.706 | 0.634 / 0.768 | 0.644 / 0.788 | 0.644 / 0.812 |
| ContractNLI, off | 500 (50) | 0.478 | 0.516 / 0.560 | 0.652 / 0.636 | 0.604 / 0.658 | 0.672 / 0.764 |
| BAMBOO, off | 84 (22) | 0.679 | 0.798 / 0.845 | 0.833 / 0.869 | 0.845 / 0.869 | 0.845 / 0.857 |
| LongHealth, off | 200 (10) | 0.675 | 0.635 / 0.775 | 0.675 / 0.815 | 0.720 / 0.825 | 0.720 / 0.850 |
| LongBench v2, off | 97 (96) | 0.258 | 0.330 / 0.381 | 0.464 / 0.443 | 0.423 / 0.392 | 0.361 / 0.423 |
| QuALITY, on | 500 (50) | 0.638 | 0.660 / 0.772 | 0.708 / 0.838 | 0.736 / 0.856 | 0.732 / 0.894 |
| ContractNLI, on | 500 (50) | 0.628 | 0.704 / 0.762 | 0.732 / 0.758 | 0.790 / 0.814 | 0.758 / 0.774 |
| BAMBOO, on | 84 (22) | 0.798 | 0.857 / 0.881 | 0.869 / 0.893 | 0.881 / 0.893 | 0.869 / 0.869 |
| LongHealth, on | 200 (10) | 0.775 | 0.735 / 0.850 | 0.785 / 0.870 | 0.830 / 0.890 | 0.810 / 0.895 |
| LongBench v2, on | 97 (96) | 0.206 | 0.381 / 0.351 | 0.309 / 0.454 | 0.371 / 0.423 | 0.371 / 0.526 |
| DevEval | 500 (76) | 0.274 | 0.296 / 0.356 | 0.336 / 0.380 | 0.322 / 0.422 | 0.360 / 0.456 |
| QMSum | 274 (34) | 0.322 | 0.315 / 0.380 | 0.316 / 0.395 | 0.348 / 0.414 | 0.345 / 0.429 |
| MATH-500 | 500 (500) | 0.712 | 0.790 / 0.852 | 0.812 / 0.842 | 0.838 / 0.884 | 0.830 / 0.878 |
| BigCodeBench | 500 (96) | 0.308 | 0.408 / 0.438 | 0.458 / 0.492 | 0.446 / 0.504 | 0.474 / 0.522 |

| eval | 4B: map − 1.7B | 8B: map − 1.7B | 14B: map − 1.7B | 32B: map − 1.7B | gap rec. 4B | gap rec. 8B | gap rec. 14B | gap rec. 32B |
|---|---|---|---|---|---|---|---|---|
| HellaSwag, off | +0.054 [+0.024, +0.084]* | +0.090 [+0.058, +0.124]* | +0.134 [+0.100, +0.168]* | +0.158 [+0.124, +0.194]* | 0.82 [0.43, 1.43] | 0.60 [0.44, 0.76] | 0.74 [0.61, 0.86] | 0.75 [0.64, 0.85] |
| PIQA, off | +0.024 [-0.006, +0.054] | +0.034 [+0.004, +0.064]* | +0.046 [+0.014, +0.078]* | +0.040 [+0.006, +0.074]* | n.d. | 0.61 [0.11, 1.07] | 0.68 [0.31, 1.03] | 0.54 [0.12, 0.85] |
| ARC-C, off | +0.038 [+0.002, +0.074]* | +0.078 [+0.040, +0.116]* | +0.076 [+0.036, +0.116]* | +0.064 [+0.022, +0.108]* | 0.29 [0.02, 0.52] | 0.46 [0.26, 0.64] | 0.41 [0.22, 0.57] | 0.35 [0.14, 0.53] |
| ZebraLogic, on | -0.080 [-0.155, +0.000] | -0.095 [-0.165, -0.025]* | -0.030 [-0.100, +0.040] | +0.035 [-0.035, +0.105] | -0.39 [-1.03, 0.00] | -0.49 [-1.08, -0.12] | -0.11 [-0.46, 0.13] | 0.13 [-0.16, 0.35] |
| QuALITY, off | +0.038 [-0.012, +0.088] | +0.082 [+0.034, +0.128]* | +0.092 [+0.042, +0.142]* | +0.092 [+0.044, +0.142]* | 0.25 [-0.09, 0.50] | 0.38 [0.19, 0.54] | 0.39 [0.21, 0.54] | 0.35 [0.19, 0.49] |
| ContractNLI, off | +0.038 [-0.018, +0.094] | +0.174 [+0.126, +0.222]* | +0.126 [+0.078, +0.172]* | +0.194 [+0.122, +0.266]* | 0.46 [-0.50, 0.79] | 1.10 [0.91, 1.38] | 0.70 [0.53, 0.88] | 0.68 [0.50, 0.83] |
| BAMBOO, off | +0.119 [+0.037, +0.207]* | +0.155 [+0.076, +0.239]* | +0.167 [+0.071, +0.272]* | +0.167 [+0.071, +0.269]* | 0.71 [0.43, 0.92] | 0.81 [0.46, 1.29] | 0.88 [0.67, 1.13] | 0.93 [0.60, 1.40] |
| LongHealth, off | -0.040 [-0.110, +0.035] | +0.000 [-0.060, +0.065] | +0.045 [-0.035, +0.100] | +0.045 [-0.030, +0.130] | -0.40 [-1.56, 0.31] | 0.00 [-0.74, 0.35] | 0.30 [-0.24, 0.73] | 0.26 [-0.27, 0.55] |
| LongBench v2, off | +0.072 [-0.041, +0.186] | +0.206 [+0.091, +0.323]* | +0.165 [+0.051, +0.281]* | +0.103 [-0.020, +0.219] | 0.58 [-0.60, 1.67] | 1.11 [0.68, 2.00] | 1.23 [0.50, 3.60] | 0.62 [-0.18, 1.33] |
| QuALITY, on | +0.022 [-0.022, +0.066] | +0.070 [+0.028, +0.114]* | +0.098 [+0.054, +0.142]* | +0.094 [+0.050, +0.138]* | 0.16 [-0.19, 0.43] | 0.35 [0.15, 0.53] | 0.45 [0.27, 0.62] | 0.37 [0.22, 0.50] |
| ContractNLI, on | +0.076 [+0.034, +0.116]* | +0.104 [+0.062, +0.146]* | +0.162 [+0.118, +0.206]* | +0.130 [+0.086, +0.172]* | 0.57 [0.29, 0.82] | 0.80 [0.56, 1.08] | 0.87 [0.68, 1.07] | 0.89 [0.68, 1.13] |
| BAMBOO, on | +0.060 [+0.000, +0.128] | +0.071 [+0.000, +0.150] | +0.083 [+0.000, +0.167] | +0.071 [+0.000, +0.157] | 0.71 [0.00, 1.00] | 0.75 [0.00, 1.33] | 0.88 [0.00, 2.00] | n.d. |
| LongHealth, on | -0.040 [-0.110, +0.030] | +0.010 [-0.060, +0.070] | +0.055 [-0.005, +0.110] | +0.035 [-0.030, +0.095] | -0.53 [-3.25, 0.30] | 0.11 [-0.73, 0.77] | 0.48 [-0.08, 0.95] | 0.29 [-0.40, 0.68] |
| LongBench v2, on | +0.175 [+0.062, +0.289]* | +0.103 [+0.000, +0.206] | +0.165 [+0.051, +0.281]* | +0.165 [+0.052, +0.281]* | 1.21 [0.65, 2.75] | 0.42 [0.00, 0.77] | 0.76 [0.29, 1.33] | 0.52 [0.20, 0.79] |
| DevEval | +0.022 [-0.013, +0.054] | +0.062 [+0.023, +0.098]* | +0.048 [+0.011, +0.084]* | +0.086 [+0.048, +0.121]* | 0.27 [-0.18, 0.63] | 0.58 [0.28, 0.87] | 0.32 [0.09, 0.52] | 0.47 [0.27, 0.66] |
| QMSum | -0.006 [-0.036, +0.022] | -0.006 [-0.032, +0.020] | +0.026 [+0.004, +0.047]* | +0.023 [-0.013, +0.057] | -0.11 [-0.91, 0.35] | -0.08 [-0.54, 0.25] | 0.29 [0.05, 0.49] | 0.21 [-0.15, 0.47] |
| MATH-500 | +0.078 [+0.042, +0.116]* | +0.100 [+0.062, +0.138]* | +0.126 [+0.088, +0.164]* | +0.118 [+0.080, +0.156]* | 0.56 [0.34, 0.75] | 0.77 [0.55, 1.02] | 0.73 [0.58, 0.88] | 0.71 [0.55, 0.86] |
| BigCodeBench | +0.100 [+0.051, +0.146]* | +0.150 [+0.109, +0.191]* | +0.138 [+0.087, +0.189]* | +0.166 [+0.114, +0.213]* | 0.77 [0.50, 1.04] | 0.82 [0.65, 1.01] | 0.70 [0.51, 0.89] | 0.78 [0.63, 0.93] |

The pooled recovery is descriptive (a sum over benches with different clusterings; no CI). The per-eval CIs are above.

**ZebraLogic fresh 274** (items 200–473, never used anywhere in this study; puzzle-clustered, paired):

| arm | accuracy |
|---|---|
| 1.7B | .569 [.507, .628] |
| 1.7B→32B map | .609 [.551, .668] |
| 32B | .865 [.825, .905] |
| 1.7B→8B sup1k map | .540 [.482, .599] |

- Map 32B − 1.7B: +.040 [−.026, +.106], a tie. The 8B map − 1.7B is −.029 [−.095, +.040], also a tie.
- On both ZebraLogic sets the 32B map is a tie with a positive point estimate (+.035 on 200, +.040 on fresh 274).
  The 8B map was negative on both sets. So the 32B map **no longer trails** 1.7B on long grid reasoning, but it does
  not clearly beat it either.
- Declared: the 1.7B fresh rows here are a new draw (continuous sampler; .569). The 1016 fresh-274 1.7B native
  (.609) came from another store and run.

## 4. Source axis: does a bigger source cache transfer better? (4B → 8B / 14B / 32B, same recipe)

*(2026-10-18 02:30 UTC; core 5. The other 13 evals are running.)*
- **Setup:** the same rc-8660e1807241, run as `kvt learn --prefill 4B --decode M`, so only the source changes.
- **Couplings forced by the source (declared):**
  - stage-1 features are the 4B's 8-layer relative-depth band of its 36 layers (c(t) = t·35/(L−1));
  - the docs are tokenized by the 4B tokenizer, which is byte-identical to the 1.7B's.
- **Stage-2 supervision:** the same cached receiver answers.
  - For 8B these are the big→small session's cap-1024 answers, generated at cap 1,024. The 1.7B→8B sup1k map used
    8B's cap-4,096 turns cut to 1,024: same streams and distribution, not bitwise.
- **Fits** (held-out KL, base → best (step); descriptive only, never used to rank):

| pair | base | best (step) | stop |
|---|---|---|---|
| 4B→8B | .1231 | .0569 (105) | 125 |
| 4B→14B | .2187 | .0651 (180) | 200 |
| 4B→32B | .3381 | .0908 (165) | 185 |

  For comparison, the 1.7B-source best KLs on the same receivers are ≈.10 (8B), .0998 (14B) and .1122 (32B).

**Receiver 8B** (natives 1.7B / 4B / 8B; maps 1.7B→8B and 4B→8B):

| eval | 1.7B | 4B | 8B | map 1.7B→8B | map 4B→8B | 4B-src − 1.7B-src map | 4B-src map − 4B | 4B-src map − 8B | gap rec. vs 4B |
|---|---|---|---|---|---|---|---|---|---|
| QuALITY-off | 0.552 | 0.706 | 0.768 | 0.634 | 0.700 | +0.066 [+0.030, +0.102]* | -0.006 [-0.034, +0.024] | -0.068 [-0.096, -0.040]* | -0.10 [-1.00, 0.29] |
| LB2-off | 0.258 | 0.381 | 0.443 | 0.464 | 0.433 | -0.031 [-0.133, +0.072] | +0.052 [-0.041, +0.146] | -0.010 [-0.093, +0.073] | n.d. |
| ZebraLogic | 0.595 | 0.800 | 0.790 | 0.500 | 0.760 | +0.260 [+0.195, +0.325]* | -0.040 [-0.095, +0.015] | -0.030 [-0.090, +0.030] | n.d. |
| DevEval | 0.274 | 0.356 | 0.380 | 0.336 | 0.378 | +0.042 [+0.016, +0.068]* | +0.022 [-0.004, +0.048] | -0.002 [-0.031, +0.027] | n.d. |
| QMSum | 0.322 | 0.380 | 0.395 | 0.316 | pending | — | — | — | n.d. |

**Receiver 14B** (natives 1.7B / 4B / 14B; maps 1.7B→14B and 4B→14B):

| eval | 1.7B | 4B | 14B | map 1.7B→14B | map 4B→14B | 4B-src − 1.7B-src map | 4B-src map − 4B | 4B-src map − 14B | gap rec. vs 4B |
|---|---|---|---|---|---|---|---|---|---|
| QuALITY-off | 0.552 | 0.706 | 0.788 | 0.644 | 0.720 | +0.076 [+0.044, +0.108]* | +0.014 [-0.022, +0.050] | -0.068 [-0.100, -0.036]* | 0.17 [-0.38, 0.51] |
| LB2-off | 0.258 | 0.381 | 0.392 | 0.423 | 0.330 | -0.093 [-0.177, -0.010]* | -0.052 [-0.165, +0.062] | -0.062 [-0.153, +0.031] | n.d. |
| ZebraLogic | 0.595 | 0.800 | 0.860 | 0.565 | 0.735 | +0.170 [+0.105, +0.235]* | -0.065 [-0.125, -0.005]* | -0.125 [-0.180, -0.075]* | -1.08 [-6.67, 0.00] |
| DevEval | 0.274 | 0.356 | 0.422 | 0.322 | 0.398 | +0.076 [+0.043, +0.113]* | +0.042 [+0.009, +0.077]* | -0.024 [-0.051, +0.004] | 0.64 [0.19, 1.06] |
| QMSum | 0.322 | 0.380 | 0.414 | 0.348 | 0.395 | +0.047 [+0.021, +0.070]* | +0.015 [-0.006, +0.035] | -0.019 [-0.047, +0.007] | 0.44 [-0.22, 1.45] |

**Receiver 32B** (natives 1.7B / 4B / 32B; maps 1.7B→32B and 4B→32B):

| eval | 1.7B | 4B | 32B | map 1.7B→32B | map 4B→32B | 4B-src − 1.7B-src map | 4B-src map − 4B | 4B-src map − 32B | gap rec. vs 4B |
|---|---|---|---|---|---|---|---|---|---|
| QuALITY-off | 0.552 | 0.706 | 0.812 | 0.644 | 0.716 | +0.072 [+0.042, +0.104]* | +0.010 [-0.024, +0.044] | -0.096 [-0.132, -0.062]* | 0.09 [-0.28, 0.38] |
| LB2-off | 0.258 | 0.381 | 0.423 | 0.361 | 0.381 | +0.021 [-0.061, +0.103] | +0.000 [-0.112, +0.113] | -0.041 [-0.135, +0.052] | n.d. |
| ZebraLogic | 0.595 | 0.800 | 0.865 | 0.630 | 0.650 | +0.020 [-0.045, +0.085] | -0.150 [-0.220, -0.085]* | -0.215 [-0.280, -0.150]* | -2.31 [-12.01, -0.73] |
| DevEval | 0.274 | 0.356 | 0.456 | 0.360 | 0.388 | +0.028 [-0.002, +0.059] | +0.032 [+0.000, +0.062] | -0.068 [-0.106, -0.030]* | 0.32 [0.00, 0.63] |
| QMSum | 0.322 | 0.380 | 0.429 | 0.345 | 0.358 | +0.013 [-0.014, +0.040] | -0.022 [-0.050, +0.005] | -0.071 [-0.101, -0.043]* | -0.44 [-2.05, 0.08] |



**All 18 evals** (beats / ties / losses):

| receiver M | 4B→M vs 1.7B→M map | 4B→M vs the 4B native | 4B→M vs 1.7B | 4B→M vs M native |
|---|---|---|---|---|
| 8B | 10 / 8 / 0 | 3 / 15 / 0 | 18 / 0 / 0 | 1 / 12 / 5 |
| 14B | 8 / 9 / 1 | 4 / 13 / 1 | 17 / 1 / 0 | 0 / 9 / 9 |
| 32B | 5 / 12 / 1 | 1 / 16 / 1 | 16 / 2 / 0 | 0 / 7 / 11 |

- **Source vs receiver.** A bigger source lifts every map. But the 4B-source maps essentially reproduce the 4B native:
  they tie it on 13–16 of 18. Beats over it: 8B HellaSwag / ContractNLI-off / BCB; 14B HellaSwag / DevEval /
  BAMBOO-think / BCB; 32B HellaSwag.
- **Gains shrink as the receiver grows.** The map's gain over its own source shrinks with receiver size, and its
  deficit to the receiver native grows (5 → 9 → 11 losses).
- **Interpretation:** with this recipe, a map carries the receiver's decoding benefit on top of the source cache only
  when the source → receiver gap is large (1.7B → 14B / 32B). From a 4B cache, the 32B receiver decodes about as
  well as the 4B itself.

**Reading (core 5).**
- **A 4B source cache is much better than a 1.7B one for the same receiver at 8B and 14B.**
  - The 4B-source map beats the 1.7B-source map on QuALITY (+.066 / +.076), ZebraLogic (+.260 / +.170) and
    DevEval (+.042 / +.076). At 14B it also wins QMSum (+.047).
  - LB2-off is a tie at 8B and −.093* at 14B (n 97).
  - 4B→8B is within ±.03 of the 8B native on LB2, ZebraLogic and DevEval, but −.068 on QuALITY.
- **At 32B the source upgrade buys much less.**
  - Only QuALITY improves (+.072*). ZebraLogic +.020, DevEval +.028, QMSum +.013 and LB2 +.021 are all ties.
  - 4B→32B stays well below the 32B native (−.07 to −.22) and roughly at the 4B native's level. So with a 4B source,
    a 32B receiver adds little on these five benches beyond what the 4B already does alone.
  - The 64-layer receiver seems to be the bottleneck here, not the source.
- **Gap recovered against the map's own source**, (map − 4B) / (M − 4B), is small or undefined.
  - M − 4B is small (8B ≈ 4B on 4 of 5), so the ratio is mostly undefined.
  - Where it is defined: DevEval .64 (14B) and .32 (32B), QuALITY .17 / .09.
  - In other words, the more of the gap the source already covers, the less is left for the map to recover. Its
    roughly fixed cost against the receiver (≈ −.02 to −.10) then eats most of the remaining headroom.

## 5. ZebraLogic task maps for 14B and 32B (user decision: ZebraLogic only)

**Recipe and setup.**
- The 1013 task-KVLingo recipe, `sweeps/1013_task_zebralogic_kvlingo.json` = rc-d20f4e599ee7, unchanged. The only
  change is decode = M.
- Recipe details: stage 1 on the ZebraLogic train documents (465 items / 149,888 tokens, stride 1), ν 2; stage 2 = KL
  on the first 1,024 tokens of M's own thinking traces of the 465 train items; early stop on the 52 val items.
- Traces: `kvt.reason --bench zebralogic_task_{train,val} --decode M --arms B --max-new 1088 --alloc-new 4096 --seed 0
  --batch 32`. This is the 8B protocol; batch 32 = auto_batch at 4,096 on an H200 for both receivers.
  - Cached byte-identical, with a manifest, in `/workspace/lambda_OT/kvt/policy_answers/<M>/task-zebralogic/`.
  - 32B: 146 / 465 train traces finish within 1,088 tokens; 14B: 63.
- No code change was needed: traces are looked up model-keyed. `TASK_PAIR` / `taskdata.stats` use "8B" only for the
  tokenizer and for printing.

**Fits** (val trace KL, step 0 → best):

| receiver | step 0 | best (step) | stop |
|---|---|---|---|
| 14B | .0543 | .0197 (115) | 135 |
| 32B | .1372 | .0605 (70) | 90 |

**ZebraLogic, paired and puzzle-clustered** (`.rs1017/task_zebra.py`; fresh = items 200–473):

| receiver | set | 1.7B | generic map | **task map** | M native | task − 1.7B | task − generic | task − M | gap recovered (task) |
|---|---|---|---|---|---|---|---|---|---|
| 14B | eval 200 | .595 | .565 | **.830** | .860 | +.235* | +.265* | −.030 [−.070, +.010] | .89 [.73, 1.04] |
| 14B | fresh 274 | .569 | .533 | **.821** | .858 | +.252* | +.288* | −.036 [−.077, +.004] | .87 [.74, 1.01] |
| 32B | eval 200 | .595 | .630 | **.785** | .865 | +.190* | +.155* | −.080 [−.130, −.030]* | .70 [.53, .88] |
| 32B | fresh 274 | .569 | .609 | **.825** | .865 | +.255* | +.215* | −.040 [−.080, +.004] | .86 [.73, 1.01] |

**Reading.**
- **The ZebraLogic task map works at every receiver size.** Generic maps only tie 1.7B. The task map recovers
  .70–.89 of the 1.7B → M gap and ties the receiver native on 3 of 4 (eval, fresh) × (14B, 32B) cells. It reproduces
  the 1013 8B result (task map .79 = 8B native).
- **At 32B the task map is a little weaker.** It is −.080* below the 32B native on the 200 eval items and a tie
  (−.040) on fresh.
  - It also makes the 32B think longer: 277 / 474 first passes run out of budget at 4,096 tokens, and 84 / 474 are
    still out of budget at 8,192. The native ran out on 12 / 100 in 1014.
  - So the residual 32B loss is a long-output (drift) effect, as diagnosed for generic maps in 1015. It is not a
    reading failure.
- The light-green task bar is drawn in the ZebraLogic group of `plots/1013_p1_accuracy_{14B,32B}.png`, with
  `tools/plot_1013_p1.py --receiver M --receiver-task zebralogic=rc-d20f4e599ee7`.

## 6. Reasoning on vs off for code (DevEval, BigCodeBench). Pre-registered 2026-10-18 03:35 UTC, before any think row exists

**Benches.**
- `deveval_think` / `bcb_think`: the same 500 items, contexts and instructions as `deveval` / `bcb`. Only the Qwen3
  thinking template is switched on.
- Budget: first pass 4,096, out-of-budget retry 8,192.
- Scoring: only the text after `</think>`, with the same scorers and keys (deveval-score-v2-clean;
  bcb-score-v1+env-31ee2bc7f098, with /nonexistent_path present). No closed answer = fail.

**Arms, seed 0, all 500 items.**
1. Natives 1.7B, 8B and 32B; the 1.7B→8B map (G2n8-sup1k file) and the 1.7B→32B map.
2. If time allows: 4B / 14B natives and maps.

**Readout, fixed in advance.** Per receiver M and bench, paired and cluster-resampled (DevEval: repos; BCB: library
groups):
- (a) the native reasoning effect, M_on − M_off;
- (b) the map reasoning effect, map_on − map_off;
- (c) the map's gain over 1.7B with thinking on, map_on − 1.7B_on, against the off value map_off − 1.7B_off.

**Decision rule.**
- "The map's gain survives reasoning" = (c-on) has a CI above 0.
- "Shrinks" = (c-on) is a tie, or its paired difference to (c-off) is significantly negative. That second test uses
  the per-item difference-in-differences (map_on − 1.7B_on) − (map_off − 1.7B_off) on the same resamples.
- Small or non-significant differences are ties. The off rows are the existing ones (§3).
- No other contrasts are added after looking.

### 6.1 Results (2026-10-18 06:45 UTC; partial, user decision: GPUs moved to the non-Qwen study)

Status of the pre-registered arms:
- **Complete (500 items each, 4,096 + 8k retry):** 1.7B, 8B and 32B arms are listed below; complete are 1.7B
  native, 8B native, 1.7B→8B map (G2n8-sup1k file) and 1.7B→14B map, on both benches.
- **Parked (commands in `/root/rs/q/PARKED_think_4B_14B.txt`; kvt.reason resumes finished rows):**
  - 32B native: DevEval-think 196 / 500 rows, BCB-think 223 / 500.
  - 1.7B→32B map: DevEval-think first pass 500 / 500, retry not run; BCB-think not started.
  - The optional 4B / 14B natives and the 4B map.
- No 32B contrast is reported.

**Pre-registered readout** (paired, cluster-resampled: DevEval repos, BCB library groups; * = CI excludes 0):

| receiver | bench | 1.7B off / on | M off / on | map off / on | (a) M on − off | (b) map on − off | (c-off) map − 1.7B | **(c-on) map − 1.7B** | DiD (c-on) − (c-off) |
|---|---|---|---|---|---|---|---|---|---|
| 8B | DevEval | .274 / .234 | .380 / .400 | .336 / .322 | +.020 (tie) | −.014 (tie) | +.062* | **+.088 [+.046, +.132]*** | +.026 [−.025, +.080] |
| 8B | BCB | .308 / .334 | .492 / .502 | .458 / .430 | +.010 (tie) | −.028 (tie) | +.150* | **+.096 [+.045, +.141]*** | **−.054 [−.109, −.006]*** |
| 14B | DevEval | .274 / .234 | .422 / (parked) | .322 / .390 | — | **+.068*** | +.048* | **+.156 [+.116, +.198]*** | **+.108 [+.054, +.164]*** |
| 14B | BCB | .308 / .334 | .504 / (parked) | .446 / .468 | — | +.022 (tie) | +.138* | **+.134 [+.074, +.187]*** | −.004 (tie) |

**Verdicts by the pre-registered rule.**
- **The map's gain over 1.7B survives reasoning in all four complete cells:** (c-on) CI above 0 everywhere.
- **8B BCB also "shrinks":** the DiD is significantly negative (−.054). The gain falls from +.150 to +.096 while
  staying significant.
- **8B DevEval:** survives, no change (DiD a tie).
- **14B DevEval:** the gain grows (+.048 → +.156, DiD +.108*). Thinking helps the 14B map (+.068*) while it hurts
  1.7B (−.040*, below).
- **14B BCB:** survives, unchanged.

**Descriptive** (not part of the decision):
- Thinking does not help the natives on code: 1.7B DevEval −.040* (BCB +.026, tie); 8B ties on both.
- Thinking is expensive: the 8B native runs out of budget at 4,096 tokens on 280 / 500 DevEval items (retried at 8k).
