# 1013 sweep report — generic vs task-specific KV maps (1.7B→8B, 8B→32B)

## Update 1 (2026-10-14 ~11:10 UTC): P1 = 1.7B→8B at n=100 (screen) — generic maps complete, task maps arriving

**Short summary (P1, 1.7B→8B; thinking-on numbers are "n=100 (screen)"; ties = CI includes 0):**
- **Thinking off, generic maps work.** HeteroFold and KVLingo beat A:
  - Short QA pooled: HeteroFold +.064 [+.043, +.084], KVLingo +.076 [+.057, +.095].
  - Long QA pooled: HeteroFold +.058 [+.027, +.089], KVLingo +.062 [+.034, +.091].
  - Ridge beats A only on short QA (+.029); on long QA it ties A (−.028 [−.069, +.012]).
  - Best single results: KVLingo on ContractNLI reaches B (.632 vs B .636; gap closed .98). HeteroFold on QuALITY +.092 (gap closed .43). On LongBench2 HeteroFold is +.134 (gap closed .72).
- **LongHealth (thinking off) is the exception.** All three generic maps are BELOW A (−.135 to −.235) and land near the question-only floor (Bq .415). The 1.7B's ~12k-token patient records do not transfer through FineWeb maps.
- **Thinking on, generic maps mostly do NOT help.**
  - Below A on ZebraLogic (−.46 to −.63), QuALITY (−.14 to −.22) and LongHealth (−.18 to −.33).
  - Ties with A on ContractNLI and BAMBOO (HeteroFold/KVLingo; ridge is below A on BAMBOO).
  - Beats A only on LongBench2 (ridge +.134*, HeteroFold +.124*, KVLingo +.093 tie; gap closed about .5).
  - Failure mode: on ZebraLogic, B reasoning over the mapped puzzle loses exact clue recall and loops or exhausts the budget. Samples were checked: coherent text, not a pipeline bug.
- **Method contrasts (generic):** KVLingo ≈ HeteroFold almost everywhere (ties). Exceptions:
  - KVLingo is better on ARC (+.038*), ContractNLI-off (+.062*) and ZebraLogic (+.17*, though both are far below A).
  - HeteroFold is better on QuALITY-off (+.050*).
  - Both beat ridge on most benchmarks.
- **Task-specific maps (first result):** the ZebraLogic task ridge map scores .60 vs .11 for the generic ridge map (task − generic +.49 [+.38, +.60]*). It ties A (−.03) and its out-of-budget retries are still pending. The other task maps are fitting or evaluating; the tables mark them "pending" and will be filled in the next update.
- **Native gate:** B − A is significant on every P1 benchmark (thinking off and on), so no benchmark was deprioritised.

**Status at this update:**
- **P1 generic:** 3 maps × 14 benchmark regimes are done, including out-of-budget retries.
- **P1 task maps:**
  - ZebraLogic: ridge and HeteroFold fitted; ridge evaluated.
  - QuALITY: ridge fitted; HeteroFold/KVLingo fitting.
  - ContractNLI: waits for QuALITY's captures to be freed (host-RAM / `/dev/shm` budget).
  - LongHealth, BAMBOO, LongBench2: queued.
- **P2 (8B→32B, generic only):** queued behind the P1 task jobs. Natives, the 32B capture, 3 fits, thinking-off evals on all rows, thinking-on at n=100 + retry.
- **Phase 3 (extending thinking-on to every eval item):** not started.

## Deviations from `instructions/1013_sweep.md` and run decisions (all logged in `/workspace/lambda_OT/kvt/q1013/DECISIONS.log`)
1. **6 GPUs, not 7:** the pod has 6×H200, so the queue ran `--gpus 0..5`. Hardware: 96 cores, 2 TB RAM (container cgroup 1.51 TB, `/dev/shm` 703 GB), `/` 30 GB, `/workspace` geesefs volume.
2. **Phase ordering:** Phase 2 was queued right after this P1 report, while P1 task maps were still fitting, not after all P1 task maps were scored. The task-map pipeline (traces → stride-1 captures → 18 fits → evals) would otherwise have left GPUs idle for hours. The P1 task-map tables are filled in by later updates of this report.
3. **OOM batch changes (§7; evaluation batches only, kept for the whole benchmark):**
   - `longbench2_28k_think`, every P1 A→B arm (generic + task): `--batch 12` first pass / `10` retry. Auto chose 20 and OOMed on the second batch.
   - `bamboo_paperqa_16k_think`, the HeteroFold arms (generic + task): `--batch 16`. Auto 32 OOMed on the second batch.
   - Partial rows from the failed runs were archived (`kvt/reason/_archive/oom_*`), not mixed in.
   - Root cause, found later by the 32B smoke work: the previous batch's StaticCache survived in a reference cycle. It is fixed in `bb912a65` (`gc.collect()` before allocation; tokens unchanged). Every P2 32B generation runs on the fixed code with `--batch auto`.
4. **ZebraLogic health (§7):**
   - The B native is out of budget on 19% of items after the 8,192 retry (> 10%), so it is reported.
   - The ridge-generic arm is 34% looped after the retry (> 30% looped + unparseable), so it is stopped: no Phase-3 extension.
   - HeteroFold-generic gets 0/100 correct (78% out of budget + 22% looped after retry).
5. **Generic KVLingo never early-stopped:** held-out KL was still improving at the 160-step cap (best .128 @ 160), so it is the full 1,280-doc budget. HeteroFold early-stopped: selected step 120, stopped at 280, KL .283 → .179.
6. **HeteroFold lr warmup:** §3.1 says "constant lr after a 5% warmup" for both methods, so `CalibStage.warmup_frac=0.05` was added for HeteroFold (it had no warmup before; hashed only when set).
7. **Task data sizes** (`python -m kvt.taskdata stats`):
   - ContractNLI val is 85 items (5 contracts × 17 questions, since a 6th contract exceeds the 100 cap).
   - Passes per item at the 1,280-view cap are higher than the plan's estimates for the tiny pools, because val is carved out first: LongBench2 85 (15 train items), BAMBOO 19, LongHealth 8. All are flagged tiny-data.
8. **Task ridge k-selection:** the val prefill spans all end in "\n\n", so the canonical last-token NLL rule always scores the same boundary token. That gives a weak k signal; it is reported as-is (the canonical rule was not changed).
9. **Short QA has no Bq arm** (no document to remove).
10. **Infrastructure incidents (no effect on results):**
    - The first generic fits failed: the FineWeb token-count cache had not been warmed, and offline mode blocked streaming. The capture-store directory was also missing. After the warm, the same job ids were re-run.
    - geesefs returned transient ENOMEM/SIGBUS on `/workspace` reads/writes under load. Jobs were re-run and resumed from intact files.
    - The 1.7B generic capture was removed from `/dev/shm` after the P1 generic fits, to make room for the task and 32B captures. It can be recomputed.
11. **Storage:** all results, mappers, configs, traces, logs and this report are on `/workspace/lambda_OT` (queue state mirrored to `/workspace/lambda_OT/kvt/q1013/q` every 10 min). Only weights and the capture/teacher scratch stores are in `/dev/shm`.

---

## Full tables (generated by `tools/sweep1013_report.py`, P1 at n=100)

_Generated 2026-10-14 11:01 UTC by `tools/sweep1013_report.py` from `/workspace/lambda_OT/kvt/q1013/analysis/cfgs.json`. 95% CIs: 10,000 bootstrap resamples of whole documents (patients / papers / puzzles; short QA: items), seed 0; paired on identical questions; * = CI excludes 0; differences inside the CI are ties. Thinking-on first-pass numbers are labelled "n=100 (screen)". One training seed (measured seed noise on comparable maps ≈ ±1.5 points on QA). Do not compare with older runs (different recipe and eval sets)._

## Summary (auto-generated; Δ vs A of each map, verdict by CI)

**1.7B→8B**
- off · hellaswag (n=500): B − A +0.150 [+0.114, +0.186] *; ridge generic +0.058 (beats A); HeteroFold generic +0.088 (beats A); KVLingo generic +0.090 (beats A)
- off · piqa (n=500): B − A +0.056 [+0.022, +0.088] *; ridge generic +0.016 (tie with A); HeteroFold generic +0.046 (beats A); KVLingo generic +0.042 (beats A)
- off · arc_challenge (n=500): B − A +0.170 [+0.130, +0.212] *; ridge generic +0.012 (tie with A); HeteroFold generic +0.058 (beats A); KVLingo generic +0.096 (beats A)
- off · quality_d50q10 (n=500): B − A +0.216 [+0.166, +0.268] *; ridge generic +0.000 (tie with A); HeteroFold generic +0.092 (beats A); KVLingo generic +0.042 (tie with A)
- off · contractnli_d50q10 (n=500): B − A +0.158 [+0.108, +0.208] *; ridge generic +0.010 (tie with A); HeteroFold generic +0.092 (beats A); KVLingo generic +0.154 (beats A)
- off · bamboo_paperqa_16k (n=84): B − A +0.190 [+0.105, +0.283] *; ridge generic -0.071 (tie with A); HeteroFold generic +0.107 (beats A); KVLingo generic +0.095 (tie with A)
- off · longhealth_test (n=200): B − A +0.140 [+0.080, +0.205] *; ridge generic -0.235 (below A); HeteroFold generic -0.170 (below A); KVLingo generic -0.135 (below A)
- off · longbench2_28k (n=97): B − A +0.186 [+0.072, +0.299] *; ridge generic +0.093 (tie with A); HeteroFold generic +0.134 (beats A); KVLingo generic +0.072 (tie with A)
- on · zebralogic (n=100 (screen)): B − A +0.170 [+0.090, +0.250] *; ridge generic -0.520 (below A); HeteroFold generic -0.630 (below A); KVLingo generic -0.460 (below A); ridge task -0.030 (tie with A)
- on · quality_d50q10_think (n=100 (screen)): B − A +0.130 [+0.040, +0.220] *; ridge generic -0.220 (below A); HeteroFold generic -0.140 (below A); KVLingo generic -0.140 (below A)
- on · contractnli_d50q10_think (n=100 (screen)): B − A +0.180 [+0.070, +0.290] *; ridge generic -0.070 (tie with A); HeteroFold generic +0.020 (tie with A); KVLingo generic +0.050 (tie with A)
- on · bamboo_paperqa_16k_think (n=84): B − A +0.095 [+0.024, +0.172] *; ridge generic -0.214 (below A); HeteroFold generic +0.036 (tie with A); KVLingo generic +0.048 (tie with A)
- on · longhealth_test_think (n=100 (screen)): B − A +0.110 [+0.020, +0.190] *; ridge generic -0.330 (below A); HeteroFold generic -0.190 (below A); KVLingo generic -0.180 (below A)
- on · longbench2_28k_think (n=97): B − A +0.247 [+0.144, +0.354] *; ridge generic +0.134 (beats A); HeteroFold generic +0.124 (beats A); KVLingo generic +0.093 (tie with A)

## 1.7B→8B

### 1.7B→8B: thinking off

#### hellaswag — 1.7B→8B, thinking off

n=500 of 500, 500 items; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole items (seed 0); * = CI excludes 0. B − A = +0.150 [+0.114, +0.186] *

| arm | acc [95% CI] | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|
| A | 0.594 [0.552, 0.636] |  | -0.150 [-0.186, -0.114] * |  |
| B | 0.744 [0.706, 0.782] | +0.150 [+0.114, +0.186] * |  |  |
| ridge generic (`rc-9e9550b4a812`) | 0.652 [0.610, 0.694] | +0.058 [+0.024, +0.092] * | -0.092 [-0.124, -0.062] * | 0.387 [0.188, 0.563] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.682 [0.640, 0.722] | +0.088 [+0.054, +0.122] * | -0.062 [-0.090, -0.034] * | 0.587 [0.419, 0.750] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.684 [0.640, 0.724] | +0.090 [+0.056, +0.124] * | -0.060 [-0.088, -0.032] * | 0.600 [0.429, 0.768] |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | +0.002 [-0.022, +0.026] |
| KVLingo − ridge (generic) | +0.032 [+0.008, +0.056] * |
| HeteroFold − ridge (generic) | +0.030 [+0.006, +0.054] * |

#### piqa — 1.7B→8B, thinking off

n=500 of 500, 500 items; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole items (seed 0); * = CI excludes 0. B − A = +0.056 [+0.022, +0.088] *

| arm | acc [95% CI] | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|
| A | 0.734 [0.694, 0.772] |  | -0.056 [-0.088, -0.022] * |  |
| B | 0.790 [0.754, 0.824] | +0.056 [+0.022, +0.088] * |  |  |
| ridge generic (`rc-9e9550b4a812`) | 0.750 [0.712, 0.788] | +0.016 [-0.016, +0.048] | -0.040 [-0.068, -0.012] * | 0.286 [-0.500, 0.737] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.780 [0.744, 0.816] | +0.046 [+0.014, +0.078] * | -0.010 [-0.034, +0.014] | 0.821 [0.400, 1.375] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.776 [0.738, 0.812] | +0.042 [+0.012, +0.072] * | -0.014 [-0.040, +0.012] | 0.750 [0.333, 1.316] |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | -0.004 [-0.026, +0.018] |
| KVLingo − ridge (generic) | +0.026 [+0.004, +0.048] * |
| HeteroFold − ridge (generic) | +0.030 [+0.008, +0.052] * |

#### arc_challenge — 1.7B→8B, thinking off

n=500 of 500, 500 items; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole items (seed 0); * = CI excludes 0. B − A = +0.170 [+0.130, +0.212] *

| arm | acc [95% CI] | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|
| A | 0.382 [0.340, 0.424] |  | -0.170 [-0.212, -0.130] * |  |
| B | 0.552 [0.508, 0.596] | +0.170 [+0.130, +0.212] * |  |  |
| ridge generic (`rc-9e9550b4a812`) | 0.394 [0.350, 0.436] | +0.012 [-0.024, +0.050] | -0.158 [-0.196, -0.120] * | 0.071 [-0.169, 0.259] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.440 [0.398, 0.484] | +0.058 [+0.018, +0.100] * | -0.112 [-0.148, -0.074] * | 0.341 [0.120, 0.537] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.478 [0.434, 0.522] | +0.096 [+0.058, +0.134] * | -0.074 [-0.110, -0.038] * | 0.565 [0.384, 0.747] |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | +0.038 [+0.004, +0.070] * |
| KVLingo − ridge (generic) | +0.084 [+0.052, +0.114] * |
| HeteroFold − ridge (generic) | +0.046 [+0.014, +0.080] * |

#### quality_d50q10 — 1.7B→8B, thinking off

n=500 of 500, 50 documents; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole documents (seed 0); * = CI excludes 0. B − A = +0.216 [+0.166, +0.268] *

| arm | acc [95% CI] | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|
| A | 0.552 [0.504, 0.600] |  | -0.216 [-0.268, -0.166] * |  |
| B | 0.768 [0.730, 0.806] | +0.216 [+0.166, +0.268] * |  |  |
| Bq | 0.424 [0.372, 0.478] | -0.128 [-0.188, -0.064] * | -0.344 [-0.404, -0.284] * |  |
| ridge generic (`rc-9e9550b4a812`) | 0.552 [0.506, 0.600] | +0.000 [-0.050, +0.050] | -0.216 [-0.266, -0.166] * | 0.000 [-0.272, 0.216] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.644 [0.600, 0.690] | +0.092 [+0.044, +0.140] * | -0.124 [-0.164, -0.084] * | 0.426 [0.235, 0.593] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.594 [0.548, 0.642] | +0.042 [+0.000, +0.084] | -0.174 [-0.222, -0.126] * | 0.194 [0.000, 0.367] |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | -0.050 [-0.084, -0.016] * |
| KVLingo − ridge (generic) | +0.042 [-0.002, +0.084] |
| HeteroFold − ridge (generic) | +0.092 [+0.048, +0.138] * |

#### contractnli_d50q10 — 1.7B→8B, thinking off

n=500 of 500, 50 documents; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole documents (seed 0); * = CI excludes 0. B − A = +0.158 [+0.108, +0.208] *

| arm | acc [95% CI] | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|
| A | 0.478 [0.426, 0.530] |  | -0.158 [-0.208, -0.108] * |  |
| B | 0.636 [0.596, 0.676] | +0.158 [+0.108, +0.208] * |  |  |
| Bq | 0.488 [0.440, 0.536] | +0.010 [-0.022, +0.042] | -0.148 [-0.192, -0.106] * |  |
| ridge generic (`rc-9e9550b4a812`) | 0.488 [0.434, 0.540] | +0.010 [-0.084, +0.106] | -0.148 [-0.222, -0.074] * | 0.063 [-0.676, 0.573] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.570 [0.532, 0.608] | +0.092 [+0.030, +0.154] * | -0.066 [-0.118, -0.016] * | 0.582 [0.233, 0.887] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.632 [0.582, 0.682] | +0.154 [+0.094, +0.214] * | -0.004 [-0.050, +0.040] | 0.975 [0.697, 1.278] |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | +0.062 [+0.010, +0.110] * |
| KVLingo − ridge (generic) | +0.144 [+0.070, +0.214] * |
| HeteroFold − ridge (generic) | +0.082 [+0.022, +0.142] * |

Confusion (rows = gold, columns = prediction) and balanced accuracy (a one-class predictor ≈ 0.33):

| arm | gold | No | Yes | Not mentioned | (none) | balanced acc [95% CI] |
|---|---|---|---|---|---|---|
| A | No | 0 | 49 | 10 | 0 | 0.330 [0.317, 0.344] |
|  | Yes | 10 | 231 | 2 | 0 |  |
|  | Not mentioned | 11 | 179 | 8 | 0 |  |
| B | No | 45 | 14 | 0 | 0 | 0.656 [0.612, 0.700] |
|  | Yes | 45 | 187 | 11 | 0 |  |
|  | Not mentioned | 51 | 61 | 86 | 0 |  |
| Bq | No | 0 | 30 | 29 | 0 | 0.345 [0.322, 0.367] |
|  | Yes | 0 | 211 | 32 | 0 |  |
|  | Not mentioned | 0 | 165 | 33 | 0 |  |
| ridge generic | No | 13 | 8 | 38 | 0 | 0.442 [0.399, 0.485] |
|  | Yes | 11 | 66 | 166 | 0 |  |
|  | Not mentioned | 5 | 28 | 165 | 0 |  |
| HeteroFold generic | No | 24 | 24 | 11 | 0 | 0.525 [0.486, 0.565] |
|  | Yes | 32 | 159 | 52 | 0 |  |
|  | Not mentioned | 11 | 85 | 102 | 0 |  |
| KVLingo generic | No | 24 | 26 | 9 | 0 | 0.570 [0.524, 0.617] |
|  | Yes | 18 | 185 | 40 | 0 |  |
|  | Not mentioned | 8 | 83 | 107 | 0 |  |

#### bamboo_paperqa_16k — 1.7B→8B, thinking off

n=84 of 84, 22 papers; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole papers (seed 0); * = CI excludes 0. B − A = +0.190 [+0.105, +0.283] *

| arm | acc [95% CI] | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|
| A | 0.679 [0.566, 0.791] |  | -0.190 [-0.283, -0.105] * |  |
| B | 0.869 [0.788, 0.942] | +0.190 [+0.105, +0.283] * |  |  |
| Bq | 0.643 [0.538, 0.744] | -0.036 [-0.134, +0.063] | -0.226 [-0.325, -0.123] * |  |
| ridge generic (`rc-9e9550b4a812`) | 0.607 [0.494, 0.716] | -0.071 [-0.182, +0.035] | -0.262 [-0.380, -0.154] * | -0.375 [-1.375, 0.167] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.786 [0.667, 0.888] | +0.107 [+0.012, +0.200] * | -0.083 [-0.190, +0.012] | 0.562 [0.077, 1.071] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.774 [0.688, 0.854] | +0.095 [+0.000, +0.191] | -0.095 [-0.183, -0.011] * | 0.500 [0.000, 0.955] |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | -0.012 [-0.072, +0.051] |
| KVLingo − ridge (generic) | +0.167 [+0.068, +0.267] * |
| HeteroFold − ridge (generic) | +0.179 [+0.077, +0.279] * |

#### longhealth_test — 1.7B→8B, thinking off

n=200 of 200, 10 patients; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole patients (seed 0); * = CI excludes 0. B − A = +0.140 [+0.080, +0.205] *

| arm | acc [95% CI] | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|
| A | 0.675 [0.620, 0.720] |  | -0.140 [-0.205, -0.080] * |  |
| B | 0.815 [0.780, 0.855] | +0.140 [+0.080, +0.205] * |  |  |
| Bq | 0.415 [0.345, 0.485] | -0.260 [-0.350, -0.170] * | -0.400 [-0.480, -0.335] * |  |
| ridge generic (`rc-9e9550b4a812`) | 0.440 [0.385, 0.485] | -0.235 [-0.275, -0.195] * | -0.375 [-0.440, -0.315] * | -1.679 [-3.211, -1.048] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.505 [0.450, 0.565] | -0.170 [-0.225, -0.115] * | -0.310 [-0.355, -0.265] * | -1.214 [-2.734, -0.606] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.540 [0.485, 0.590] | -0.135 [-0.170, -0.095] * | -0.275 [-0.325, -0.230] * | -0.964 [-2.062, -0.500] |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | +0.035 [-0.010, +0.085] |
| KVLingo − ridge (generic) | +0.100 [+0.055, +0.145] * |
| HeteroFold − ridge (generic) | +0.065 [+0.000, +0.135] |

#### longbench2_28k — 1.7B→8B, thinking off

n=97 of 97, 96 documents; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole documents (seed 0); * = CI excludes 0. B − A = +0.186 [+0.072, +0.299] *

| arm | acc [95% CI] | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|
| A | 0.258 [0.173, 0.344] |  | -0.186 [-0.299, -0.072] * |  |
| B | 0.443 [0.347, 0.541] | +0.186 [+0.072, +0.299] * |  |  |
| Bq | 0.340 [0.250, 0.438] | +0.082 [-0.031, +0.206] | -0.103 [-0.219, +0.020] |  |
| ridge generic (`rc-9e9550b4a812`) | 0.351 [0.258, 0.448] | +0.093 [-0.031, +0.216] | -0.093 [-0.204, +0.021] | 0.500 [-0.235, 1.133] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.392 [0.296, 0.490] | +0.134 [+0.020, +0.255] * | -0.052 [-0.144, +0.042] | 0.722 [0.143, 1.357] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.330 [0.237, 0.427] | +0.072 [-0.041, +0.186] | -0.113 [-0.222, +0.000] | 0.389 [-0.364, 1.000] |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | -0.062 [-0.143, +0.021] |
| KVLingo − ridge (generic) | -0.021 [-0.113, +0.073] |
| HeteroFold − ridge (generic) | +0.041 [-0.052, +0.135] |

#### 1.7B→8B, thinking off: short QA pooled (stratified by benchmark)

| map | Δ vs A [95% CI] | Δ vs B [95% CI] |
|---|---|---|
| ridge generic (`rc-9e9550b4a812`) | +0.029 [+0.009, +0.049] * (3 benches, n=1500) | -0.097 [-0.116, -0.077] * (3 benches, n=1500) |
| HeteroFold generic (`rc-aba17df13c7f`) | +0.064 [+0.043, +0.084] * (3 benches, n=1500) | -0.061 [-0.079, -0.044] * (3 benches, n=1500) |
| KVLingo generic (`rc-a11b3dc31fd7`) | +0.076 [+0.057, +0.095] * (3 benches, n=1500) | -0.049 [-0.066, -0.033] * (3 benches, n=1500) |

#### 1.7B→8B, thinking off: long QA pooled (stratified by benchmark)

| map | Δ vs A [95% CI] | Δ vs B [95% CI] |
|---|---|---|
| ridge generic (`rc-9e9550b4a812`) | -0.028 [-0.069, +0.012] (5 benches, n=1381) | -0.209 [-0.245, -0.173] * (5 benches, n=1381) |
| HeteroFold generic (`rc-aba17df13c7f`) | +0.058 [+0.027, +0.089] * (5 benches, n=1381) | -0.122 [-0.148, -0.096] * (5 benches, n=1381) |
| KVLingo generic (`rc-a11b3dc31fd7`) | +0.062 [+0.034, +0.091] * (5 benches, n=1381) | -0.118 [-0.145, -0.092] * (5 benches, n=1381) |

### 1.7B→8B: thinking on

#### zebralogic — 1.7B→8B, thinking on

n=100 (screen) of 200, 100 puzzles; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole puzzles (seed 0); * = CI excludes 0. B − A = +0.170 [+0.090, +0.250] *

| arm | acc [95% CI] | first pass @4096 | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|---|
| A | 0.630 [0.530, 0.720] | 0.370 [0.280, 0.460] |  | -0.170 [-0.250, -0.090] * |  |
| B | 0.800 [0.720, 0.870] | 0.330 [0.240, 0.420] | +0.170 [+0.090, +0.250] * |  |  |
| Bq | 0.190 [0.120, 0.270] | 0.180 [0.110, 0.260] | -0.440 [-0.560, -0.320] * | -0.610 [-0.710, -0.500] * |  |
| ridge generic (`rc-9e9550b4a812`) | 0.110 [0.050, 0.170] | 0.080 [0.030, 0.140] | -0.520 [-0.620, -0.410] * | -0.690 [-0.790, -0.580] * | -3.059 [-6.444, -1.760] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.630 [-0.720, -0.530] * | -0.800 [-0.870, -0.720] * | -3.706 [-7.778, -2.192] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.170 [0.100, 0.250] | 0.060 [0.020, 0.110] | -0.460 [-0.560, -0.360] * | -0.630 [-0.720, -0.530] * | -2.706 [-5.858, -1.519] |
| ridge task (`rc-63e2e2eb156b`) | 0.600 [0.500, 0.690] | 0.300 [0.210, 0.390] | -0.030 [-0.130, +0.070] | -0.200 [-0.290, -0.110] * | -0.176 [-1.100, 0.333] |
| HeteroFold task (`rc-b16fd2a259ca`) | pending (0/100 items) | | | | |
| KVLingo task (`rc-d20f4e599ee7`) | pending | | | | |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | +0.170 [+0.100, +0.250] * |
| KVLingo − ridge (generic) | +0.060 [-0.030, +0.160] |
| HeteroFold − ridge (generic) | -0.110 [-0.170, -0.050] * |
| ridge: task − generic | +0.490 [+0.380, +0.600] * |

Outcomes (correct / wrong / unparseable / looped / out_of_budget), first pass → after retry:

| arm | first pass | after retry | retries pending |
|---|---|---|---|
| A | 37 / 0 / 0 / 0 / 63 | 63 / 5 / 0 / 0 / 32 |  |
| B | 33 / 0 / 0 / 0 / 67 | 80 / 1 / 0 / 0 / 19 |  |
| Bq | 18 / 66 / 12 / 0 / 4 | 19 / 67 / 12 / 0 / 2 |  |
| ridge generic | 8 / 20 / 0 / 9 / 63 | 11 / 42 / 0 / 34 / 13 |  |
| HeteroFold generic | 0 / 0 / 0 / 1 / 99 | 0 / 0 / 0 / 22 / 78 |  |
| KVLingo generic | 6 / 0 / 0 / 0 / 94 | 17 / 4 / 0 / 9 / 70 |  |
| ridge task | 30 / 0 / 0 / 0 / 70 | 60 / 0 / 0 / 0 / 40 | 38 |

#### quality_d50q10_think — 1.7B→8B, thinking on

n=100 (screen) of 500, 50 documents; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole documents (seed 0); * = CI excludes 0. B − A = +0.130 [+0.040, +0.220] *

| arm | acc [95% CI] | first pass @4096 | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|---|
| A | 0.720 [0.620, 0.810] | 0.720 [0.620, 0.810] |  | -0.130 [-0.220, -0.040] * |  |
| B | 0.850 [0.770, 0.920] | 0.840 [0.760, 0.910] | +0.130 [+0.040, +0.220] * |  |  |
| Bq | 0.390 [0.290, 0.500] | 0.390 [0.290, 0.500] | -0.330 [-0.460, -0.200] * | -0.460 [-0.560, -0.350] * |  |
| ridge generic (`rc-9e9550b4a812`) | 0.500 [0.400, 0.600] | 0.500 [0.400, 0.600] | -0.220 [-0.340, -0.090] * | -0.350 [-0.460, -0.240] * | -1.692 [-6.750, -0.500] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.580 [0.490, 0.670] | 0.560 [0.470, 0.640] | -0.140 [-0.230, -0.050] * | -0.270 [-0.360, -0.180] * | -1.077 [-4.500, -0.250] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.580 [0.490, 0.670] | 0.570 [0.470, 0.660] | -0.140 [-0.240, -0.040] * | -0.270 [-0.370, -0.170] * | -1.077 [-4.333, -0.222] |
| ridge task (`rc-7ecd2efbd4df`) | pending | | | | |
| HeteroFold task (`rc-1a5c31389d37`) | pending | | | | |
| KVLingo task (`rc-15cdc8b30cb2`) | pending | | | | |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | +0.000 [-0.100, +0.100] |
| KVLingo − ridge (generic) | +0.080 [-0.020, +0.180] |
| HeteroFold − ridge (generic) | +0.080 [-0.030, +0.190] |

Outcomes (correct / wrong / unparseable / looped / out_of_budget), first pass → after retry:

| arm | first pass | after retry | retries pending |
|---|---|---|---|
| A | 72 / 28 / 0 / 0 / 0 | 72 / 28 / 0 / 0 / 0 |  |
| B | 84 / 14 / 0 / 0 / 2 | 85 / 15 / 0 / 0 / 0 |  |
| Bq | 39 / 60 / 1 / 0 / 0 | 39 / 60 / 1 / 0 / 0 |  |
| ridge generic | 50 / 49 / 0 / 1 / 0 | 50 / 49 / 0 / 1 / 0 |  |
| HeteroFold generic | 56 / 28 / 0 / 10 / 6 | 58 / 31 / 0 / 11 / 0 |  |
| KVLingo generic | 57 / 34 / 0 / 6 / 3 | 58 / 35 / 0 / 7 / 0 |  |

#### contractnli_d50q10_think — 1.7B→8B, thinking on

n=100 (screen) of 500, 50 documents; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole documents (seed 0); * = CI excludes 0. B − A = +0.180 [+0.070, +0.290] *

| arm | acc [95% CI] | first pass @4096 | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|---|
| A | 0.600 [0.510, 0.690] | 0.600 [0.510, 0.690] |  | -0.180 [-0.290, -0.070] * |  |
| B | 0.780 [0.700, 0.860] | 0.780 [0.700, 0.860] | +0.180 [+0.070, +0.290] * |  |  |
| Bq | 0.360 [0.270, 0.450] | 0.360 [0.270, 0.450] | -0.240 [-0.360, -0.120] * | -0.420 [-0.540, -0.300] * |  |
| ridge generic (`rc-9e9550b4a812`) | 0.530 [0.430, 0.630] | 0.510 [0.410, 0.610] | -0.070 [-0.190, +0.050] | -0.250 [-0.360, -0.140] * | -0.389 [-2.000, 0.222] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.620 [0.520, 0.710] | 0.610 [0.510, 0.710] | +0.020 [-0.080, +0.120] | -0.160 [-0.240, -0.080] * | 0.111 [-0.847, 0.500] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.650 [0.550, 0.740] | 0.650 [0.550, 0.740] | +0.050 [-0.080, +0.170] | -0.130 [-0.210, -0.050] * | 0.278 [-0.833, 0.720] |
| ridge task (`rc-30dcce8f7afa`) | pending | | | | |
| HeteroFold task (`rc-dcda5b9066ec`) | pending | | | | |
| KVLingo task (`rc-6c99947b58e6`) | pending | | | | |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | +0.030 [-0.060, +0.120] |
| KVLingo − ridge (generic) | +0.120 [+0.010, +0.230] * |
| HeteroFold − ridge (generic) | +0.090 [-0.020, +0.200] |

Outcomes (correct / wrong / unparseable / looped / out_of_budget), first pass → after retry:

| arm | first pass | after retry | retries pending |
|---|---|---|---|
| A | 60 / 40 / 0 / 0 / 0 | 60 / 40 / 0 / 0 / 0 |  |
| B | 78 / 22 / 0 / 0 / 0 | 78 / 22 / 0 / 0 / 0 |  |
| Bq | 36 / 64 / 0 / 0 / 0 | 36 / 64 / 0 / 0 / 0 |  |
| ridge generic | 51 / 47 / 0 / 0 / 2 | 53 / 47 / 0 / 0 / 0 |  |
| HeteroFold generic | 61 / 37 / 0 / 1 / 1 | 62 / 37 / 0 / 1 / 0 |  |
| KVLingo generic | 65 / 35 / 0 / 0 / 0 | 65 / 35 / 0 / 0 / 0 |  |

Confusion (rows = gold, columns = prediction) and balanced accuracy (a one-class predictor ≈ 0.33):

| arm | gold | A (No) | B (Yes) | C (Not mentioned) | (none) | balanced acc [95% CI] |
|---|---|---|---|---|---|---|
| A | A (No) | 12 | 2 | 0 | 0 | 0.662 [0.565, 0.751] |
|  | B (Yes) | 10 | 27 | 14 | 0 |  |
|  | C (Not mentioned) | 11 | 3 | 21 | 0 |  |
| B | A (No) | 11 | 3 | 0 | 0 | 0.769 [0.666, 0.858] |
|  | B (Yes) | 3 | 44 | 4 | 0 |  |
|  | C (Not mentioned) | 4 | 8 | 23 | 0 |  |
| Bq | A (No) | 0 | 1 | 13 | 0 | 0.322 [0.271, 0.372] |
|  | B (Yes) | 0 | 7 | 44 | 0 |  |
|  | C (Not mentioned) | 0 | 6 | 29 | 0 |  |
| ridge generic | A (No) | 6 | 4 | 4 | 0 | 0.522 [0.414, 0.641] |
|  | B (Yes) | 10 | 23 | 18 | 0 |  |
|  | C (Not mentioned) | 3 | 8 | 24 | 0 |  |
| HeteroFold generic | A (No) | 10 | 4 | 0 | 0 | 0.644 [0.527, 0.749] |
|  | B (Yes) | 7 | 30 | 13 | 1 |  |
|  | C (Not mentioned) | 4 | 9 | 22 | 0 |  |
| KVLingo generic | A (No) | 10 | 3 | 1 | 0 | 0.657 [0.535, 0.767] |
|  | B (Yes) | 8 | 35 | 8 | 0 |  |
|  | C (Not mentioned) | 5 | 10 | 20 | 0 |  |

#### bamboo_paperqa_16k_think — 1.7B→8B, thinking on

n=84 of 84, 22 papers; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole papers (seed 0); * = CI excludes 0. B − A = +0.095 [+0.024, +0.172] *

| arm | acc [95% CI] | first pass @4096 | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|---|
| A | 0.798 [0.701, 0.888] | 0.798 [0.701, 0.888] |  | -0.095 [-0.172, -0.024] * |  |
| B | 0.893 [0.815, 0.957] | 0.893 [0.815, 0.957] | +0.095 [+0.024, +0.172] * |  |  |
| Bq | 0.643 [0.553, 0.726] | 0.643 [0.553, 0.726] | -0.155 [-0.256, -0.049] * | -0.250 [-0.349, -0.143] * |  |
| ridge generic (`rc-9e9550b4a812`) | 0.583 [0.483, 0.680] | 0.583 [0.483, 0.680] | -0.214 [-0.314, -0.116] * | -0.310 [-0.393, -0.225] * | -2.250 [-10.000, -0.733] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.833 [0.744, 0.912] | 0.810 [0.723, 0.888] | +0.036 [-0.037, +0.115] | -0.060 [-0.119, +0.000] | 0.375 [-0.833, 1.000] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.845 [0.759, 0.920] | 0.845 [0.759, 0.920] | +0.048 [-0.012, +0.115] | -0.048 [-0.099, +0.000] | 0.500 [-0.200, 1.000] |
| ridge task (`rc-c5389a57593d`) | pending | | | | |
| HeteroFold task (`rc-559663c46e98`) | pending | | | | |
| KVLingo task (`rc-743302a6dd78`) | pending | | | | |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | +0.012 [-0.038, +0.064] |
| KVLingo − ridge (generic) | +0.262 [+0.170, +0.355] * |
| HeteroFold − ridge (generic) | +0.250 [+0.165, +0.342] * |

Outcomes (correct / wrong / unparseable / looped / out_of_budget), first pass → after retry:

| arm | first pass | after retry | retries pending |
|---|---|---|---|
| A | 67 / 17 / 0 / 0 / 0 | 67 / 17 / 0 / 0 / 0 |  |
| B | 75 / 8 / 0 / 0 / 1 | 75 / 9 / 0 / 0 / 0 |  |
| Bq | 54 / 29 / 0 / 0 / 1 | 54 / 30 / 0 / 0 / 0 |  |
| ridge generic | 49 / 34 / 0 / 0 / 1 | 49 / 35 / 0 / 0 / 0 |  |
| HeteroFold generic | 68 / 13 / 0 / 1 / 2 | 70 / 13 / 0 / 1 / 0 |  |
| KVLingo generic | 71 / 13 / 0 / 0 / 0 | 71 / 13 / 0 / 0 / 0 |  |

#### longhealth_test_think — 1.7B→8B, thinking on

n=100 (screen) of 200, 10 patients; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole patients (seed 0); * = CI excludes 0. B − A = +0.110 [+0.020, +0.190] *

| arm | acc [95% CI] | first pass @4096 | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|---|
| A | 0.740 [0.650, 0.820] | 0.720 [0.620, 0.800] |  | -0.110 [-0.190, -0.020] * |  |
| B | 0.850 [0.750, 0.930] | 0.840 [0.750, 0.910] | +0.110 [+0.020, +0.190] * |  |  |
| Bq | 0.420 [0.310, 0.520] | 0.410 [0.290, 0.520] | -0.320 [-0.420, -0.230] * | -0.430 [-0.540, -0.310] * |  |
| ridge generic (`rc-9e9550b4a812`) | 0.410 [0.290, 0.520] | 0.410 [0.290, 0.520] | -0.330 [-0.470, -0.210] * | -0.440 [-0.570, -0.300] * | -3.000 [-13.333, -1.238] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.550 [0.460, 0.650] | 0.530 [0.450, 0.630] | -0.190 [-0.260, -0.120] * | -0.300 [-0.390, -0.190] * | -1.727 [-7.333, -0.750] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.560 [0.440, 0.680] | 0.500 [0.360, 0.630] | -0.180 [-0.270, -0.090] * | -0.290 [-0.390, -0.190] * | -1.636 [-8.000, -0.588] |
| ridge task (`rc-395c0314105e`) | pending | | | | |
| HeteroFold task (`rc-e2d3dba04801`) | pending | | | | |
| KVLingo task (`rc-6a531035888f`) | pending | | | | |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | +0.010 [-0.140, +0.150] |
| KVLingo − ridge (generic) | +0.150 [+0.040, +0.260] * |
| HeteroFold − ridge (generic) | +0.140 [+0.010, +0.320] * |

Outcomes (correct / wrong / unparseable / looped / out_of_budget), first pass → after retry:

| arm | first pass | after retry | retries pending |
|---|---|---|---|
| A | 72 / 21 / 0 / 0 / 7 | 74 / 26 / 0 / 0 / 0 |  |
| B | 84 / 12 / 0 / 0 / 4 | 85 / 13 / 0 / 1 / 1 |  |
| Bq | 41 / 57 / 0 / 0 / 2 | 42 / 58 / 0 / 0 / 0 |  |
| ridge generic | 41 / 55 / 1 / 1 / 2 | 41 / 57 / 1 / 1 / 0 |  |
| HeteroFold generic | 53 / 23 / 0 / 14 / 10 | 55 / 29 / 0 / 15 / 1 |  |
| KVLingo generic | 50 / 31 / 0 / 4 / 15 | 56 / 37 / 0 / 6 / 1 |  |

#### longbench2_28k_think — 1.7B→8B, thinking on

n=97 of 97, 96 documents; paired on identical questions; 95% CIs: 10,000 bootstrap resamples of whole documents (seed 0); * = CI excludes 0. B − A = +0.247 [+0.144, +0.354] *

| arm | acc [95% CI] | first pass @4096 | Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |
|---|---|---|---|---|---|
| A | 0.206 [0.125, 0.292] | 0.186 [0.112, 0.268] |  | -0.247 [-0.354, -0.144] * |  |
| B | 0.454 [0.357, 0.552] | 0.423 [0.327, 0.521] | +0.247 [+0.144, +0.354] * |  |  |
| Bq | 0.258 [0.173, 0.347] | 0.258 [0.173, 0.347] | +0.052 [-0.062, +0.165] | -0.196 [-0.320, -0.072] * |  |
| ridge generic (`rc-9e9550b4a812`) | 0.340 [0.250, 0.434] | 0.330 [0.240, 0.423] | +0.134 [+0.021, +0.247] * | -0.113 [-0.237, +0.010] | 0.542 [0.105, 1.053] |
| HeteroFold generic (`rc-aba17df13c7f`) | 0.330 [0.237, 0.423] | 0.320 [0.227, 0.412] | +0.124 [+0.021, +0.229] * | -0.124 [-0.240, -0.010] * | 0.500 [0.091, 0.950] |
| KVLingo generic (`rc-a11b3dc31fd7`) | 0.299 [0.208, 0.392] | 0.278 [0.194, 0.371] | +0.093 [-0.010, +0.198] | -0.155 [-0.253, -0.052] * | 0.375 [-0.071, 0.739] |
| ridge task (`rc-9da9e523fd0e`) | pending | | | | |
| HeteroFold task (`rc-9223571d468d`) | pending | | | | |
| KVLingo task (`rc-2b7995768d0c`) | pending | | | | |

| paired contrast | Δ acc [95% CI] |
|---|---|
| KVLingo − HeteroFold (generic) | -0.031 [-0.134, +0.073] |
| KVLingo − ridge (generic) | -0.041 [-0.135, +0.052] |
| HeteroFold − ridge (generic) | -0.010 [-0.121, +0.102] |

Outcomes (correct / wrong / unparseable / looped / out_of_budget), first pass → after retry:

| arm | first pass | after retry | retries pending |
|---|---|---|---|
| A | 18 / 71 / 0 / 1 / 7 | 20 / 75 / 0 / 2 / 0 |  |
| B | 41 / 50 / 0 / 1 / 5 | 44 / 52 / 0 / 1 / 0 |  |
| Bq | 25 / 68 / 0 / 0 / 4 | 25 / 71 / 0 / 0 / 1 |  |
| ridge generic | 32 / 62 / 0 / 1 / 2 | 33 / 63 / 0 / 1 / 0 |  |
| HeteroFold generic | 31 / 47 / 0 / 13 / 6 | 32 / 49 / 0 / 16 / 0 |  |
| KVLingo generic | 27 / 59 / 0 / 7 / 4 | 29 / 60 / 0 / 8 / 0 |  |

### 1.7B→8B: training cards

| map | slug | run hash | stage-1 docs / rows | stage-2 seen (stop) | selected step (docs/items) | stop step | KL step 0 → selected | wall | fit device |
|---|---|---|---|---|---|---|---|---|---|
| ridge generic | ridge · fineweb n200+32 L32768 s16 scan160000 pool:rows250k-2250k · lambda0.01 k1,2,4 | `9e9550b4a812` | 200 / 409600 | — | none (closed form) | — | — → — | 11 min | cuda:0 (NVIDIA H200) |
| ridge task:zebralogic | ridge · task:zebralogic n465+52val natural<=L32768 s1 cap6553600tok · lambda0.01 k1,2,4 | `63e2e2eb156b` | 465 / 0 | — | none (closed form) | — | — → — | 11 min | cuda:0 (NVIDIA H200) |
| ridge task:quality | ridge · task:quality n209+6val natural<=L32768 s1 cap6553600tok · lambda0.01 k1,2,4 | `7ecd2efbd4df` | 209 / 0 | — | none (closed form) | — | — → — | 7 min | cuda:0 (NVIDIA H200) |
| ridge task:contractnli (`rc-30dcce8f7afa`) | pending (run config not registered) | | | | | | | | |
| ridge task:longhealth (`rc-395c0314105e`) | pending (run config not registered) | | | | | | | | |
| ridge task:bamboo (`rc-c5389a57593d`) | pending (run config not registered) | | | | | | | | |
| ridge task:longbench2 (`rc-9da9e523fd0e`) | pending (run config not registered) | | | | | | | | |
| HeteroFold generic | heterofold · fineweb n200+32 L32768 s16 scan160000 pool:rows250k-2250k · calib n1280+100 L1024 ep1 rank16 tail64 warmup0.05 docs:overlap-base · stop:early(p4,every40,cont128) · seed0 | `aba17df13c7f` | 200 / 409600 | 280 | 120 (120) | 280 | 0.2828 → 0.1792 | 24 min | cuda:0 (NVIDIA H200) |
| HeteroFold task:zebralogic | heterofold · task:zebralogic n465+52val natural<=L32768 s1 cap6553600tok · calib traces n465+52val T1024 views1280 rank16 warmup0.05 · stop:early(p4,every40,val-trace-kl1024) · seed0 | `b16fd2a259ca` | 465 / 0 | 760 | 600 (600) | 760 | 0.0308 → 0.0237 | 27 min | cuda:0 (NVIDIA H200) |
| HeteroFold task:quality | heterofold · task:quality n209+6val natural<=L32768 s1 cap6553600tok · calib traces n1280+99val T1024 views1280 rank16 warmup0.05 · stop:early(p4,every40,val-trace-kl1024) · seed0 | `1a5c31389d37` | 209 / 0 | — | — | — | — → — | — | pending (no fit record for this pair) |
| HeteroFold task:contractnli (`rc-dcda5b9066ec`) | pending (run config not registered) | | | | | | | | |
| HeteroFold task:longhealth (`rc-e2d3dba04801`) | pending (run config not registered) | | | | | | | | |
| HeteroFold task:bamboo (`rc-559663c46e98`) | pending (run config not registered) | | | | | | | | |
| HeteroFold task:longbench2 (`rc-9223571d468d`) | pending (run config not registered) | | | | | | | | |
| KVLingo generic | kvlingo · fineweb n200+32 L32768 s16 scan160000 pool:rows250k-2250k · base nu2 uncentered · distill n1280+100 L1024 steps160 (1.0 passes/doc) rank16 cont128 loss:kl1 lr:constant docs:overlap-base · stop:early(p4,every5) · seed0 | `a11b3dc31fd7` | 200 / 409600 | 1280 | 160 (1280) | 160 | 0.3601 → 0.1281 | 14 min | cuda:0 (NVIDIA H200) |
| KVLingo task:zebralogic | kvlingo · task:zebralogic n465+52val natural<=L32768 s1 cap6553600tok · base nu2 uncentered · distill traces n465+52val T1024 steps160x8 (2.75 passes/item) rank16 loss:kl1 lr:constant · stop:early(p4,every5,val-trace-kl) · seed0 | `d20f4e599ee7` | 465 / 0 | — | — | — | — → — | — | pending (no fit record for this pair) |
| KVLingo task:quality | kvlingo · task:quality n209+6val natural<=L32768 s1 cap6553600tok · base nu2 uncentered · distill traces n1280+99val T1024 steps160x8 (1.00 passes/item) rank16 loss:kl1 lr:constant · stop:early(p4,every5,val-trace-kl) · seed0 | `15cdc8b30cb2` | 209 / 0 | — | — | — | — → — | — | pending (no fit record for this pair) |
| KVLingo task:contractnli (`rc-6c99947b58e6`) | pending (run config not registered) | | | | | | | | |
| KVLingo task:longhealth (`rc-6a531035888f`) | pending (run config not registered) | | | | | | | | |
| KVLingo task:bamboo (`rc-743302a6dd78`) | pending (run config not registered) | | | | | | | | |
| KVLingo task:longbench2 (`rc-2b7995768d0c`) | pending (run config not registered) | | | | | | | | |

Task maps: training / val items, passes per item (from the mapper metadata where recorded); tiny-data flags per sweep §3.2.

| map | benchmark | recorded | tiny data |
|---|---|---|---|
| ridge task:zebralogic | zebralogic | — |  |
| ridge task:quality | quality | — |  |
| HeteroFold task:zebralogic | zebralogic | calib_passes_per_item_cap=2.753, calib_train_items=465, calib_val_items=52 |  |
| HeteroFold task:quality | quality | — |  |
| KVLingo task:zebralogic | zebralogic | — |  |
| KVLingo task:quality | quality | — |  |

