# Generic-map screen, 1.7B→8B (all 1013 evals at reduced n)

Screen: thinking off first 50 (short) / 500 (long QA, capped at the eval size), thinking on first 50 (4,096 + out-of-budget retry 8,192), generation first 50 items of each eval's canonical order (a prefix of the 1013 runs). New cfgs (/workspace/lambda_OT/kvt_dc_h200): `kvlingo_pre1k_sup1k` = `rc-ba298e701117`, `kvlingo_pre8k_sup1k` = `rc-9381ac006ded`, `kvlingo_mix3to1_sup1k` = `rc-abede1666fe0`, `kvlingo_amR_nat_natural4k` = `rc-3ba4e6d11ff0`. Natives / old generic `rc-a11b3dc31fd7` / task KVLingo maps: /workspace/lambda_OT/kvt. 95% CIs: 10,000 bootstrap resamples of whole documents (seed 0).

## Summary: accuracy per benchmark (n = screen size (clusters); † = partial, own n; "too few documents" = fewer than 10 bootstrap clusters behind the number, CIs unreliable)

| benchmark | n | 1.7B | 8B | old generic | task KVLingo | pre1k_sup1k | pre8k_sup1k | mix3to1_sup1k | amR_nat_natural4k |
|---|---|---|---|---|---|---|---|---|---|
| **short context · reasoning off** | | | | | | | | | |
| hellaswag | 50 (50 items) | 0.500 | 0.680 | 0.620 | — | 0.600 | 0.600 | 0.600 | 0.620 |
| piqa | 50 (50 items) | 0.700 | 0.840 | 0.780 | — | 0.780 | 0.800 | 0.800 | 0.780 |
| arc_challenge | 50 (50 items) | 0.280 | 0.580 | 0.360 | — | 0.380 | 0.340 | 0.340 | 0.420 |
| **short context · reasoning on** | | | | | | | | | |
| zebralogic | 50 (50 puzzles) | 0.580 | 0.800 | 0.160 | 0.820 | 0.360 | 0.180 | 0.260 | 0.360 |
| **long context · reasoning off** | | | | | | | | | |
| quality_d50q10 | 500 (50 documents) | 0.552 | 0.768 | 0.594 | — | 0.614 | 0.596 | 0.622 | 0.586 |
| contractnli_d50q10 | 500 (50 documents) | 0.478 | 0.636 | 0.632 | — | 0.648 | 0.630 | 0.654 | 0.658 |
| bamboo_paperqa_16k | 84 (22 papers) | 0.679 | 0.869 | 0.774 | — | 0.786 | 0.810 | 0.798 | 0.774 |
| longhealth_test | 200 (10 patients) | 0.675 | 0.815 | 0.540 | — | 0.595 | 0.635 | 0.610 | 0.550 |
| longbench2_28k | 97 (96 documents) | 0.258 | 0.443 | 0.330 | — | 0.420 †50 | 0.392 | 0.433 | 0.433 |
| **long context · reasoning on** | | | | | | | | | |
| quality_d50q10_think | 50 (50 documents) | 0.740 | 0.860 | 0.580 | 0.700 | 0.600 | 0.700 | 0.600 | 0.580 |
| contractnli_d50q10_think | 50 (50 documents) | 0.600 | 0.700 | 0.640 | 0.660 | 0.720 | 0.660 | 0.680 | 0.620 |
| bamboo_paperqa_16k_think | 50 (22 papers) | 0.760 | 0.840 | 0.780 | 0.840 | 0.820 | 0.780 | 0.800 | 0.780 |
| longhealth_test_think | 50 (10 patients) | 0.660 | 0.780 | 0.620 | 0.740 | 0.560 | 0.540 | 0.560 | 0.560 |
| longbench2_28k_think | 50 (50 documents) | 0.180 | 0.440 | 0.360 | 0.260 | 0.380 | 0.300 | 0.260 | 0.380 |
| **generation · reasoning off** | | | | | | | | | |
| deveval | 50 (9 repos: too few documents) | 0.320 (9 docs: too few documents) | 0.360 (9 docs: too few documents) | 0.240 (9 docs: too few documents) | 0.240 (9 docs: too few documents) | pending | pending | pending | pending |
| qmsum | 50 (26 meetings) | 0.346 | 0.450 | 0.282 | 0.366 | pending | pending | pending | pending |

## Supergroups: complete benchmarks only (stratified bootstrap; gap closed = Σ(map − A) / Σ(B − A) of the per-benchmark means)

| supergroup | arm | benchmarks | macro acc | macro Δ vs A [95% CI] | gap closed [95% CI] | W / T / L vs A |
|---|---|---|---|---|---|---|
| short context · reasoning off | old generic | 3/3 | 0.587 | +0.093 [+0.027, +0.160] * | 0.452 [0.179, 0.680] | 1 / 2 / 0 |
| short context · reasoning off | pre1k_sup1k | 3/3 | 0.587 | +0.093 [+0.027, +0.167] * | 0.452 [0.143, 0.700] | 1 / 2 / 0 |
| short context · reasoning off | pre8k_sup1k | 3/3 | 0.580 | +0.087 [+0.020, +0.153] * | 0.419 [0.111, 0.676] | 1 / 2 / 0 |
| short context · reasoning off | mix3to1_sup1k | 3/3 | 0.580 | +0.087 [+0.020, +0.153] * | 0.419 [0.129, 0.645] | 1 / 2 / 0 |
| short context · reasoning off | amR_nat_natural4k | 3/3 | 0.607 | +0.113 [+0.053, +0.180] * | 0.548 [0.308, 0.786] | 2 / 1 / 0 |
| short context · reasoning on | old generic | 1/1 | 0.160 | -0.420 [-0.580, -0.260] * | -1.909 [-5.200, -0.812] | 0 / 0 / 1 |
| short context · reasoning on | task KVLingo | 1/1 | 0.820 | +0.240 [+0.120, +0.360] * | 1.091 [0.692, 2.000] | 1 / 0 / 0 |
| short context · reasoning on | pre1k_sup1k | 1/1 | 0.360 | -0.220 [-0.380, -0.060] * | -1.000 [-3.333, -0.167] | 0 / 0 / 1 |
| short context · reasoning on | pre8k_sup1k | 1/1 | 0.180 | -0.400 [-0.560, -0.240] * | -1.818 [-5.000, -0.765] | 0 / 0 / 1 |
| short context · reasoning on | mix3to1_sup1k | 1/1 | 0.260 | -0.320 [-0.480, -0.160] * | -1.455 [-4.167, -0.550] | 0 / 0 / 1 |
| short context · reasoning on | amR_nat_natural4k | 1/1 | 0.360 | -0.220 [-0.380, -0.060] * | -1.000 [-3.400, -0.167] | 0 / 0 / 1 |
| long context · reasoning off | old generic | 5/5 | 0.574 | +0.046 [+0.013, +0.080] * | 0.257 [0.078, 0.417] | 1 / 3 / 1 |
| long context · reasoning off | pre1k_sup1k | 4/5 | 0.661 | +0.065 [+0.034, +0.097] * | 0.368 [0.210, 0.522] | 3 / 0 / 1 |
| long context · reasoning off | pre8k_sup1k | 5/5 | 0.612 | +0.084 [+0.049, +0.119] * | 0.473 [0.309, 0.628] | 3 / 2 / 0 |
| long context · reasoning off | mix3to1_sup1k | 5/5 | 0.623 | +0.095 [+0.063, +0.129] * | 0.534 [0.384, 0.687] | 4 / 0 / 1 |
| long context · reasoning off | amR_nat_natural4k | 5/5 | 0.600 | +0.072 [+0.036, +0.108] * | 0.404 [0.220, 0.573] | 2 / 2 / 1 |
| long context · reasoning on | old generic | 5/5 | 0.596 | +0.008 [-0.056, +0.072] | 0.059 [-0.565, 0.443] | 1 / 4 / 0 |
| long context · reasoning on | task KVLingo | 5/5 | 0.640 | +0.052 [-0.011, +0.116] | 0.382 [-0.101, 0.760] | 0 / 5 / 0 |
| long context · reasoning on | pre1k_sup1k | 5/5 | 0.616 | +0.028 [-0.036, +0.095] | 0.206 [-0.360, 0.590] | 1 / 4 / 0 |
| long context · reasoning on | pre8k_sup1k | 5/5 | 0.596 | +0.008 [-0.056, +0.076] | 0.059 [-0.576, 0.470] | 0 / 5 / 0 |
| long context · reasoning on | mix3to1_sup1k | 5/5 | 0.580 | -0.008 [-0.072, +0.056] | -0.059 [-0.761, 0.333] | 0 / 5 / 0 |
| long context · reasoning on | amR_nat_natural4k | 5/5 | 0.584 | -0.004 [-0.072, +0.065] | -0.029 [-0.748, 0.392] | 1 / 4 / 0 |
| generation · reasoning off | old generic | 2/2 | 0.261 | -0.072 [-0.119, -0.005] * | -1.004 [-2.777, -0.079] | 0 / 1 / 1 |
| generation · reasoning off | task KVLingo | 2/2 | 0.303 | -0.030 [-0.077, +0.023] | -0.420 [-1.909, 0.277] | 0 / 2 / 0 |
| generation · reasoning off | pre1k_sup1k | 0/2 | pending | | | |
| generation · reasoning off | pre8k_sup1k | 0/2 | pending | | | |
| generation · reasoning off | mix3to1_sup1k | 0/2 | pending | | | |
| generation · reasoning off | amR_nat_natural4k | 0/2 | pending | | | |

## short context · reasoning off

### hellaswag (off; first 50 items)

screen n=50, 50 items; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task |
|---|---|---|---|---|---|---|
| 1.7B (A) | 50 (50 items) | 0.500 [0.360, 0.640] |  | -0.180 [-0.320, -0.040] * | -0.120 [-0.240, +0.000] | — |
| 8B (B) | 50 (50 items) | 0.680 [0.540, 0.800] | +0.180 [+0.040, +0.320] * |  | +0.060 [-0.020, +0.140] | — |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 50 (50 items) | 0.620 [0.480, 0.760] | +0.120 [+0.000, +0.240] | -0.060 [-0.140, +0.020] |  | — |
| pre1k_sup1k (`rc-ba298e701117`) | 50 (50 items) | 0.600 [0.460, 0.740] | +0.100 [-0.020, +0.220] | -0.080 [-0.160, -0.020] * | -0.020 [-0.060, +0.000] | — |
| pre8k_sup1k (`rc-9381ac006ded`) | 50 (50 items) | 0.600 [0.460, 0.740] | +0.100 [-0.020, +0.220] | -0.080 [-0.160, -0.020] * | -0.020 [-0.060, +0.000] | — |
| mix3to1_sup1k (`rc-abede1666fe0`) | 50 (50 items) | 0.600 [0.460, 0.740] | +0.100 [-0.020, +0.220] | -0.080 [-0.160, -0.020] * | -0.020 [-0.060, +0.000] | — |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 50 (50 items) | 0.620 [0.480, 0.760] | +0.120 [+0.000, +0.240] | -0.060 [-0.140, +0.000] | +0.000 [-0.060, +0.060] | — |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

### piqa (off; first 50 items)

screen n=50, 50 items; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task |
|---|---|---|---|---|---|---|
| 1.7B (A) | 50 (50 items) | 0.700 [0.560, 0.820] |  | -0.140 [-0.240, -0.060] * | -0.080 [-0.160, -0.020] * | — |
| 8B (B) | 50 (50 items) | 0.840 [0.740, 0.940] | +0.140 [+0.060, +0.240] * |  | +0.060 [+0.000, +0.140] | — |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 50 (50 items) | 0.780 [0.660, 0.880] | +0.080 [+0.020, +0.160] * | -0.060 [-0.140, +0.000] |  | — |
| pre1k_sup1k (`rc-ba298e701117`) | 50 (50 items) | 0.780 [0.660, 0.880] | +0.080 [+0.020, +0.160] * | -0.060 [-0.140, +0.000] | +0.000 [+0.000, +0.000] | — |
| pre8k_sup1k (`rc-9381ac006ded`) | 50 (50 items) | 0.800 [0.680, 0.900] | +0.100 [+0.020, +0.180] * | -0.040 [-0.100, +0.000] | +0.020 [+0.000, +0.060] | — |
| mix3to1_sup1k (`rc-abede1666fe0`) | 50 (50 items) | 0.800 [0.680, 0.900] | +0.100 [+0.020, +0.180] * | -0.040 [-0.100, +0.000] | +0.020 [+0.000, +0.060] | — |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 50 (50 items) | 0.780 [0.660, 0.880] | +0.080 [+0.020, +0.160] * | -0.060 [-0.140, +0.000] | +0.000 [+0.000, +0.000] | — |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

### arc_challenge (off; first 50 items)

screen n=50, 50 items; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task |
|---|---|---|---|---|---|---|
| 1.7B (A) | 50 (50 items) | 0.280 [0.160, 0.400] |  | -0.300 [-0.440, -0.160] * | -0.080 [-0.220, +0.060] | — |
| 8B (B) | 50 (50 items) | 0.580 [0.440, 0.720] | +0.300 [+0.160, +0.440] * |  | +0.220 [+0.100, +0.340] * | — |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 50 (50 items) | 0.360 [0.220, 0.500] | +0.080 [-0.060, +0.220] | -0.220 [-0.340, -0.100] * |  | — |
| pre1k_sup1k (`rc-ba298e701117`) | 50 (50 items) | 0.380 [0.260, 0.520] | +0.100 [-0.060, +0.260] | -0.200 [-0.340, -0.060] * | +0.020 [-0.060, +0.100] | — |
| pre8k_sup1k (`rc-9381ac006ded`) | 50 (50 items) | 0.340 [0.220, 0.480] | +0.060 [-0.100, +0.200] | -0.240 [-0.400, -0.080] * | -0.020 [-0.120, +0.080] | — |
| mix3to1_sup1k (`rc-abede1666fe0`) | 50 (50 items) | 0.340 [0.220, 0.480] | +0.060 [-0.080, +0.200] | -0.240 [-0.380, -0.120] * | -0.020 [-0.100, +0.060] | — |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 50 (50 items) | 0.420 [0.280, 0.560] | +0.140 [+0.020, +0.260] * | -0.160 [-0.300, -0.020] * | +0.060 [-0.060, +0.180] | — |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

## short context · reasoning on

### zebralogic (on; first 50 items)

screen n=50, 50 puzzles; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task | looped / out of budget |
|---|---|---|---|---|---|---|---|
| 1.7B (A) | 50 (50 puzzles) | 0.580 [0.440, 0.720] |  | -0.220 [-0.360, -0.100] * | +0.420 [+0.260, +0.580] * | -0.240 [-0.360, -0.120] * | 0 / 19 |
| 8B (B) | 50 (50 puzzles) | 0.800 [0.680, 0.900] | +0.220 [+0.100, +0.360] * |  | +0.640 [+0.500, +0.760] * | -0.020 [-0.120, +0.080] | 0 / 9 |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 50 (50 puzzles) | 0.160 [0.060, 0.260] | -0.420 [-0.580, -0.260] * | -0.640 [-0.760, -0.500] * |  | -0.660 [-0.780, -0.520] * | 4 / 38 |
| task KVLingo (1013) (`rc-d20f4e599ee7`) | 50 (50 puzzles) | 0.820 [0.720, 0.920] | +0.240 [+0.120, +0.360] * | +0.020 [-0.080, +0.120] | +0.660 [+0.520, +0.780] * |  | 0 / 8 |
| pre1k_sup1k (`rc-ba298e701117`) | 50 (50 puzzles) | 0.360 [0.240, 0.500] | -0.220 [-0.380, -0.060] * | -0.440 [-0.580, -0.300] * | +0.200 [+0.080, +0.320] * | -0.460 [-0.620, -0.320] * | 5 / 27 |
| pre8k_sup1k (`rc-9381ac006ded`) | 50 (50 puzzles) | 0.180 [0.080, 0.300] | -0.400 [-0.560, -0.240] * | -0.620 [-0.760, -0.480] * | +0.020 [-0.080, +0.120] | -0.640 [-0.760, -0.500] * | 4 / 36 |
| mix3to1_sup1k (`rc-abede1666fe0`) | 50 (50 puzzles) | 0.260 [0.140, 0.380] | -0.320 [-0.480, -0.160] * | -0.540 [-0.680, -0.400] * | +0.100 [-0.040, +0.240] | -0.560 [-0.700, -0.420] * | 5 / 32 |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 50 (50 puzzles) | 0.360 [0.240, 0.500] | -0.220 [-0.380, -0.060] * | -0.440 [-0.580, -0.300] * | +0.200 [+0.040, +0.360] * | -0.460 [-0.600, -0.320] * | 1 / 30 |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

## long context · reasoning off

### quality_d50q10 (off; first 500 items)

screen n=500, 50 documents; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task |
|---|---|---|---|---|---|---|
| 1.7B (A) | 500 (50 documents) | 0.552 [0.504, 0.600] |  | -0.216 [-0.268, -0.166] * | -0.042 [-0.084, +0.000] | — |
| 8B (B) | 500 (50 documents) | 0.768 [0.730, 0.806] | +0.216 [+0.166, +0.268] * |  | +0.174 [+0.126, +0.222] * | — |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 500 (50 documents) | 0.594 [0.548, 0.642] | +0.042 [+0.000, +0.084] | -0.174 [-0.222, -0.126] * |  | — |
| pre1k_sup1k (`rc-ba298e701117`) | 500 (50 documents) | 0.614 [0.572, 0.656] | +0.062 [+0.018, +0.104] * | -0.154 [-0.196, -0.114] * | +0.020 [-0.006, +0.048] | — |
| pre8k_sup1k (`rc-9381ac006ded`) | 500 (50 documents) | 0.596 [0.546, 0.644] | +0.044 [-0.002, +0.090] | -0.172 [-0.218, -0.126] * | +0.002 [-0.024, +0.030] | — |
| mix3to1_sup1k (`rc-abede1666fe0`) | 500 (50 documents) | 0.622 [0.578, 0.666] | +0.070 [+0.026, +0.114] * | -0.146 [-0.190, -0.104] * | +0.028 [+0.004, +0.052] * | — |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 500 (50 documents) | 0.586 [0.538, 0.636] | +0.034 [-0.012, +0.078] | -0.182 [-0.226, -0.138] * | -0.008 [-0.044, +0.028] | — |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

### contractnli_d50q10 (off; first 500 items)

screen n=500, 50 documents; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task |
|---|---|---|---|---|---|---|
| 1.7B (A) | 500 (50 documents) | 0.478 [0.426, 0.530] |  | -0.158 [-0.208, -0.108] * | -0.154 [-0.214, -0.094] * | — |
| 8B (B) | 500 (50 documents) | 0.636 [0.596, 0.676] | +0.158 [+0.108, +0.208] * |  | +0.004 [-0.040, +0.050] | — |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 500 (50 documents) | 0.632 [0.582, 0.682] | +0.154 [+0.094, +0.214] * | -0.004 [-0.050, +0.040] |  | — |
| pre1k_sup1k (`rc-ba298e701117`) | 500 (50 documents) | 0.648 [0.600, 0.696] | +0.170 [+0.110, +0.228] * | +0.012 [-0.030, +0.054] | +0.016 [-0.008, +0.042] | — |
| pre8k_sup1k (`rc-9381ac006ded`) | 500 (50 documents) | 0.630 [0.588, 0.672] | +0.152 [+0.096, +0.208] * | -0.006 [-0.044, +0.030] | -0.002 [-0.028, +0.024] | — |
| mix3to1_sup1k (`rc-abede1666fe0`) | 500 (50 documents) | 0.654 [0.618, 0.690] | +0.176 [+0.122, +0.228] * | +0.018 [-0.018, +0.054] | +0.022 [-0.010, +0.056] | — |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 500 (50 documents) | 0.658 [0.612, 0.700] | +0.180 [+0.122, +0.240] * | +0.022 [-0.020, +0.064] | +0.026 [-0.018, +0.068] | — |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

### bamboo_paperqa_16k (off; first 84 items)

screen n=84, 22 papers; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task |
|---|---|---|---|---|---|---|
| 1.7B (A) | 84 (22 papers) | 0.679 [0.566, 0.791] |  | -0.190 [-0.283, -0.105] * | -0.095 [-0.191, +0.000] | — |
| 8B (B) | 84 (22 papers) | 0.869 [0.788, 0.942] | +0.190 [+0.105, +0.283] * |  | +0.095 [+0.011, +0.183] * | — |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 84 (22 papers) | 0.774 [0.688, 0.854] | +0.095 [+0.000, +0.191] | -0.095 [-0.183, -0.011] * |  | — |
| pre1k_sup1k (`rc-ba298e701117`) | 84 (22 papers) | 0.786 [0.699, 0.867] | +0.107 [+0.013, +0.205] * | -0.083 [-0.171, +0.000] | +0.012 [+0.000, +0.039] | — |
| pre8k_sup1k (`rc-9381ac006ded`) | 84 (22 papers) | 0.810 [0.721, 0.889] | +0.131 [+0.050, +0.214] * | -0.060 [-0.133, +0.011] | +0.036 [-0.012, +0.087] | — |
| mix3to1_sup1k (`rc-abede1666fe0`) | 84 (22 papers) | 0.798 [0.705, 0.882] | +0.119 [+0.038, +0.202] * | -0.071 [-0.156, +0.000] | +0.024 [-0.023, +0.072] | — |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 84 (22 papers) | 0.774 [0.670, 0.862] | +0.095 [-0.011, +0.202] | -0.095 [-0.200, +0.000] | +0.000 [-0.048, +0.048] | — |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

### longhealth_test (off; first 200 items)

screen n=200, 10 patients; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task |
|---|---|---|---|---|---|---|
| 1.7B (A) | 200 (10 patients) | 0.675 [0.620, 0.720] |  | -0.140 [-0.205, -0.080] * | +0.135 [+0.095, +0.170] * | — |
| 8B (B) | 200 (10 patients) | 0.815 [0.780, 0.855] | +0.140 [+0.080, +0.205] * |  | +0.275 [+0.230, +0.325] * | — |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 200 (10 patients) | 0.540 [0.485, 0.590] | -0.135 [-0.170, -0.095] * | -0.275 [-0.325, -0.230] * |  | — |
| pre1k_sup1k (`rc-ba298e701117`) | 200 (10 patients) | 0.595 [0.535, 0.655] | -0.080 [-0.125, -0.035] * | -0.220 [-0.275, -0.175] * | +0.055 [+0.015, +0.090] * | — |
| pre8k_sup1k (`rc-9381ac006ded`) | 200 (10 patients) | 0.635 [0.560, 0.710] | -0.040 [-0.090, +0.015] | -0.180 [-0.245, -0.120] * | +0.095 [+0.050, +0.135] * | — |
| mix3to1_sup1k (`rc-abede1666fe0`) | 200 (10 patients) | 0.610 [0.560, 0.660] | -0.065 [-0.100, -0.030] * | -0.205 [-0.265, -0.150] * | +0.070 [+0.030, +0.110] * | — |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 200 (10 patients) | 0.550 [0.500, 0.600] | -0.125 [-0.170, -0.080] * | -0.265 [-0.325, -0.205] * | +0.010 [-0.030, +0.045] | — |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

### longbench2_28k (off; first 97 items)

screen n=97, 96 documents; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task |
|---|---|---|---|---|---|---|
| 1.7B (A) | 97 (96 documents) | 0.258 [0.173, 0.344] |  | -0.186 [-0.299, -0.072] * | -0.072 [-0.186, +0.041] | — |
| 8B (B) | 97 (96 documents) | 0.443 [0.347, 0.541] | +0.186 [+0.072, +0.299] * |  | +0.113 [+0.000, +0.222] | — |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 97 (96 documents) | 0.330 [0.237, 0.427] | +0.072 [-0.041, +0.186] | -0.113 [-0.222, +0.000] |  | — |
| pre1k_sup1k (`rc-ba298e701117`) | 50/97 (partial) (49 documents) | 0.420 [0.286, 0.560] | +0.180 [+0.020, +0.347] * (n=50) | -0.020 [-0.180, +0.143] (n=50) | +0.080 [+0.000, +0.180] (n=50) | — |
| pre8k_sup1k (`rc-9381ac006ded`) | 97 (96 documents) | 0.392 [0.299, 0.490] | +0.134 [+0.010, +0.260] * | -0.052 [-0.153, +0.052] | +0.062 [+0.000, +0.125] | — |
| mix3to1_sup1k (`rc-abede1666fe0`) | 97 (96 documents) | 0.433 [0.337, 0.531] | +0.175 [+0.052, +0.299] * | -0.010 [-0.113, +0.094] | +0.103 [+0.041, +0.173] * | — |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 97 (96 documents) | 0.433 [0.340, 0.531] | +0.175 [+0.052, +0.292] * | -0.010 [-0.122, +0.102] | +0.103 [+0.021, +0.186] * | — |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

## long context · reasoning on

### quality_d50q10_think (on; first 50 items)

screen n=50, 50 documents; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task | looped / out of budget |
|---|---|---|---|---|---|---|---|
| 1.7B (A) | 50 (50 documents) | 0.740 [0.620, 0.860] |  | -0.120 [-0.260, +0.000] | +0.160 [+0.000, +0.320] | +0.040 [-0.100, +0.180] | 0 / 0 |
| 8B (B) | 50 (50 documents) | 0.860 [0.760, 0.940] | +0.120 [+0.000, +0.260] |  | +0.280 [+0.140, +0.420] * | +0.160 [+0.040, +0.280] * | 0 / 0 |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 50 (50 documents) | 0.580 [0.440, 0.720] | -0.160 [-0.320, +0.000] | -0.280 [-0.420, -0.140] * |  | -0.120 [-0.260, +0.020] | 3 / 0 |
| task KVLingo (1013) (`rc-15cdc8b30cb2`) | 50 (50 documents) | 0.700 [0.580, 0.820] | -0.040 [-0.180, +0.100] | -0.160 [-0.280, -0.040] * | +0.120 [-0.020, +0.260] |  | 1 / 0 |
| pre1k_sup1k (`rc-ba298e701117`) | 50 (50 documents) | 0.600 [0.460, 0.740] | -0.140 [-0.300, +0.020] | -0.260 [-0.400, -0.120] * | +0.020 [-0.080, +0.120] | -0.100 [-0.240, +0.040] | 1 / 0 |
| pre8k_sup1k (`rc-9381ac006ded`) | 50 (50 documents) | 0.700 [0.560, 0.820] | -0.040 [-0.180, +0.100] | -0.160 [-0.260, -0.060] * | +0.120 [+0.020, +0.220] * | +0.000 [-0.120, +0.120] | 1 / 0 |
| mix3to1_sup1k (`rc-abede1666fe0`) | 50 (50 documents) | 0.600 [0.460, 0.740] | -0.140 [-0.300, +0.020] | -0.260 [-0.400, -0.120] * | +0.020 [-0.060, +0.100] | -0.100 [-0.220, +0.020] | 1 / 0 |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 50 (50 documents) | 0.580 [0.440, 0.720] | -0.160 [-0.320, +0.000] | -0.280 [-0.400, -0.160] * | +0.000 [-0.140, +0.140] | -0.120 [-0.240, +0.000] | 3 / 1 |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

### contractnli_d50q10_think (on; first 50 items)

screen n=50, 50 documents; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task | looped / out of budget |
|---|---|---|---|---|---|---|---|
| 1.7B (A) | 50 (50 documents) | 0.600 [0.460, 0.740] |  | -0.100 [-0.220, +0.020] | -0.040 [-0.200, +0.120] | -0.060 [-0.200, +0.080] | 0 / 0 |
| 8B (B) | 50 (50 documents) | 0.700 [0.560, 0.820] | +0.100 [-0.020, +0.220] |  | +0.060 [-0.040, +0.160] | +0.040 [-0.060, +0.140] | 0 / 0 |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 50 (50 documents) | 0.640 [0.500, 0.780] | +0.040 [-0.120, +0.200] | -0.060 [-0.160, +0.040] |  | -0.020 [-0.140, +0.120] | 0 / 0 |
| task KVLingo (1013) (`rc-6c99947b58e6`) | 50 (50 documents) | 0.660 [0.520, 0.780] | +0.060 [-0.080, +0.200] | -0.040 [-0.140, +0.060] | +0.020 [-0.120, +0.140] |  | 0 / 0 |
| pre1k_sup1k (`rc-ba298e701117`) | 50 (50 documents) | 0.720 [0.600, 0.840] | +0.120 [+0.000, +0.240] | +0.020 [-0.060, +0.100] | +0.080 [-0.040, +0.200] | +0.060 [-0.040, +0.160] | 0 / 0 |
| pre8k_sup1k (`rc-9381ac006ded`) | 50 (50 documents) | 0.660 [0.520, 0.780] | +0.060 [-0.100, +0.200] | -0.040 [-0.160, +0.080] | +0.020 [-0.100, +0.140] | +0.000 [-0.120, +0.120] | 0 / 0 |
| mix3to1_sup1k (`rc-abede1666fe0`) | 50 (50 documents) | 0.680 [0.540, 0.800] | +0.080 [-0.060, +0.220] | -0.020 [-0.140, +0.100] | +0.040 [-0.080, +0.160] | +0.020 [-0.100, +0.140] | 0 / 0 |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 50 (50 documents) | 0.620 [0.480, 0.760] | +0.020 [-0.100, +0.140] | -0.080 [-0.200, +0.020] | -0.020 [-0.140, +0.100] | -0.040 [-0.160, +0.060] | 0 / 0 |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

### bamboo_paperqa_16k_think (on; first 50 items)

screen n=50, 22 papers; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task | looped / out of budget |
|---|---|---|---|---|---|---|---|
| 1.7B (A) | 50 (22 papers) | 0.760 [0.627, 0.878] |  | -0.080 [-0.200, +0.019] | -0.020 [-0.091, +0.042] | -0.080 [-0.200, +0.020] | 0 / 0 |
| 8B (B) | 50 (22 papers) | 0.840 [0.731, 0.938] | +0.080 [-0.019, +0.200] |  | +0.060 [-0.020, +0.151] | +0.000 [-0.080, +0.082] | 0 / 0 |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 50 (22 papers) | 0.780 [0.667, 0.885] | +0.020 [-0.042, +0.091] | -0.060 [-0.151, +0.020] |  | -0.060 [-0.133, +0.000] | 0 / 0 |
| task KVLingo (1013) (`rc-743302a6dd78`) | 50 (22 papers) | 0.840 [0.731, 0.939] | +0.080 [-0.020, +0.200] | +0.000 [-0.082, +0.080] | +0.060 [+0.000, +0.133] |  | 1 / 0 |
| pre1k_sup1k (`rc-ba298e701117`) | 50 (22 papers) | 0.820 [0.691, 0.925] | +0.060 [-0.037, +0.174] | -0.020 [-0.135, +0.077] | +0.040 [-0.038, +0.122] | -0.020 [-0.137, +0.078] | 0 / 0 |
| pre8k_sup1k (`rc-9381ac006ded`) | 50 (22 papers) | 0.780 [0.640, 0.904] | +0.020 [-0.091, +0.149] | -0.060 [-0.146, +0.020] | +0.000 [-0.078, +0.082] | -0.060 [-0.128, +0.000] | 0 / 0 |
| mix3to1_sup1k (`rc-abede1666fe0`) | 50 (22 papers) | 0.800 [0.673, 0.913] | +0.040 [-0.041, +0.148] | -0.040 [-0.125, +0.038] | +0.020 [-0.042, +0.087] | -0.040 [-0.122, +0.038] | 0 / 0 |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 50 (22 papers) | 0.780 [0.640, 0.904] | +0.020 [-0.091, +0.149] | -0.060 [-0.146, +0.020] | +0.000 [-0.078, +0.082] | -0.060 [-0.128, +0.000] | 0 / 0 |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

### longhealth_test_think (on; first 50 items)

screen n=50, 10 patients; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task | looped / out of budget |
|---|---|---|---|---|---|---|---|
| 1.7B (A) | 50 (10 patients) | 0.660 [0.480, 0.800] |  | -0.120 [-0.260, +0.000] | +0.040 [-0.100, +0.160] | -0.080 [-0.220, +0.040] | 0 / 0 |
| 8B (B) | 50 (10 patients) | 0.780 [0.660, 0.900] | +0.120 [+0.000, +0.260] |  | +0.160 [+0.040, +0.300] * | +0.040 [-0.100, +0.180] | 1 / 1 |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 50 (10 patients) | 0.620 [0.500, 0.760] | -0.040 [-0.160, +0.100] | -0.160 [-0.300, -0.040] * |  | -0.120 [-0.220, -0.020] * | 3 / 1 |
| task KVLingo (1013) (`rc-6a531035888f`) | 50 (10 patients) | 0.740 [0.660, 0.820] | +0.080 [-0.040, +0.220] | -0.040 [-0.180, +0.100] | +0.120 [+0.020, +0.220] * |  | 0 / 3 |
| pre1k_sup1k (`rc-ba298e701117`) | 50 (10 patients) | 0.560 [0.440, 0.700] | -0.100 [-0.260, +0.080] | -0.220 [-0.360, -0.100] * | -0.060 [-0.200, +0.060] | -0.180 [-0.320, -0.060] * | 0 / 0 |
| pre8k_sup1k (`rc-9381ac006ded`) | 50 (10 patients) | 0.540 [0.420, 0.680] | -0.120 [-0.280, +0.080] | -0.240 [-0.420, -0.060] * | -0.080 [-0.200, +0.060] | -0.200 [-0.300, -0.100] * | 7 / 1 |
| mix3to1_sup1k (`rc-abede1666fe0`) | 50 (10 patients) | 0.560 [0.440, 0.680] | -0.100 [-0.240, +0.060] | -0.220 [-0.340, -0.120] * | -0.060 [-0.180, +0.040] | -0.180 [-0.320, -0.060] * | 3 / 0 |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 50 (10 patients) | 0.560 [0.440, 0.680] | -0.100 [-0.280, +0.100] | -0.220 [-0.360, -0.080] * | -0.060 [-0.180, +0.040] | -0.180 [-0.320, -0.040] * | 3 / 0 |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

### longbench2_28k_think (on; first 50 items)

screen n=50, 50 documents; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task | looped / out of budget |
|---|---|---|---|---|---|---|---|
| 1.7B (A) | 50 (50 documents) | 0.180 [0.080, 0.280] |  | -0.260 [-0.400, -0.140] * | -0.180 [-0.340, -0.020] * | -0.080 [-0.240, +0.080] | 1 / 0 |
| 8B (B) | 50 (50 documents) | 0.440 [0.300, 0.580] | +0.260 [+0.140, +0.400] * |  | +0.080 [-0.060, +0.220] | +0.180 [+0.020, +0.340] * | 1 / 0 |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 50 (50 documents) | 0.360 [0.240, 0.500] | +0.180 [+0.020, +0.340] * | -0.080 [-0.220, +0.060] |  | +0.100 [-0.020, +0.240] | 5 / 0 |
| task KVLingo (1013) (`rc-2b7995768d0c`) | 50 (50 documents) | 0.260 [0.140, 0.380] | +0.080 [-0.080, +0.240] | -0.180 [-0.340, -0.020] * | -0.100 [-0.240, +0.020] |  | 3 / 0 |
| pre1k_sup1k (`rc-ba298e701117`) | 50 (50 documents) | 0.380 [0.240, 0.520] | +0.200 [+0.040, +0.360] * | -0.060 [-0.200, +0.060] | +0.020 [-0.100, +0.140] | +0.120 [-0.040, +0.280] | 4 / 0 |
| pre8k_sup1k (`rc-9381ac006ded`) | 50 (50 documents) | 0.300 [0.180, 0.440] | +0.120 [-0.020, +0.260] | -0.140 [-0.260, -0.020] * | -0.060 [-0.200, +0.080] | +0.040 [-0.100, +0.180] | 3 / 1 |
| mix3to1_sup1k (`rc-abede1666fe0`) | 50 (50 documents) | 0.260 [0.140, 0.380] | +0.080 [-0.060, +0.220] | -0.180 [-0.320, -0.040] * | -0.100 [-0.220, +0.020] | +0.000 [-0.120, +0.120] | 2 / 0 |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 50 (50 documents) | 0.380 [0.240, 0.520] | +0.200 [+0.040, +0.360] * | -0.060 [-0.220, +0.100] | +0.020 [-0.100, +0.160] | +0.120 [-0.040, +0.280] | 3 / 0 |

Notes: A from /workspace/lambda_OT/kvt; B from /workspace/lambda_OT/kvt

## generation · reasoning off

### deveval (gen; first 50 items)

screen n=50, 9 repos; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0. **Only 9 clusters: the document-clustered CIs are unreliable (too few documents in this prefix).**

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task |
|---|---|---|---|---|---|---|
| 1.7B (A) | 50 (9 repos; too few documents) | 0.320 [0.190, 0.452] |  | -0.040 [-0.115, +0.000] (9 clusters: too few documents) | +0.080 [-0.041, +0.154] (9 clusters: too few documents) | +0.080 [+0.000, +0.157] (9 clusters: too few documents) |
| 8B (B) | 50 (9 repos; too few documents) | 0.360 [0.195, 0.522] | +0.040 [+0.000, +0.115] (9 clusters: too few documents) |  | +0.120 [-0.038, +0.245] (9 clusters: too few documents) | +0.120 [+0.000, +0.179] (9 clusters: too few documents) |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 50 (9 repos; too few documents) | 0.240 [0.138, 0.400] | -0.080 [-0.154, +0.041] (9 clusters: too few documents) | -0.120 [-0.245, +0.038] (9 clusters: too few documents) |  | +0.000 [-0.094, +0.105] (9 clusters: too few documents) |
| task KVLingo (1013) (`rc-90962817986b`) | 50 (9 repos; too few documents) | 0.240 [0.115, 0.400] | -0.080 [-0.157, +0.000] (9 clusters: too few documents) | -0.120 [-0.179, +0.000] (9 clusters: too few documents) | +0.000 [-0.105, +0.094] (9 clusters: too few documents) |  |
| pre1k_sup1k (`rc-ba298e701117`) | 0 | pending |  |  |  |  |
| pre8k_sup1k (`rc-9381ac006ded`) | 0 | pending |  |  |  |  |
| mix3to1_sup1k (`rc-abede1666fe0`) | 0 | pending |  |  |  |  |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 0 | pending |  |  |  |  |

### qmsum (gen; first 50 items)

screen n=50, 26 meetings; Δ paired on the common prefix of the two arms ((n=k) when shorter than the screen); * = 95% CI excludes 0.

| arm | n | acc [95% CI] | Δ vs A | Δ vs B | Δ vs old generic | Δ vs task |
|---|---|---|---|---|---|---|
| 1.7B (A) | 50 (26 meetings) | 0.346 [0.278, 0.410] |  | -0.103 [-0.164, -0.043] * | +0.064 [+0.009, +0.123] * | -0.020 [-0.083, +0.038] |
| 8B (B) | 50 (26 meetings) | 0.450 [0.365, 0.527] | +0.103 [+0.043, +0.164] * |  | +0.167 [+0.107, +0.233] * | +0.084 [+0.004, +0.156] * |
| old generic KVLingo (1013) (`rc-a11b3dc31fd7`) | 50 (26 meetings) | 0.282 [0.220, 0.341] | -0.064 [-0.123, -0.009] * | -0.167 [-0.233, -0.107] * |  | -0.084 [-0.156, -0.019] * |
| task KVLingo (1013) (`rc-4b3e9ddea946`) | 50 (26 meetings) | 0.366 [0.298, 0.438] | +0.020 [-0.038, +0.083] | -0.084 [-0.156, -0.004] * | +0.084 [+0.019, +0.156] * |  |
| pre1k_sup1k (`rc-ba298e701117`) | 0 | pending |  |  |  |  |
| pre8k_sup1k (`rc-9381ac006ded`) | 0 | pending |  |  |  |  |
| mix3to1_sup1k (`rc-abede1666fe0`) | 0 | pending |  |  |  |  |
| amR_nat_natural4k (`rc-3ba4e6d11ff0`) | 0 | pending |  |  |  |  |

