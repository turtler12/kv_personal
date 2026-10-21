# Stage-1 nu sweep qwen3.5-0.8b__qwen3.5-4b:sup1k (nu in blocks of (L, L, L, F))

docs pool:generic-mix-v1-qwen3.5 (sha c890a56028a9939d), stats d24d376dee72f1ec, 32 select docs at stride 1; fixed {"center": false, "intercept": {"*": "none"}, "kind": "reldepth_ridge", "lam": 0.01}

All of B's prefix cache is built from the map (attention K / V and every DeltaNet layer's q/k/v/a/b). Scale on the same
32 docs (s1fix_diag_nu2.md, same process type / kernels): native 4B 1.3012, native 0.8B 1.5064, oracle identity map
1.3004, zero-S (true attention) 8.8105. Solve s = solve time only (moments loaded from the cache; in-sample check excluded).
Held-out pass: maps host-resident, moved per layer (shared 80 GB card), 2271 s for 32 docs.

Held-out NLL = mean over select docs of the NLL of token L-1 (mapped cache of [0, L-2), receiver decodes L-2).
NRMSE cells: held-out / in-sample (train rows, read off the moments).

| nu | held-out NLL | NRMSE pooled | NRMSE a | NRMSE b | NRMSE k | NRMSE k_pre | NRMSE q_pre | NRMSE v | NRMSE v_pre | solve fallbacks | solve s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.0763 | 0.3550 / 0.3471 | 0.2623 / 0.2538 | 0.2172 / 0.2090 | 0.5398 / 0.5369 | 0.3077 / 0.3000 | 0.3358 / 0.3279 | 0.4313 / 0.4276 | 0.3767 / 0.3671 | {} | 28.6 |
| 2 | 1.9531 | 0.3385 / 0.3274 | 0.2487 / 0.2375 | 0.2055 / 0.1949 | 0.5058 / 0.5017 | 0.2938 / 0.2829 | 0.3213 / 0.3099 | 0.4083 / 0.4036 | 0.3605 / 0.3467 | {} | 4.5 |
| 3 | 1.8989 | 0.3325 / 0.3185 | 0.2428 / 0.2293 | 0.2004 / 0.1880 | 0.4930 / 0.4878 | 0.2887 / 0.2750 | 0.3162 / 0.3016 | 0.3975 / 0.3919 | 0.3549 / 0.3376 | {} | 7.6 |
| 4 | 1.8631 | 0.3300 / 0.3132 | 0.2404 / 0.2247 | 0.1982 / 0.1840 | 0.4860 / 0.4796 | 0.2865 / 0.2702 | 0.3141 / 0.2966 | 0.3931 / 0.3867 | 0.3527 / 0.3321 | {} | 12.2 |
| 5 | 1.8377 | 0.3279 / 0.3084 | 0.2389 / 0.2210 | 0.1969 / 0.1809 | 0.4819 / 0.4744 | 0.2847 / 0.2658 | 0.3125 / 0.2921 | 0.3894 / 0.3823 | 0.3504 / 0.3265 | {} | 16.1 |
| 6 | 1.8004 | 0.3264 / 0.3041 | 0.2381 / 0.2180 | 0.1962 / 0.1783 | 0.4786 / 0.4701 | 0.2836 / 0.2620 | 0.3116 / 0.2883 | 0.3836 / 0.3756 | 0.3490 / 0.3217 | {} | 22.6 |

Best nu by held-out NLL: 6 (1.8004).
