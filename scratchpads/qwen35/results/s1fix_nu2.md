# Stage-1 nu sweep qwen3.5-0.8b__qwen3.5-4b:sup1k (nu in blocks of (L, L, L, F))

docs pool:generic-mix-v1-qwen3.5 (sha c890a56028a9939d), stats d24d376dee72f1ec, 32 select docs at stride 1; fixed {"center": false, "intercept": {"*": "none"}, "kind": "reldepth_ridge", "lam": 0.01}

Held-out NLL = mean over select docs of the NLL of token L-1 (mapped cache of [0, L-2), receiver decodes L-2).
NRMSE cells: held-out / in-sample (train rows, read off the moments).

| nu | held-out NLL | NRMSE pooled | NRMSE a | NRMSE b | NRMSE k | NRMSE k_pre | NRMSE q_pre | NRMSE v | NRMSE v_pre | solve fallbacks | solve s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.9536 | 0.3385 / 0.3274 | 0.2487 / 0.2375 | 0.2055 / 0.1949 | 0.5058 / 0.5017 | 0.2938 / 0.2829 | 0.3213 / 0.3099 | 0.4083 / 0.4036 | 0.3605 / 0.3467 | {} | 457.3 |

Best nu by held-out NLL: 2 (1.9536).
