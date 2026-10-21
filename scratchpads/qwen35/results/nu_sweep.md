# Stage-1 nu sweep qwen3.5-0.8b__qwen3.5-4b:sup1k (nu in blocks of (L, L, L, F))

docs pool:generic-mix-v1-qwen3.5 (sha c890a56028a9939d), stats 306ba4d6e08997fe, 32 select docs at stride 1; fixed {"center": false, "intercept": {"*": "none"}, "kind": "reldepth_ridge", "lam": 0.01}

Held-out NLL = mean over select docs of the NLL of token L-1 (mapped cache of [0, L-2), receiver decodes L-2).

| nu | held-out NLL | NRMSE pooled | NRMSE a | NRMSE b | NRMSE k | NRMSE k_pre | NRMSE q_pre | NRMSE v | NRMSE v_pre | solve s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 11.8693 | 4.0291 | 0.3481 | 0.2780 | 0.5398 | 4.6272 | 3.9212 | 0.4313 | 4.1196 | 1053.6 |
| 2 | 11.2971 | 15.2260 | 0.3270 | 0.2608 | 0.5058 | 18.7083 | 10.4933 | 0.4083 | 17.0310 | 15.8 |
| 3 | 9.9480 | 20.0033 | 0.3182 | 0.2539 | 0.4930 | 3.3799 | 36.2570 | 0.3975 | 12.5374 | 30.6 |
| 4 | 10.2152 | 54.6789 | 0.3135 | 0.2500 | 0.4860 | 45.0083 | 94.3093 | 0.3931 | 4.5734 | 51.9 |
| 5 | 11.0538 | 37.1592 | 0.3097 | 0.2470 | 0.4819 | 64.2960 | 15.6261 | 0.3894 | 6.2129 | 85.6 |
| 6 | 11.0415 | 88.4072 | 0.3066 | 0.2448 | 0.4786 | 7.2255 | 22.9527 | 0.3835 | 155.0898 | 129.8 |

Best nu by held-out NLL: 3 (9.9480).
