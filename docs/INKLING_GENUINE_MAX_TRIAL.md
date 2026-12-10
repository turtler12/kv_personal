# Genuine Mini at maximum input: bounded follow-up

This separate trial is **staged, not yet measured**. It extends the numerically validated CPU-streamed genuine-Mini route to 1,048,575 original tokens, then 524,288 if time remains. It does not replace the already measured distilled-feature results.

The controller is [inkling_grid_true_max_window.py](../scripts/inkling_grid_true_max_window.py). Two real cache-state canaries must pass before any speed request. The same original IDs, V-only map index `72412f99919bd610d1e2ad0d932de7076c72f04d131a27617b92747e1fe7f4a5`, CPU 512-row BF16 projection, Mini 8K chunks, Small 2K chunks, and fixed 1,024-token document tail are retained. Capacity and maximum accepted lengths change; inference math does not.

| Engine | Maximum accepted length | Explicit KV reservation | Pinned-runtime minimum, CPU reproduced |
|---|---:|---:|---:|
| Mini | 1,048,576 | 12 GiB/rank | 10.18408 GiB/rank |
| Small | 139,265 physical tokens | 4 GiB/rank | 3.60742 GiB/rank |

The same calculation reproduces the earlier Mini 262,145-token admission requirement of 7.18457 GiB. It uses the pinned vLLM attention/short-convolution cache groups and manager allocation rules. **This is an admission calculation, not proof that the two live engines plus capture buffers fit.** Startup failures and actual allocation failures remain reportable outcomes. Small's maximum includes the compressed grid and native tail; a 131,073-token cap would be too small.

Both hosts contain an immutable candidate under `/home/ubuntu/inkling-grid-true-max-20261210`. Floor owns the sole choice/grant; only one host may run. Each waits for `lease.json`, independently caps work at 17:44 UTC, and writes a ticket/grant-bound `gpu-released.json` after checking GPU process emptiness.

- DeepSeek ticket: `eb227b81a684f65b8156dd469a1a2681530ba55f291ba83112426796c6485174`.
- Inkling ticket: `108290ce9b1e8455f94312c166b5ad3cc3be33abae9d1831eb5b183c88e4f5ea`.
- Docker label on either host: `inkling.speed.window=20261210-true-max`.

The common 788 files were SHA-verified on Inkling against the DeepSeek source before host-specific command changes. Both 12-file control bundles were read-back verified in R2 with zero differences at 16:59 UTC. The inputs/code are in `inkling-grid-true-max-staging-20261210`; per-host control/result prefixes end in `inkling-grid-true-max-20261210-deep` or `-ink` beneath `r2:onetriangle-research/inkling-2/mini-to-small/`.

DeepSeek already has a matched native maximum-input measurement of 117.055 seconds. An Inkling transfer may not inherit that same-host speed ratio. If at least six minutes remain after the genuine requests, the Inkling controller attempts a fresh native maximum-input control with a separately recorded full-context uncached warmup. Otherwise it publishes unpaired TTFT only. Model startup and cache audits remain outside measured request cells; actual first-use speed requests remain included.
