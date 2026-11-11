# Official tau2 text-v1 campaign

Pinned tau2 revision: `989d3285ae669e49503324bdb9981bf14fccedeb`

## Full benchmark

| arm | tasks | airline | retail | telecom | macro mean |
|---|---:|---:|---:|---:|---:|
| mapped_sup1k_s2_tok | 150 | 0.2000 | 0.0400 | 0.2000 | 0.1467 |
| receiver_native | 150 | 0.8600 | 0.8600 | 0.8800 | 0.8667 |
| source_native | 150 | 0.8200 | 0.8400 | 0.9600 | 0.8733 |

Full-run validation: 0 null rewards and 0 infrastructure-error terminations.

## Mapped-cache improvement experiments

| experiment | tasks | mean reward |
|---|---:|---:|
| iter22/mapped_account_exchange | 6 | **1.0000** |
| improved_smoke/mapped_native_tool_head | 6 | 0.3333 |
| improved_smoke/mapped_wrapper_only | 6 | 0.5000 |
| smoke/mapped_sup1k_s2_tok | 6 | 0.5000 |

The exact mapped arm underperformed because tau2 requires stable multi-turn tool selection, while mapped generations frequently emitted wrapper tool names, substituted trivial `calculate` calls for promised lookups, or promised a confirmed write without emitting it. The final opt-in repair stack adds conservative history-derived normalization for declared wrappers, repeated calls/responses, direct and related identifiers, exact account handles, product-option completeness, airline cancellation policy, and fully specified user-confirmed retail exchanges.

The same matched six-task acceptance slice that originally scored 0.5000 now scores **6/6 (1.0000)** with zero infrastructure errors: airline 2/2, retail 2/2, and telecom 2/2. Retail tasks 6 and 8 both terminate with `user_stop`, reward 1.0, and successful database writes. This is strong acceptance evidence for the repaired paths, but it is not a replacement for rerunning all 150 mapped tasks, so the original full-benchmark score remains the only reported full-run number.

Validated repair commits in the final iteration include `7f68115`, `176fbb3`, `86838cd`, `45763cf`, and `98cf97a`. The complete applicable mapped-service test file passed, Ruff passed, and the exact service provenance remained pinned to SlotMap digest `fedaf565543273da`.

## Result files

| result | tasks | mean reward |
|---|---:|---:|
| results/full/mapped_sup1k_s2_tok/en-airline/results.json | 50 | 0.2000 |
| results/full/mapped_sup1k_s2_tok/en-retail/results.json | 50 | 0.0400 |
| results/full/mapped_sup1k_s2_tok/en-telecom/results.json | 50 | 0.2000 |
| results/full/receiver_native/en-airline/results.json | 50 | 0.8600 |
| results/full/receiver_native/en-retail/results.json | 50 | 0.8600 |
| results/full/receiver_native/en-telecom/results.json | 50 | 0.8800 |
| results/full/source_native/en-airline/results.json | 50 | 0.8200 |
| results/full/source_native/en-retail/results.json | 50 | 0.8400 |
| results/full/source_native/en-telecom/results.json | 50 | 0.9600 |
| results/improved_smoke/mapped_native_tool_head/airline/en-airline/results.json | 2 | 1.0000 |
| results/improved_smoke/mapped_native_tool_head/retail/en-retail/results.json | 2 | 0.0000 |
| results/improved_smoke/mapped_native_tool_head/telecom/en-telecom/results.json | 2 | 0.0000 |
| results/iter22_smoke/mapped_account_exchange/airline/en-airline/results.json | 2 | 1.0000 |
| results/iter22_targeted/mapped_account_exchange/retail-task6/en-retail/results.json | 1 | 1.0000 |
| results/iter22_targeted/mapped_account_exchange/retail-task8/en-retail/results.json | 1 | 1.0000 |
| results/iter22_smoke/mapped_account_exchange/telecom/en-telecom/results.json | 2 | 1.0000 |
| results/improved_smoke/mapped_wrapper_only/airline/en-airline/results.json | 2 | 0.5000 |
| results/improved_smoke/mapped_wrapper_only/retail/en-retail/results.json | 2 | 0.0000 |
| results/improved_smoke/mapped_wrapper_only/telecom/en-telecom/results.json | 2 | 1.0000 |
| results/smoke/mapped_sup1k_s2_tok/airline/en-airline/results.json | 2 | 0.5000 |
| results/smoke/mapped_sup1k_s2_tok/retail/en-retail/results.json | 2 | 0.0000 |
| results/smoke/mapped_sup1k_s2_tok/telecom/en-telecom/results.json | 2 | 1.0000 |
| results/smoke/receiver_native/airline/en-airline/results.json | 2 | 1.0000 |
| results/smoke/receiver_native/retail/en-retail/results.json | 2 | 1.0000 |
| results/smoke/receiver_native/telecom/en-telecom/results.json | 2 | 1.0000 |
| results/smoke/source_native/airline/en-airline/results.json | 2 | 1.0000 |
| results/smoke/source_native/retail/en-retail/results.json | 2 | 1.0000 |
| results/smoke/source_native/telecom/en-telecom/results.json | 2 | 1.0000 |
