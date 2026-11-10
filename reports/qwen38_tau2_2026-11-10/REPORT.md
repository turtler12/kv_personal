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
| improved_smoke/mapped_native_tool_head | 6 | 0.3333 |
| improved_smoke/mapped_wrapper_only | 6 | 0.5000 |
| smoke/mapped_sup1k_s2_tok | 6 | 0.5000 |

The exact mapped arm underperformed because tau2 requires stable multi-turn tool selection, while mapped generations frequently emitted wrapper tool names or repeated a valid tool without advancing the dialogue. Strict wrapper normalization recovered only unambiguous nested calls. Preserving the receiver's native tool-schema prefix changed behavior but reduced the matched smoke score, so it remains opt-in and was not used for a full rerun.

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
