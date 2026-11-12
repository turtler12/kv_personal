# TAU2 mapped-cache repair rerun, 2026-11-11

## Outcome

The repaired mapped service scored **36/51 = 70.6%** on the exact same balanced task IDs.

| Domain | Passed | Accuracy |
|---|---:|---:|
| Airline | 11/17 | 64.7% |
| Retail | 12/17 | 70.6% |
| Telecom | 13/17 | 76.5% |
| **Overall** | **36/51** | **70.6%** |

Baseline mapped accuracy was **25/51 = 49.0%**, so the repairs gained **11 tasks and 21.6 percentage points**. The small-model reference was **46/51 = 90.2%**, so the repaired mapper remained 10 tasks below it.

## Fixes applied

- Corrected the mapping boundary so the newest user request remains receiver-native.
- Corrected the Qwen template boundary implementation so it never renders a userless partial chat.
- Kept the full newest user, assistant tool call, and tool-result exchange receiver-native.
- Enabled guarded schema string coercion, calculate-wrapper repair, exact-history reads, account-handle lookup, exchange repair, booking synthesis, profile-field repair, route normalization, and product/refund completeness repairs.

Commits: `08fcbc0`, `40b5477`, `9fe21da`.

## Validation

- Mapped-service focused tests and Ruff passed after each code change.
- The accepted full rerun was independently recomputed from the authoritative `simulations[].reward_info.reward` fields: **36 passes across 51 unique scored rows**, with zero null rewards and zero `error` terminations.
- A controlled same-task retail comparison on task IDs `6`, `16`, and `21` used the same TAU git revision (`989d3285ae669e49503324bdb9981bf14fccedeb`): the pre-repair native-tail smoke scored **0/3**, while the repair-enabled smoke scored **3/3**.
- The accepted 51-task run scored **11/17 airline, 12/17 retail, and 13/17 telecom**, confirming the aggregate independently of the written report totals.
- A follow-up retest of the 15 full-run failures with one native user-led exchange passed 7 of 14 recorded rows, but one selected airline row was absent from that saved result set.
- A two-exchange native tail passed **8/15**, which would project only **44/51** if all original passes remained stable.
- A four-exchange native tail passed **9/15**, which would project only **45/51**. It still could not justify another multi-hour full acceptance run because the best possible projection remained below the required 47/51.
- These targeted reruns are diagnostic rather than additive because the GPT-5.5 user simulator produced different conversations across runs.

## Remaining limitation

The requested threshold was not reached after exhausting the bounded cache-boundary variants. The dominant residual failures are long multi-step airline booking/payment flows and complex telecom troubleshooting chains. The next credible path is retraining or fine-tuning the mapper on multi-turn tool histories with the exact TAU chat-template boundary, rather than adding more deterministic service repairs or widening the native tail.
