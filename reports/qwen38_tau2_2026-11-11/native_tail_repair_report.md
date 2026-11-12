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
- A three-task retail smoke that previously scored 0/3 scored **3/3** after the repair flags were enabled.
- The accepted full rerun had **51 scored rows and zero infrastructure errors**.
- A follow-up retest of the 15 full-run failures passed 7 of 14 recorded rows, but that retest is not directly additive because the GPT-5.5 user simulator produced different conversations and one selected airline row was absent from the saved result set.

## Remaining limitation

The requested threshold was not reached. The dominant residual failures are long multi-step airline booking/payment flows and complex telecom troubleshooting chains. The benchmark also has user-simulator variance, so targeted reruns cannot be treated as paired replacements for the accepted 51-row result.
