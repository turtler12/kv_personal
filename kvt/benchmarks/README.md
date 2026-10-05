# kvt QA benchmarks

Each benchmark scores an arm by **per-choice continuation NLL**: the prompt is prefilled
(on the decode model, or bridged from the prefill model), each answer choice is scored as a
continuation, and the prediction is the **argmin-NLL** choice. Accuracy = fraction correct.

Examples are selected **deterministically** (`data.select_deterministic_samples`, seeded by a
fixed namespace), so a given `--examples N` always picks the same N rows.

| Field | PIQA | HellaSwag |
|---|---|---|
| dataset | `nthngdy/piqa` | `Rowan/hellaswag` |
| revision | `467437b6…` | `218ec52e…` |
| split | `validation` | `validation` |
| prompt | `goal` | `ctx` |
| choices | `[" "+sol1, " "+sol2]` | `[" "+e for e in endings]` |
| #choices | 2 | 4 |
| label | 0/1 | 0–3 |
| chance floor | 0.50 | 0.25 |
| **default #examples** | **500** | **500** |

Override the example count with `--examples N` (e.g. `--examples 8` for a smoke run).

## Arms reported (prefill → decode)

- **A→A** — native small model (prefill and decode on A). The floor.
- **A→B** — prefill on A, KV mapped (learned ridge) → decode on B. The transfer.
- **A→B(direct)** — optional (`--include-direct`): raw nearest-layer KV copy, no ridge.
- **B→B** — native big model (prefill and decode on B). The ceiling / reference.

`retention` in the output table is floor-normalized retention of A→B vs B→B:
`(acc_AB − floor) / (acc_BB − floor)`.
