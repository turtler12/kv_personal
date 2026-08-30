# Untouched heldout paired outputs

These are all 15 examples where transferred 70B-to-8B KV and native 8B differed in correctness. The selected mapper fixed 12 native errors and regressed 3 native successes.

| Index | Outcome | Reference | Native 8B | Transferred KV | Native 70B |
|---:|---|:---:|:---:|:---:|:---:|
| 386 | gain | C | `B` | `C` | `C.` |
| 390 | gain | C | `B` | `C` | `C` |
| 398 | regression | C | `C` | `A` | `C.` |
| 400 | gain | C | `A` | `C` | `A` |
| 403 | gain | A | `D` | `A` | `A.` |
| 412 | gain | A | `B` | `A` | `A` |
| 418 | gain | B | `C` | `B` | `B` |
| 422 | gain | C | `A` | `C` | `C.` |
| 430 | gain | A | `C` | `A` | `A, C` |
| 431 | gain | B | `C` | `B` | `B.` |
| 435 | gain | D | `C` | `D` | `D` |
| 441 | gain | A | `B` | `A` | `B` |
| 442 | regression | D | `D` | `A` | `D` |
| 446 | regression | D | `D` | `B` | `B.` |
| 449 | gain | A | `B` | `A` | `A.` |

The full 71-example transferred output and token lists are in `raw/ridge-arms/normalized-k2-ridge-10-train0-319-eval384-454.json`. Native 8B and native 70B outputs are in their corresponding raw capture files.
