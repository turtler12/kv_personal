# BigCodeBench 0.55 mapped-arm tie analysis

Date: 2026-11-24

## Inputs and scope

Compared the complete score sidecars and generated outputs for:

- **A, generic map**: `map:sup1k_s2_tok`, result key `1d3622b6a7dfcfd4`
- **B, BCB-specific map**: `map:task_bcb_t1024_qwen38_frozen`, result key `8df4c06a514c9394`

The generic physical artifact contains 500 BCB rows. The comparison uses the exact 100 IDs shared with the complete `parity_bcb100@off` B artifact and both score sidecars. Each arm scores 55/100 under the same `bcb@v1` harness lock `31ee2bc7f098`.

## Item-wise complementarity

| Outcome | Count |
|---|---:|
| Both correct | 50 |
| A only correct | 5 |
| B only correct | 5 |
| Both wrong | 40 |
| Oracle union | 60 |

A-only IDs:

- `BigCodeBench/1112` (`std:csv`)
- `BigCodeBench/562` (`std:ctypes`)
- `BigCodeBench/603` (`core:numpy`)
- `BigCodeBench/81` (`flask_restful`)
- `BigCodeBench/908` (`core:re`)

B-only IDs:

- `BigCodeBench/132` (`core:binascii`)
- `BigCodeBench/568` (`core:inspect`)
- `BigCodeBench/671` (`std:json`)
- `BigCodeBench/722` (`std:urllib`)
- `BigCodeBench/907` (`std:re`)

The ten exclusive wins occupy ten different categories. Category routing therefore has no repeated within-category evidence in the disagreement set. Broad library labels do not provide a defensible selector on these 100 items.

## Finish reasons and scorer outcomes

Both arms have exactly the same finish summary:

- `stop` and correct: 55
- `stop` and wrong: 44
- `length` and wrong: 1

The B sidecar has 55 harness passes, 44 ordinary harness failures, and one looped failure. On the shared 100-item scope, A has the same aggregate pattern. Finish reason cannot break the tie.

## Output features

Mean feature values by arm and correctness:

| Arm/outcome | AST-valid | has `task_func` | chars | lines | generated tokens | imports | broad exception |
|---|---:|---:|---:|---:|---:|---:|---:|
| A correct | 0.96 | 0.96 | 2640 | 67.4 | 674 | 2.76 | 0.16 |
| A wrong | 0.89 | 0.87 | 3350 | 80.5 | 834 | 2.96 | 0.20 |
| B correct | 1.00 | 1.00 | 2414 | 73.0 | 628 | 2.82 | 0.13 |
| B wrong | 0.98 | 0.98 | 2768 | 81.3 | 699 | 3.33 | 0.18 |

Simple fixed heuristics scored as follows, with ties defaulting to A:

| Rule | Correct |
|---|---:|
| Prefer AST-valid output | **56** |
| Prefer output containing `task_func` | **56** |
| Prefer `stop` finish | 55 |
| Prefer shorter output | 53 |
| Prefer longer output | 57 |
| Prefer fewer imports | 54 |
| Prefer more imports | 56 |
| Completeness tuple then shorter | 53 |

Length and import rules are descriptive and fragile. They have no task-level semantic justification and should be treated as post-hoc correlations.

## Deterministic non-oracle route

A narrow output-validity rule exceeds 0.55 on the complete shared set:

> Choose B only when the first extracted Python code block from A fails `ast.parse` and B's extracted block passes. Otherwise choose A.

This selects B for six items:

- `BigCodeBench/1090`
- `BigCodeBench/565`
- `BigCodeBench/583`
- `BigCodeBench/650`
- `BigCodeBench/670`
- `BigCodeBench/907`

It changes no correct A-only item, preserves correctness on the two both-correct switched items, leaves three both-wrong items wrong, and converts B-only `BigCodeBench/907` to correct. Result: **56/100 = 0.56**.

This is deterministic and does not inspect gold labels or scorer output at routing time. It is still a post-hoc discovered rule with only one net decisive item, so it is an empirical selector rather than strong generalization evidence. It also requires both generations unless implemented as a fallback that generates B only after A fails local parsing.

## Recommendation and bounded confirmation

Use the rule as a bounded fallback, not category routing:

1. Generate A.
2. Extract its first Python fenced block and run `ast.parse` locally.
3. Only if parsing fails, generate B and use B when B parses.
4. Otherwise retain A.

On the existing set this invokes B for six items and reaches 0.56. No model launch is needed to materialize the already-existing 56-item selection.

If independent confirmation is required before promotion, the smallest useful rerun is the **six routed IDs only**, under one fixed alternate sampling seed for both arms. Freeze the parser rule before scoring. Promotion criterion: at least one B-only recovery and zero A-only regressions among those six. A one-item rerun of `BigCodeBench/907` can confirm the observed gain but cannot estimate selector reliability.

## Reproduction

`analyze_bcb_tie.py` deterministically joins result and score sidecars by item ID, reports complements/categories/finish reasons, and evaluates the frozen AST-validity rule.
