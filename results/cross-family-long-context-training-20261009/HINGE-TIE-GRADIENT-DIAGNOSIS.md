# Hardest-color tied-negative gradient diagnosis

## Finding

The canonical qualification reference has a real backward-parity bug at tied
negative logits. Its scalar `Tensor.max()` distributes the gradient evenly over
all tied maxima. The historical production objective uses
`max(dim=-1).values`, which routes the gradient to the first tied entry. The
historical candidate tuple is sorted by token ID, so the production tie break is
the lowest tied negative token ID. `long_context_runtime_v2.py` preserves that
historical behavior.

For the CPU case `gold=6`, sorted negatives `(1, 3, 5)`, and negative logits
`(2, 2, 1)`, all three implementations produce the same hinge value, `3.0`.
Their gradients differ:

| implementation | grad token 1 | grad token 3 | grad gold token 6 |
| --- | ---: | ---: | ---: |
| historical objective | 1.0 | 0.0 | -1.0 |
| `long_context_runtime_v2` | 1.0 | 0.0 | -1.0 |
| canonical scalar-max reference | 0.5 | 0.5 | -1.0 |

One AdamW step with the campaign optimizer settings diverges: production breaks
the tied negative logits by updating only the first sorted winner, while the
scalar reference updates both tied winners equally. This explains how cache,
CE, and hinge forward values can agree exactly while gradient and AdamW-update
comparisons fail.

## Verified source chain

- `hardest_record_color_objective_v1.py` constructs each negative tuple with
  `tuple(sorted(...))`, rejects an unsorted tuple, and reduces with
  `.max(dim=-1).values`.
- `train_hardest_record_color_v1.py:objective_module()` imports the adjacent
  bound objective and verifies its resolved file origin.
- The selected expanded-facts trainer obtains that historical trainer through
  `prepare_expanded_facts_v1.py:load_legacy()`, calls
  `legacy.objective_module()`, then calls `objective.train_update(...)` for its
  mapper updates.
- `long_context_runtime_v2.py:hardest_color_hinge()` also uses
  `.max(dim=-1).values`.
- `canonical_qualification_runner.py:reference_update()` indexes the negatives
  and calls argumentless scalar `.max()`.

Diagnosed historical source SHA-256 values:

- objective: `7cf537fddec68c75c2d48d9552636bbf7f5e886864a634de60abf9a4ec1f0def`
- historical trainer: `97e577a13588abad28771913c56467cf5e462b779a9961ec1e315d20d99aa1d0`
- expanded-facts trainer: `68e960ad8b5b2772d8b161fc5d2373c7846142f22bf4f352ea1145a3fd70de35`

## Interpretation and boundary

This mismatch is sufficient to cause the observed class of gradient and AdamW
parity failures whenever a hardest-negative tie occurs. The CPU diagnosis does
not by itself prove that it quantitatively accounts for the entire reported
8.359% failure; establishing that requires tie-incidence and gradient
instrumentation on the preserved failed GPU configurations. The replacement
reference should use the historical sorted vector reduction and include this
tied-negative regression. No production runtime, trainer, checkpoint, or GPU
artifact was changed by this diagnosis.
