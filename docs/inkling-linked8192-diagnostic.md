# Larger native evidence: one frozen experiment

The measured linked-v1 candidate uses a 1,024-token Mini forward, 32 translated cache slots, and at most 3,072 original evidence tokens. This experiment changes the evidence ceiling to **8,192**. The linked graph ranking, five graph hops, source budget, ridge weights, and slot count stay fixed. Selecting more native evidence also changes the complementary Mini spans through the existing selection algorithm.

The source and receiver remain causal on their selected inputs. This is a forced diagnostic on the six existing natural LongBench v2 questions; their existing production routing decisions remain native. It does not establish production transfer coverage or consume the original sealed 64 panel.

## Exact work

- Reuse all six genuine native Mini and compiled Small answers.
- Generate six translated answers and six answers using the identical native evidence without translated slots.
- Generate four separate, streamed first-token measurements on the two original questions at each of 128K and 256K. Each includes selection, Mini, fresh native opening, mapping/copies, and receiver work.
- Reuse exact same-host stock 256K timings. Measure two stock 128K timings because its existing native phase saved answers only. Never use different long9 question IDs as latency denominators.
- Keep the original 128-token, temperature 0, seed 42 generation settings. Length-capped answers remain failures under the official letter scorer.

All six actual donors have 1,024 tokens and 32 translated slots. Native evidence ranges from 8,081–8,188 tokens. Including the opening, separators, question and slots, receiver inputs have 8,489–9,085 tokens; with 128 answer tokens they require 8,617–9,213 capacity. The receiver is explicitly configured for 16,384 tokens.

## Scoring and evidence

Save original questions, gold, all four answers, raw output IDs, physical source/load proofs, per-question flags, and paired mapped-minus-passage effects. The separate offline audit records exact literal correct-option fragments, original token ranges, and whether old/new native evidence or the bounded donor includes them. Literal overlap alone does not prove entailment or causal omission, and this audit never changes selection.

The frozen larger-evidence runtime digest is `fabacf9ea7284ca7532e656e1979d8da9b9a79bdd74af49a98c7a8b5c9e884d1`; mapper identity is `879eb645130615c209db43ba6fbf03185501e5de7221aa0c87903b57ccece60a`. The ridge checkpoint remains `485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80`.

## Independent conditional validation

Six further natural documents were selected blindly by original ID and exact token band, with document exclusions for prior questions and the already-authorized opaque sealed-membership index. No original sealed prompt, answer or gold was reopened. New prompt lengths are 54,396/59,657; 110,773/110,767; 234,027/214,383 tokens.

The independent runner can release once only after the original six are fully scored and raw evidence is readback-verified in private R2, with all of:

1. Mean translated score within 3 percentage points of native Small.
2. At least one native full-credit case and at least 95% of such cases retained.
3. At least 1.5× total stock/candidate TTFT on one of the two exact same-question longer windows.

A pass starts 24 answers: six each for native Mini, native Small, translation, and identical passage-only. Selection and budgets cannot change. A failure records rejection with zero new model queries. This is a small natural-document validation, not proof of population equivalence or authority to open the original confirmation panel.

## Execution and storage

Both runners are detached on secondary `209.20.157.40`:

- `/home/ubuntu/inkling-mini-day1/natural-linked8192`
- `/home/ubuntu/inkling-mini-day1/prospective-natural8192`

The diagnostic waits for current rank 16/full-KL training and the original natural coverage jobs; it holds no GPU lock while waiting. All GPU phases use the existing shared lease. Expected additional occupancy is roughly 20–40 minutes for the diagnostic; conditional fresh validation may add 30–60 minutes. Queue time is additional and these are estimates, not measured completion times.

Private R2 under `onetriangle-research/inkling-2/mini-to-small/day2-20261208/`:

- `development-diagnostics/natural-linked8192-c53f9fdbb/`
- `prospective-evaluation/natural-linked8192-six/`

Runtime source archives, inputs, declarations and geometry are already readback-verified. Official Q/A and raw artifacts publish after execution; no larger-budget answer outcome is claimed at staging.
