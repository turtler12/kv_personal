# MATH-500 0.965 target trace and local-gap diagnosis

Date: 2026-11-24

Scope: local files and local git history only. No remote access, credentials, or model execution was used.

## Conclusion

The frozen `0.965` value is not presently an auditable like-for-like target for the executable `parity_math500@off` cell.

1. Its only surviving provenance is `qwen38_competitor_targets_frozen_20261122.json`, introduced by commit `a5535a8`, which labels it a **"frozen expanded competitor run"** with `n = 200`.
2. The executable cell and item lock contain **500** items, use thinking off, `sampling = "nothink"`, and strict `math500@v1` scoring.
3. The target artifact does not record item IDs or digest, prompt digest, model/result key, thinking/sampling mode, scorer/version, harness lock, or score RowLog. The gap gate compares only the decimal score and eval ID. It does not validate `n` or evaluation semantics.
4. Existing local generations show a dominant response-format mismatch. The prompt requests `\boxed{}`, but most correct-looking answers end with `Answer: ...`. The strict scorer assigns every unboxed answer zero.
5. After applying the repository's already-generated, sidecar-only lenient scorer, receiver-native content accuracy rises from `0.214` to `0.870` on 500 items and from `0.210` to `0.840` on the frozen first 200. Thus prompt/output-format mismatch explains most of the observed `0.21-0.27` scores. It does not explain the entire gap to `0.965`; the remaining content gap is consistent with a different reasoning/thinking or sampling protocol, a different population, or an erroneous/unrelated target.

Do not optimize maps against `0.965` until its original 200-row evidence and protocol are recovered or the target is explicitly rebaselined under the frozen executable contract.

## Frozen executable semantics

From `configs/evals/frozen_parity_20261122.toml`:

- Eval: `parity_math500@off`
- Benchmark: `math500`
- Requested population: `n = 500`
- Mode/format: generated chat
- Thinking: off
- Sampling: `nothink`
- First/retry budgets: 4096 / 16384
- Prompt context: `{problem}`
- Prompt question: `Solve the problem above. Put your final answer within \boxed{}.`
- Scorer: `math500`
- `score_after_think = false`

From `campaigns/frozen_scoring_parity_20261122/item-lock.json`:

- Locked rows: 500 of 500 requested
- Skipped: 0
- Item digest: `007a50a310123d5c7dc2ebcf5f51563ba8bf3a1db497f75b8d1d3d781a36db8f`
- First item: `test/algebra/849.json`
- Last item: `test/intermediate_algebra/1197.json`

From `kvt/scoring/math500.py` and `math_verify_worker.py`:

- A generation must finish normally and contain a final `\boxed{...}` or `\fbox{...}`.
- The scorer extracts only the last box.
- Unboxed, looped, and out-of-budget generations score zero without mathematical verification.
- Boxed predictions are compared to the reference with `math-verify[antlr4_13_2]==0.8.0` in harness lock `9899c2d7a885` for the inspected outputs.
- `math500_lenient@v1` is a separate diagnostic side score. It may extract an unboxed final math span or number. It is not the promotion score.

## Target provenance and contract mismatch

The frozen target entry is:

- Eval ID: `parity_math500@off`
- Score: `0.965`, exactly 193/200
- Declared `n`: 200
- Provenance string: `frozen expanded competitor run`
- Frozen timestamp: `2026-11-22T05:30:00Z`

Local git history shows the target artifact first appeared in `a5535a8` on 2026-11-24. No item-level target RowLog, score RowLog, 200-item ID list, prompt digest, or scorer contract is linked from the artifact.

The current comparison is therefore mismatched in at least population size:

- Target metadata: 200 rows
- Executable scorecard cell: 500 locked rows

It may also be mismatched in thinking mode and answer extraction. Those fields are absent from the target artifact. `competitor_gap_gate.py` reads the target's score but ignores its `n` field and cannot verify scorer or protocol parity.

## Existing local-arm evidence

Canonical retry merge and exact score-sidecar joins produce:

| Arm | Strict 200 | Lenient 200 | Strict 500 | Lenient 500 |
|---|---:|---:|---:|---:|
| Receiver native `qwen3.8-27b` | 0.210 | 0.840 | 0.214 | 0.870 |
| Generic map `sup1k_s2_tok` | 0.245 | 0.835 | 0.226 | 0.852 |
| BCB map `task_bcb_t1024_qwen38_frozen` | 0.260 | 0.760 | 0.272 | unavailable for rows 201-500 in the inspected lenient sidecar |
| DevEval map `task_deveval_qwen38_frozen` | 0.220 | 0.745 | 0.218 | 0.732 |

For receiver native on all 500 locked items:

- Strict correct: 107
- Strict `no_boxed`: 391
- Strict boxed candidates: 109, of which 107 are correct
- Lenient correct: 435
- Lenient extraction sources: 383 final numbers, 109 boxes, 4 math spans, 3 phrases, 1 missing

A representative receiver-native answer correctly derives 18, then ends with `Answer: 18`, despite the prompt's boxing request. Strict scoring records `no_boxed`; lenient scoring recognizes the final number.

### Attribution of the gap

Using receiver native on 500 rows:

- Strict score: `0.214`
- Lenient content score: `0.870`
- Frozen target: `0.965`

The strict-to-lenient recovery is `+0.656`, while the strict-to-target gap is `0.751`. On this diagnostic, output-format mismatch accounts for about 87% of the numerical gap. The residual `0.095` is genuine content/protocol difference under the lenient approximation.

On the target-sized frozen prefix of 200:

- Strict: 42/200 = `0.210`
- Lenient: 168/200 = `0.840`
- Target: 193/200 = `0.965`

Even perfect boxing of the existing answers would not reach the target. It would need 25 more correct answers to tie and 26 more to strictly beat it. Therefore:

- **Why local arms appear near 0.21-0.27:** primarily strict boxing mismatch.
- **Why they still do not reach 0.965 after lenient diagnosis:** likely a reasoning/thinking or sampling/population mismatch, or a bad target. Map choice alone is not a credible explanation, because receiver native is also only `0.840` lenient on the target-sized prefix.

## Bounded legitimate experiments

These experiments preserve the frozen data and scorer. They are proposals only and should not run until compute is authorized.

### 0. Required provenance check, no generation

Before model work, require one of:

- Original 200 result rows plus strict score RowLog and header
- A manifest with exact item IDs/digest, prompt, thinking/sampling, model revision, scorer/version, and harness lock
- An explicit decision that `0.965` is aspirational rather than parity evidence

If none exists, mark the target `unverified_semantics` and do not use it as a strict promotion threshold.

### 1. Prompt-format micro-screen

Purpose: determine whether strict-format compliance can be repaired without changing reasoning.

Use a fixed 32-item subset of the locked first 200, selected deterministically before generation:

- 16 items where receiver-native existing output was lenient-correct but strict `no_boxed`
- 8 items where it was boxed and strict-correct
- 8 items where lenient scoring was wrong
- Stratify across MATH subject metadata where possible

Compare only two prompt variants with identical thinking-off sampling and budget:

- Frozen prompt
- A minimal explicit suffix such as: `End your response with exactly one final line: Final answer: \\boxed{...}`

Promotion gate:

- At least 30/32 responses contain a parseable final box
- No loss on the 8 existing boxed-correct controls
- At least 14/16 format-failure items become strict-correct
- No increase in loop/out-of-budget rate

This screen tests formatting, not mathematical ability.

### 2. Thinking/protocol factorial on the same 32 items

Only after the prompt-format arm passes, compare:

- Thinking off, frozen sampling
- Thinking on, scorer applied after a closed think block

Keep the final-box suffix identical. Do not mix prompt and thinking changes in one contrast.

Promotion gate for thinking:

- At least +4 strict-correct items over the passed formatting arm
- No more than one additional loop/out-of-budget result
- Closed-think and scored-text extraction verified on every item

If thinking does not add at least four wins on 32, a 26-win improvement on 200 is not plausible enough to justify a full run.

### 3. Math-specific map screen, only after native protocol parity

A math map is legitimate only if receiver-native under the selected prompt/thinking protocol approaches the target. Screen any math-specific map against receiver native and the generic map on the same fixed 32 items.

Promotion gate:

- Positive paired direction versus generic map
- At least +3 strict-correct versus generic
- No worse than receiver native by more than one item
- Format compliance at least 30/32

Do not use the coding-specific BCB map as the math baseline. Its lenient first-200 score is `0.760`, below generic `0.835` and native `0.840`.

## Smallest promotion screen

The smallest defensible screen is the **single fixed 32-item panel** above, reused across all contrasts.

Required stages:

1. Formatting contrast first
2. Thinking contrast only if formatting passes
3. Math-map contrast only if native protocol is credible

A candidate reaches a 200-item confirmation only if it passes every applicable 32-item gate and projects at least 194/200 strict-correct with a conservative paired lower bound above the current best protocol. The full 500-item locked cell should run only after a 200-item confirmation establishes both scorer parity and population semantics.

## Recommended contract repair

Future frozen target artifacts should bind each target to:

- Eval ID and physical eval ID
- Exact ordered item IDs and digest
- `n` and denominator
- Prompt digest
- Thinking, score-after-think, sampling, seed, and budgets
- Model revision and result key
- Scorer/version and harness lock
- Result and score RowLog hashes

Until that exists for `0.965`, report two separate facts rather than one gap:

1. Strict frozen executable score, currently best local `0.272`
2. Target-sized lenient content diagnostic, currently best local `0.840` receiver native or `0.835` generic map
