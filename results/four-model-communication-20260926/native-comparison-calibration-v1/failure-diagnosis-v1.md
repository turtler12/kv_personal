# Native comparison calibration failure diagnosis v1

## Scope and evidence

This is a read-only diagnosis of the complete 144-direction calibration in
`retrieved-completion-v1/run-v1`. It joins `measurements.jsonl` to the frozen 72
cases in `calibration-v1.json`. It does not change labels, remove cases, lower a
gate, authorize training, or turn calibration data into quality evidence.

## Direct observations

- No layout qualified. Exact answer plus EOS was **29/48 reference**, **29/48
  sections**, and **24/48 table**, against the frozen 44/48 floor. The 8/16/32
  row strata were respectively reference **11/13/5**, sections **12/11/6**, and
  table **11/9/4**, each below the frozen 14/16 stratum floor.
- Length was the dominant observed stratum: pooled exactness was **34/48 at 8
  rows**, **33/48 at 16 rows**, and **15/48 at 32 rows**. Median teacher NLL was
  approximately **0.00009**, **0.0114**, and **1.0737** in those strata.
- The failure was the answer decision rather than EOS handling. Teacher-forced
  EOS was the argmax in **144/144** directions. `teacher_exact_eos`, bounded
  greedy exact-answer, and the combined exact flag agreed row-for-row at
  **82/144**. The gold first token remained in teacher top-5 in **127/144**
  directions, including **45/62** failures.
- Decoding terminated in **140/144** directions. The four nonterminated rows
  were all reference-layout 32-row cases and emitted record-key-like strings;
  all four already failed the teacher answer decision, so termination did not
  turn an otherwise correct direction into a failure.
- Among the 29 wrong 8- or 16-row directions, every decoded response was still
  one of the eight eligible colors. **20/29** selected the second-highest
  eligible score (11/14 wrong at 8 rows and 9/15 wrong at 16 rows). At 32 rows,
  29/33 wrong outputs were eligible colors, spread across ranks 2 through 8;
  four were record-key-like strings.
- Context rows had numerically larger scores than eligible rows, and their
  maximum color was always `umber`. For 16- and 32-row directions, only
  **7/48** and **13/48** outputs were `umber`; among failures the counts were
  **1/15** and **11/33**. Because `umber` is also one of the eight eligible
  colors, this is not evidence that the recipient consistently selected the
  context maximum.
- The counterfactual label differs from the original label in every semantic
  pair, but the decoded response changed in only **57/72** paired
  layout/semantic comparisons. Exactness was **48/72 original** versus **34/72
  counterfactual**. Only 8 of the 62 wrong answers equaled the opposite
  variant's label, so simple persistence of the original answer explains little
  of the error.
- Layout affected individual outcomes but did not solve the task. Across the 48
  matched directions, decoded responses agreed for reference/sections in 31,
  reference/table in 30, and sections/table in 34. The three layouts had only
  24, 23, and 21 jointly exact directions for those respective comparisons.
- Label replay found **0/144** errors: each declared answer is the unique
  maximum among exactly eight eligible records in the corresponding frozen
  original or counterfactual record set. Thus the observed pattern does not
  warrant a label repair.

Concrete examples illustrate both format sensitivity and the common ranking
error. For semantic pair `08-00` original (gold `amber`), sections returned the
correct `amber`, while reference and table returned `peach`. For `16-00`
original (gold `amber`), all three layouts returned `coral`. For `32-03`
original (gold `ivory`), reference emitted a record-like key and sections/table
returned `umber`.

## Interpretation

The strongest evidence is that the frozen recipient often recognizes the
answer vocabulary and completes EOS correctly but does not reliably identify
the largest eligible score. The second-place concentration at 8 and 16 rows,
the top-5 coverage, and the sharp 32-row degradation support a ranking/search
limitation. They do not identify whether the cause is numeric comparison,
attention over many similar records, or instruction following. The modest
`umber` excess at 32 rows is compatible with context interference, but it is not
specific enough to establish that mechanism. The original/counterfactual
asymmetry is descriptive; the current evidence does not isolate its cause.

## Smallest clean next preflight

Run a new native-only, outcome-blind preflight on fresh identities with one
layout: place the same eight eligible records in descending score order inside
an explicit eligible section, followed by a separately marked context section.
Do not add the answer, a rank label, or a derived winner marker. Use fresh
scores, keys, documents, and cases; retain all 24 semantic pairs, both variants,
and the 8/16/32 balance. Freeze the same **44/48 overall** and **14/16 per-row-
count** floors before execution, measure every direction, and stop if either
floor fails.

This probe changes only presentation order, directly testing whether the
recipient can use a salient first eligible row when the expensive numeric
search is removed. A pass would justify generating a separate fresh full cohort
with that layout and repeating the native preflight before any training. A fail
would argue against further comparison-template tuning for this recipient. The
current calibration cohort remains retired and cannot be reused for training,
selection, or quality certification.
