# Preliminary source-to-competitor gap analysis

Analysis date: 2026-11-24

This is a read-only, local analysis of the mapped source arm `map:task_bcb_t1024_qwen38_frozen`. It is **not a final release scorecard**. No model execution or remote access was used.

## Pinned inputs

- Frozen competitor targets: SHA-256 `8d77ee6ee882593646a7a4b6d351d2e6a5835aceda846d067fd5efd7d5907f3c`
- Current ten-cell exact preliminary overlay spec: SHA-256 `f04adbbcf99545f36f2eae7dbd440a76c2b25e2bc2880151763eab96ad27614b`
- Current preliminary overlay repair manifest: SHA-256 `cbc3737f6ba7e1e48b7cc5c108edf307e2cf88f30ff6a8c541f14381c5002d82`
- Canonical 13-evaluation item lock: SHA-256 `481a27b7abd1ca0091baf451fe3a6bc0bf4833db4b1e67435f5a4d657ad29928`

Scores below are lock-filtered and retry-merged. External score RowLogs are joined by exact `id|pass|text_sha`; inline scores are used only for evaluations without an external scorer. Decimal arithmetic is exact over the stored JSON decimal values.

## Exact gaps

`Deficit` is `max(target - source, 0)`, matching the gap gate. The gate requires `source > target`, so equality has a displayed deficit of zero but still fails. For incomplete cells, `source` is the mean over currently scored locked items and `lower bound` treats missing items as zero. Neither is final evidence.

| Evaluation | Evidence | Scored | Source | Lower bound | Target | Delta | Deficit | Strict gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `parity_mbpp257@off` | preliminary overlay, complete | 257/257 | 0.77042801556420233463035019455252918287937743190661 | same | 0.8249027237354085 | -0.05447470817120616536964980544747081712062256809339 | 0.05447470817120616536964980544747081712062256809339 | FAIL |
| `parity_humaneval164@off` | preliminary overlay, complete | 164/164 | 0.88414634146341463414634146341463414634146341463415 | same | 0.900 | -0.01585365853658536585365853658536585365853658536585 | 0.01585365853658536585365853658536585365853658536585 | FAIL |
| `parity_bcb100@off` | preliminary overlay, complete | 100/100 | 0.55 | same | 0.550 | 0.000 | 0.000 | FAIL, equality |
| `parity_math500@off` | preliminary overlay, complete | 500/500 | 0.272 | same | 0.965 | -0.693 | 0.693 | FAIL |
| `parity_arc_chat@off` | preliminary overlay, complete | 300/300 | 0.82333333333333333333333333333333333333333333333333 | same | 0.940 | -0.11666666666666666666666666666666666666666666666667 | 0.11666666666666666666666666666666666666666666666667 | FAIL |
| `parity_contractnli300@off` | preliminary overlay, complete | 300/300 | 0.24333333333333333333333333333333333333333333333333 | same | 0.610 | -0.36666666666666666666666666666666666666666666666667 | 0.36666666666666666666666666666666666666666666666667 | FAIL |
| `parity_longhealth200@off` | preliminary overlay, complete | 200/200 | 0.28 | same | 0.760 | -0.480 | 0.480 | FAIL |
| `parity_bamboo84@off` | preliminary overlay, complete | 84/84 | 0.41666666666666666666666666666666666666666666666667 | same | 0.890 | -0.47333333333333333333333333333333333333333333333333 | 0.47333333333333333333333333333333333333333333333333 | FAIL |
| `parity_ruler200@off` | preserved snapshot, incomplete | 132/200 | 0.59520202020202020151515151515151515151515151515152 | 0.392833333333333333 | 0.846583 | -0.25138097979797979848484848484848484848484848484848 | 0.25138097979797979848484848484848484848484848484848 | FAIL/incomplete |
| `parity_mrcr200@off` | preserved snapshot, incomplete | 199/200 | 0.0 | 0.0 | 0.353561 | -0.353561 | 0.353561 | FAIL/incomplete |
| `parity_locomo200@off` | preliminary overlay, complete | 200/200 | 0.2047165210179228862 | same | 0.480421 | -0.2757044789820771138 | 0.2757044789820771138 | FAIL |
| `parity_quality200@off` | preliminary overlay, complete | 200/200 | 0.465 | same | 0.800 | -0.335 | 0.335 | FAIL |
| `parity_longbench2_200@off` | preserved snapshot, complete cell, not final overlay | 200/200 | 0.335 | same | 0.445 | -0.110 | 0.110 | FAIL |

## Gate summary

- Already strictly passing: **0/13**.
- Complete lock-exact cells available: **11/13**. Ten are in the current preliminary overlay; LongBench v2 is complete only in the preserved snapshot used here.
- Incomplete cells: **RULER** has 68 pending retry values; **MRCR** has 1 pending retry value.
- Closest cells: BigCodeBench ties and needs any positive exact improvement; HumanEval needs `>0.0158536585`; MBPP needs `>0.0544747082`.
- Largest complete deficits: MATH-500 `0.693`, LongHealth `0.480`, BAMBOO `0.473333...`, ContractNLI `0.366666...`, QuALITY `0.335`.

## Bounded highest-leverage experiments

These are proposals only. Each should use the frozen item lock, local artifacts, and a small promotion screen before any full rerun.

1. **Separate coding and math routing instead of one BCB map everywhere.** BigCodeBench is already tied, HumanEval is 2.6 additional correct items from the target, and MBPP is about 15 additional correct items short. Screen the existing coding candidates on fixed, disjoint local subsets and promote only if BCB becomes strictly positive while HumanEval and MBPP both improve. MATH-500 is 346.5 correct-equivalents short, so a coding-map micro-tune cannot plausibly close it. Test a math-specific map or routing policy independently rather than spending a full 13-cell run on the current BCB map.

2. **Run the already prepared retrieval-repair contrast on RULER, MRCR, and LoCoMo only.** These three share retrieval sensitivity and have deficits of at least `0.25138`, `0.353561`, and `0.275704`. Use the frozen dev39 screen mentioned in `LIVE_RESULTS.md`, require positive paired movement on all three, and reject regressions on a small QuALITY/LongBench v2 guard. First complete the 68 and 1 pending retries so the screen compares final cells rather than moving incomplete denominators.

3. **Cluster long-document classification/QA separately.** ContractNLI, LongHealth, BAMBOO, and QuALITY are all far below target under the BCB map. Evaluate the generic map and existing DevEval-specific map from already generated local rows where exact comparable cells exist. If neither produces a large paired gain, bound the next experiment to one long-document stage-2 data mixture and a 20 to 40 item stratified screen per benchmark. Do not launch all four full cells until at least three show positive paired direction and no guard loses more than two points.

4. **LongBench v2 needs a narrow `>0.110` gain.** Test the generic and DevEval maps on the frozen 200 only if their rows are already local and scoreable. Otherwise use a 40-item length/category-stratified screen, promote only with at least five additional correct-equivalents and no RULER/LoCoMo regression.

5. **Treat ARC as a medium gap, not a near-pass.** The `0.116666...` deficit is 36 additional correct answers on 300 items. A bounded option-calibration or task-routing contrast is more appropriate than retry-budget tuning because the current exact cell is complete.

No final scorecard should be emitted from this analysis. The preliminary overlay and preserved snapshot have different evidence status, and two cells remain incomplete.
