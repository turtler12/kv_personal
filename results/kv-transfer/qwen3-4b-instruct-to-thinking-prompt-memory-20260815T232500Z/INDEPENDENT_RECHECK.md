# Independent recheck

**Verdict: PASS.** A separate audit recomputed the benchmark from the raw generations, repository case suite, and public scorer without editing the artifacts.

## Verified evidence

- 160 result rows: 40 each for `target_native`, `mapped`, `direct`, and `no_context`, with no missing or extra cases.
- Public `functional_benchmark.evaluate` recomputation reproduced `functional-report.json`; the only numerical difference was one floating-point ULP in mapped continuation agreement (`0.06386497558849671` versus `0.06386497558849673`).
- Each requested arm has an 11.875% mean task score, reported as 11.9%, and a 10.0% strict pass rate with 95% Wilson interval [4.0%, 23.1%].
- Truncation rates are 87.5% native, 85.0% mapped, and 80.0% direct, corresponding to 35, 34, and 32 of 40 cases.
- Semantic recall passes 4/5 for every requested arm; all other categories pass 0/5.
- Native agreement is 62.5% on the first token for both mapped and direct. Mean continuation-token agreement is 6.386% mapped versus 3.451% direct. Exact response agreement is 0% for both.
- The no-context control scores 0.625%, reported as 0.6%, with 0% strict passes.
- All files in `SHA256SUMS` verify. The repository case suite and config match their frozen digests.
- Provenance is uniform across rows: Instruct revision `cdbee75f17c0`, Thinking revision `768f209d9ea8`, mapper digest `d30d77e8…`, BF16, SDPA, greedy decoding, and a 512-token limit.
- The Markdown graph link resolves and the PNG header is 2860×1228.

## Baseline adequacy

The floor-limit warning is supported. Native Thinking passes only 4/40 and truncates 35/40. In `exact_recall_01`, native Thinking reproduces the correct `X7Q-19v-K2` code inside an ongoing reasoning trace but reaches 512 tokens and fails the exact-output scorer. Therefore, the run verifies that prompt information is visible in all three paths, but it cannot establish an end-task-quality winner.

## Remaining verification boundary

The locally retained evidence verifies the recorded mapper digest, configuration, generations, scoring, and report. The 4.87 GB mapper file itself remains on the H100 host and is not duplicated in this result folder.

## Thinking-aware evidence supplement

A second independent audit recomputed the post-hoc answer-evidence diagnostic:
native 99.375% mean and 39/40 complete, mapped and direct 91.875% mean and
36/40 complete, and no-context 5.625% mean and 2/40 complete. Floor-normalized
retention is 92.0% by mean evidence and 91.9% by complete evidence.

The audit rated this diagnostic **PASS with caveats**. Expected-answer containment
can false-positive when a probe enumerates the answer or a long trace emits a
short string by chance. `reasoning_03` is probe-contaminated, and both no-context
complete-evidence cases are false positives. The metric is therefore an
upper-bound prompt-memory proxy, not a final-answer or instruction-following
score. The no-context arm quantifies the observed false-positive floor.
