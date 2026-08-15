# Independent execution recheck

**Rechecked:** 2026-08-15 UTC  
**Verdict:** verified with one non-blocking provenance limitation.

## Acceptance evidence

- The first retained campaign rows assign Instruct-to-Thinking to GPU 0 and Thinking-to-Instruct to GPU 1.
- Their first launch timestamps are `2026-08-15T05:32:16.827431+00:00` and `2026-08-15T05:32:16.827408+00:00`, a 23-microsecond skew. This independently confirms concurrent launch rather than sequential reuse of one GPU.
- Both arms passed doctor, stage0, smoke, controls, capture, and fit. Their evaluation artifacts are complete but their stage verdicts are `passed: false`, which is the expected scientific quality failure rather than an execution failure.
- The resumed launchers recorded explicit skips for every completed prerequisite, including `existing complete evaluation artifacts`. They did not recompute the costly primary evaluation.
- Both forced-replay artifacts report `status: complete`, `completed_samples: 28`, and `expected_samples: 28` for ranks 1, 2, 4, and 8. Both strict-gate and judged-quality artifacts are complete.
- The terminal campaign rows are `2026-08-15T06:43:00.716391+00:00` and `2026-08-15T06:43:04.232832+00:00`.
- All 67 pre-existing entries in `SHA256SUMS` passed before this note was added. The manifest now also covers this recheck note.
- A terminal remote check found no campaign processes. Both NVIDIA H100 80GB GPUs reported 0 MiB used and 81,080 MiB free.

## Resume anomaly assessment

Each ledger contains two closely spaced resume `campaign started` rows. This came from a duplicate resume launch. The redundant process pair was stopped before it could repeat GPU work. The surviving pair reused completed stage artifacts, finished the 28-sample replay, and wrote one terminal completion per arm. The duplicate rows are preserved rather than rewritten. They are operational noise, not evidence of duplicate scientific samples or altered metrics.

## Provenance limitation

The generated `run_manifest.json` files contain `environment.git_revision: null`. This weakens single-file provenance and should be fixed in future launchers. It does not block reconstruction of this campaign because the retained evidence triangulates the deployed revisions:

- initial frozen paths identify deployment `69b1708` and record both config and protocol hashes;
- resume frozen paths identify deployment `e386d55` and record amended hashes;
- `repro/final-code-commit.txt` pins `f7acebd5b3153325d11d298a28d922a1263b3854` for the strict-gate/final launcher;
- exact frozen configs and protocol are retained under `repro/`;
- the result commit `d10b303` is an ancestor of the independently audited snapshot commit `768e226`.

The follow-through patch now resolves Git from the pipeline module's checkout rather than from the launcher's process working directory, with regression coverage that changes the process directory before capture. This cannot retroactively populate the two original manifests, so their limitation remains disclosed here. Future campaigns will retain the revision whenever the loaded module belongs to a Git checkout.

## Independent conclusion

The claim under review is supported: both ordered sibling directions ran concurrently on separate H100s, resumed without recomputing completed primary work, retained their intermediate and terminal evidence, and ended in reproducible strict NO-GO outcomes.
