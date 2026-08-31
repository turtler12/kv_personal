# B2 final report

> **BLOCKED TEMPLATE, NOT A RESULT.** This file must not be finalized until `analyze.py` accepts every mandatory strict-final artifact. Existing preliminary measurements are intentionally not presented as final evidence.

## Required inputs

- `followups/4b-quality-repair/strict-final-confirmation/repair32-quality-strict128.json`
- `schedule-selection/summary.json`
- `repair32-${selected_candidate}-long-r3.json` and its `-target-nll.json`
- Selection runs for repair tokens 8, 16, 32, and 64, plus repair fraction 0.5
- Existing no-repair final confirmation when present, and prompt manifests

## Final report structure

When the required data exist, finalize this template from `summary.json` without manually invented values.

1. **Scope and claim boundary.** State that fixed-width task quality and long-context timing use separate datasets and are not pooled.
2. **Task quality.** Report strict-final native-source, mapped, and native-target accuracy and the repair-token curve.
3. **Long-context performance.** Report prompt-paired latency speedups and prompt-cluster bootstrap CIs.
4. **Exactness and acceptance.** Give exact/content overlap against both native endpoints. Label acceptance as **approximate mapped-verifier agreement**, not task accuracy or native equivalence.
5. **Negative results.** Preserve null, slower, lower-quality, and non-exact outcomes.
6. **Scale-up.** Describe only measured scale-up evidence, keeping model size, precision, prompt set, and context length explicit.
7. **Limitations.** Include sample size, selection history, sequential execution, NLL limitations, dataset separation, and lack of fresh GPU reruns.
8. **Requirement-to-check matrix.** Map each requirement to analyzer/validator evidence and pass/fail status.
9. **Provenance.** Include SHA-256 for every consumed artifact.

## Generation

```bash
python3 analyze.py
python3 make_figures.py
python3 validate.py
```

Until those commands succeed, `summary.json`, figures, and numerical final claims must be treated as absent.
