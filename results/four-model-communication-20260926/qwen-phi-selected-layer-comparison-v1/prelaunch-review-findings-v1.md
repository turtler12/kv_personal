# Pre-launch review findings

Reviewer: `/root/local_probe_review`. No bundle was uploaded and no GPU experiment was launched when these findings were reported.

- Medium: the data preparation recorded training/runtime seed 2026100112 although the prospective plan and producer required 2026100111. Initialization intentionally uses 2026100112. Preserve the superseded data/code in `rejected-runtime-seed-v1`; separate and validate all seed fields and retain identical cases/order/renders.
- High: `build_fp16_runtime` initially handled constructor exceptions but left alias/dtype postcondition exceptions outside its cleanup boundary. Those failures could retain a constructed CUDA runtime. Constructor and postconditions must share the same cleanup boundary and preserve the primary exception.
- High: the proposed builder initially sourced the historical Phi-to-Granite `fresh_adapter_init.py`. Its hardcoded 32×6144→40×2048 geometry and parameter count were incompatible with Qwen-to-Phi 36×2048→32×6144. Stage a study-local initializer with the correct geometry, parameter count and proof schema; verify the real pair-alignment boundary rather than bypassing it with mocks.

These are pre-launch implementation/provenance failures, not scientific results. Review must confirm their fixes and the complete staged bundle before launch. All prior scientific failures and fixed quality gates remain unchanged.

## Frozen candidate-v1 comparator review

Reviewer: `/root/rank4_comparator`. Protocol SHA256 `48de0dd6d667b6e9cd91d47772c863034a61af577c05ad0c449e0303f590c37d`; the candidate remains preserved and unuploaded.

- High: the planned mean control comparisons were absent from the decision. A hostile example with 20 per-case wins and 12 extreme control values produced false support despite the control mean beating mapped output.
- High: initialization replay omitted full paired-capture declarations/proofs and numerical evidence hashes, so the matched 16-input and 32-layer contracts were incompletely checked.
- High: terminal closure omitted successful supervisor exit and RUN/WORK protocol, PID and ordering crosslinks. The actual producer's terminal marker is `WORK-COMPLETE.json`, not a nonexistent `DONE.json`.
- High: independent data-readiness bindings were incompletely crosslinked to staged cases, preparation, TRAIN captures, exclusions and initializer cohort.

Required repairs apply prospectively before any training/evaluation; gates and cohort identities are retained. Unit tests and CPU preflight passing do not override these independent findings.
