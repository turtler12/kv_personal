# Memory4 scorer review

Review scope: `score-multiquery-memory4-run.py` and
`test-score-multiquery-memory4.py`. This was a read-only review of the scorer
and tests; neither file was modified.

Verdict: no promotion or provenance blocker found.

The scorer binds all three memory4 implementation sources through the same
chain: the launch record binds the v4 amendment hash, the amendment supplies
the frozen `mesh_adapter.py`, `mesh_architectures.py`, and `mesh_campaign.py`
hashes, the run config must contain those exact hashes, and every copied
`execution-mesh_*.py` file is rehashed. The result repeats all three hashes.
The tests independently alter the amendment, config, and execution copy for
each source and require rejection.

The development gates are unchanged from the memory3 scorer. A direct diff
shows only memory4 path/schema changes, the stronger amendment flags, the
added architecture-source binding, and its result field. Thresholds still
come from the frozen hypothesis and require all three existing conditions:
native-regression retention, mean natural-NLL retention, and the minimum count
of paired natural-document improvements. Row inventories, summaries, finite
values, 64-token natural scoring, and suffix-only receiver traces are
recomputed and checked before a checkpoint can be eligible.

An incomplete run can report which observed checkpoints currently meet the
screen, but `promotion_candidate_step` remains `null` and its decision remains
`continue current schedule` until `DONE.json` exists and the complete scheduled
evaluation sequence is present. Any `FAILED.json` causes rejection. A completed
run also validates every scheduled checkpoint's step, uncertified state,
identities, artifact fingerprints, case and capture lineage, parent checkpoint,
execution-source provenance, supervision mode, and multiquery objective.
Even a completed passing run remains `quality_certified: false` and is described
as requiring independent protocol-v2 qualification.

The completion decision is artifact-based: `DONE.json` is the completion
authority, rather than an operating-system process-liveness check. This matches
the existing campaign contract and does not allow an ordinarily active run
without `DONE.json` to produce a promotion candidate.

Existing scorer evidence reports 19 tests passed, Ruff clean, and Pyright with
zero errors. The focused tests cover active-run refusal, failed-run refusal,
complete-schedule requirements, all-three-source tampering, launch/amendment
binding, checkpoint provenance, non-finite values, inventory changes, and
source-only trace changes.
