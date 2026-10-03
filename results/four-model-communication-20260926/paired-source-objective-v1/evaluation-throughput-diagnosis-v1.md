# Evaluation throughput diagnosis

Read-only investigation by `/root/length_curriculum_data`, based on the completed parent and control evaluations in `retrieved-evaluation-v2/`. No model execution, code changes, or new benchmark occurred. These findings concern evaluation throughput, not serving latency or model quality.

## Measured from recorded timestamps and counts

- Parent and control monitor wall times: 2,780.394 and 2,799.834 seconds.
- Model loading: about 32.14 and 32.22 seconds; loaded model through last case: 2,726.40 and 2,745.84 seconds. Final scoring, frozen-state checks, and cleanup: about 11.65 and 11.49 seconds.
- Each run contains 384 rows across 32 cases, 1,216 forward-domain batches, and 1,920 physical-call cleanup events. Mean case time is about 86 seconds; duration correlates with target-prefix length (Pearson r about 0.94).
- Attribution using the frozen 60-cleanup-events-per-case order (each phase includes its computation AND cleanup): zero-target about 582–586 seconds; split-native 517–520; mapped 515–519; source-zero 514–517; artifact conversion 181–183; adapter mapping 170–171; native prefill 105; full-native 75; no-context 68–69.
- Zero-target generation performs 2,176 recipient forwards per run because its 64 generations generally reach the unchanged 32-token cap.

## Interpretation and limits

The dominant loop combines actual teacher-scoring/autoregressive work with repeated cache reconstruction, verification, and cleanup. `CacheArtifact.new_cache` rehashes immutable CPU keys/values, copies every layer to CUDA, and hashes the CUDA prefix; prefix verification runs again after execution (`counterfactual-logit-diagnostic/runtime_cache.py`, around lines 667–685 and 720–744). Teacher scoring and generation each trigger cleanup (`runtime_measure.py`, around lines 254–273 and 336–355), with additional cleanup after artifact conversion and each row (`pair_evaluate.py`, around lines 393–412). CUDA cleanup includes three garbage collections, two synchronizations, cuBLAS-workspace clearing, allocator-cache clearing, and telemetry (`cuda_device.py`, around lines 628–647).

Cleanup duration cannot be isolated from the saved timestamps: timestamps are emitted after cleanup, so a typical one-second gap includes the intervening operation. Do not multiply that gap by 1,920 and claim it measures pure cleanup cost. The stable parent/control durations and strong length correlation suggest the overhead is not specific to one checkpoint.

## Candidates for a separate future implementation

1. Coalesce cleanup at row boundaries or bounded memory checkpoints, preserving per-forward traces, peak/process ceilings, strict final zero allocations, and all 384 row validations. Validate complete raw-row/score parity and frozen manifests against the current runtime before adoption.
2. Keep an immutable GPU prefix template per physical row and create independent device caches from it. Preserve fresh identities and before/after prefix hashes; prove the existing allocator/process limits and complete numerical parity before adoption.
3. Only if still necessary, batch the two teacher scores per row while keeping generation unchanged. Kernel selection may change numerics, so preregister and check parity before adoption.

Do not modify the running sensitivity evaluation, shorten zero-target generation, reduce cases, remove physical source-zero controls, or loosen the frozen quality gates. These are proposals; no speedup from them has been demonstrated.
