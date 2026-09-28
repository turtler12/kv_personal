# Alignment latency optimization

The four requested optimizations are implemented as opt-in modules. The active
Qwen-to-Phi training run and all archived experiment sources remain unchanged.

- `cross_family_alignment_fast.py` sweeps character intervals, builds only real
  overlaps, and applies them with deterministic grouped weighted gathers.
- `mesh_alignment_fast.py` directly builds semantic-region alignment for native
  model templates and supplies sparse mapping wrappers for both adapter versions.
- `cross_family_preprocessing.py` caches immutable token IDs/offsets and alignment
  plans with prefix/tokenizer/version identities and bounded payload storage.
  On a cold miss, source tokenization completes first; a persistent CPU worker
  prepares the target while the caller runs source prefill. Cache hits still
  execute source prefill, so they do not represent resident-source KV handoff.
- `cross_family_fast_pipeline.py` integrates preparation, source prefill, pooling,
  the unchanged translator, and suffix-only receiver execution. It supports
  mapped, source-zero and target-zero controls; wrong-source uses its own prefix.

Run CPU verification from the repository root:

```sh
OMP_NUM_THREADS=1 PYTHONPATH=research research/kv-transfer/.venv/bin/python -m pytest research/tests/real_kv_transfer/test_cross_family_alignment_fast.py research/tests/real_kv_transfer/test_mesh_alignment_fast.py research/tests/real_kv_transfer/test_cross_family_preprocessing.py research/tests/real_kv_transfer/test_cross_family_fast_pipeline.py -q
```

`cpu-results.json` contains raw repeated measurements and code/input bindings;
earlier results are preserved separately. Construction is much faster, while
isolated sparse CPU pooling has not shown a reliable speed advantage. Metadata
cache results include defensive copy-out and explicitly account tensor payload,
not process RSS. Measurements share the host with the existing GPU training job.

`PLAN.md` freezes five fair timing arms and preservation gates for the original
192 short held-out cases and 64 length probes. The GPU benchmark is queued behind
the existing sole MPS job; follow `CONTINUATION.md` for readiness and launch state.
CPU numerical checks are not real-model quality certification. The historical
long-prefix result remains 11/16, and the four-model mesh remains 0/48 qualified.
