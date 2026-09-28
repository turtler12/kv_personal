# Cache alignment optimization, 2026-09-28

The user explicitly requests direct sparse overlap construction, sparse application,
reusable prefix preprocessing, and CPU preparation overlapped with source prefill.
The objective is lower measured latency while preserving receiver behavior and all
existing quality requirements. This work complements the ongoing four-model task;
it does not replace its unqualified routes or redefine their quality gates.

## Boundaries

- Preserve the active memory4 Qwen-to-Phi training implementation and its frozen
  execution copies. Add opt-in modules and new tests; do not change existing mesh
  or cross-family modules, checkpoints, protocols, or archived experiment files.
- One MPS model job at a time. PID24431 and monitor24476 currently own that lane.
  CPU tests use small tensors/models and bounded threading; real-model GPU latency
  and answer comparisons wait for a free lane. No private-source upload or alternate
  transport while the existing remote authorization remains pending.
- Keep source-only receiver execution, native references, fixed-geometry source-zero
  and wrong-source controls. Never reuse a cache across different prefix identities.
- No retraining, changed pooling rule, dropped edges, approximate matching, changed
  prefix rendering, or lower precision inside this numerical optimization experiment.

## Implementation lanes

1. New `cross_family_alignment_fast.py`: interval-sweep overlap construction with
   duplicate-span sharing, strict coverage, and ordinal zero-width special handling
   equivalent to the frozen dense helper. Sorted sparse edges and bounded-memory
   weighted gathering replace dense pooling. Test before implementation against
   the existing helper, including output and input-gradient comparisons.
2. New `mesh_alignment_fast.py`: build existing mesh AlignmentPlan directly from
   semantic/native-wrapper geometry, preserving nearest fallbacks, added-token
   anchors, edge ordering and eight geometry features. The dense reference remains
   unchanged. Test weights, indices, geometry, adapter outputs and gradients.
3. New preprocessing/session module: bounded prefix metadata cache keyed by prefix,
   frozen source/target tokenizer identities, renderer and alignment versions.
   Store source/target IDs, spans and sparse plan. Reuse plans across queries/layers;
   expose sequential and background CPU preparation schedules using the same math.
   Source prefill stays on the caller/device thread. Propagate worker errors and
   close worker resources. Do not cache mutable recipient decode state.
4. New CPU benchmark and GPU comparison runners with frozen protocol and hashes.
   Record separate construction/application/cache-hit/cold-pipeline/warm-handoff
   timings. A warm metadata hit does not imply a warm source KV cache. A resident
   source-cache handoff must actually use existing source content, not subtract a
   measured stage arithmetically.

## Verification and acceptance

Before changing a default, require all of:

- Structural checks demonstrate no target-by-source dense allocation or call to
  the dense reference in optimized construction/application.
- Exact edge identity and compatible validation behavior; weight/geometry numerical
  comparison against the dense reference with explicit dtype-aware tolerances.
  Initial FP32 tensor tolerance: rtol 1e-5, atol 1e-6, with max differences reported.
  Test merge/split, duplicate spans, Unicode, whitespace, empty/special offsets,
  native wrappers, crossing regions, fallback/tie cases, invalid geometry, and
  multiple layers/heads/features. Preserve gradients where applicable.
- Cache hits are correct; prefix/tokenizer/renderer/alignment changes invalidate;
  eviction is bounded. Sequential and overlapped schedules produce the same plan
  and tensor outputs; test thread failures and resource cleanup.
- Small real CPU receiver tests compare cache and suffix logits, top-1 and greedy
  token sequences. These are numerical regression tests, not model-quality proof.
- Real-model evaluation compares the frozen TinyLlama-to-Qwen v8 dense baseline and
  optimized paths on the original 192-case short held-out panel and all 64 frozen
  length probes. Retain native/source-zero/wrong-source references. Require identical
  answer/EOS outcomes and no lost native-correct cases relative to the frozen mapper;
  record full logits, cache errors and first-token KL. Initial paired first-logit
  tolerance is max abs <=0.05, KL <=1e-5; any threshold failure is preserved, diagnosed,
  and not hidden by answer agreement or by post-hoc tolerance changes.
- End-to-end timings use resident models, synchronization only at whole-pipeline
  boundaries for overlap comparisons, excluded warmups, balanced/interleaved paired
  order, and raw samples. Stage-synchronized diagnostics are reported separately.
  Cold and warm conditions include all work specified by their cache state.
- CPU construction target: >=5x median reduction at ~1024 target tokens. Real-model
  speed acceptance: paired median cold-pipeline latency ratio <0.95 vs dense at each
  256/512/1024 bucket while the paired preservation gates pass. Overlap is enabled
  only if it improves measured latency without changing outputs.

Maintaining the original mapper's outputs is preservation, not a claim that its
long-context accuracy is good. The existing 11/16 long-prefix diagnostic remains
unqualified unless separate quality work improves it. Mesh qualification stays0/48
until its predeclared protocol-v2 gates actually pass.

## Execution order

### Integration contract (design-review repair, before integration)

The independent critic identified missing accumulation/cache/timing contracts.
Those findings are accepted and resolved as follows. Prior rejection is retained
in DESIGN-REVIEW.md; no GPU/default promotion follows from this amendment.

- SparseTokenAlignment has target_index/source_index int64, weight FP32 and
  source/target sizes. Canonical edges are unique pairs sorted by target then source.
  apply_alignment accepts [..., S, F], returns [..., T, F] on the feature device and
  in the feature dtype, retains autograd, and supports empty shapes. Grouped
  ordered gather/reduce uses bounded temporary storage and no atomic scatter.
  FP32 mathematical equivalence is tolerance-tested, not claimed bitwise against
  GEMM. v1 optimizes overlap only; a right-edge request fails closed.
- Mesh coalesces contributions in reference input order with FP32 arithmetic,
  normalizes the coalesced row, preserves original first-item fallback ties and
  stable geometry occurrence ties. New sparse_map_content/layers wrappers own
  the no-dense DirectedAdapter path; position-aware execution reuses its existing
  sparse application. Neither frozen adapter entry point changes.
- Root owns cross_family_preprocessing.py and tests. PrefixPreprocessor encodes
  the source synchronously, then submits target encoding + CPU plan construction
  to its one persistent worker. The source-prefill callback receives immutable
  source-ID tuples immediately and runs on the caller/device thread. Only then
  does the caller join the preparation future. Worker code never touches a GPU.
  Sequential mode performs preparation before callback; metadata hits perform
  neither tokenization nor worker scheduling. Hits still run source prefill.
- The session is deliberately single-caller: simultaneous operations, including
  close while another operation is pending, fail before mutation. Independent
  sessions permit independent callers. Failure drains/cancels outstanding worker
  work, inserts no cache entry, and can be retried. close releases its persistent
  worker. Returned metadata uses immutable tuples and cloned tensor buffers;
  callers cannot mutate the internal LRU. Entry and accounted-payload byte caps
  bound memory. Prefix text hash, frozen tokenizer artifact fingerprints, fixed
  tokenization flags, renderer/schema, and alignment version/mode form identity.
  Different source prefixes cannot collide merely because geometry matches.
- Fair pipeline arms are dense-sequential-cold, sparse-sequential-cold,
  sparse-overlap-cold, dense-metadata-hit, sparse-metadata-hit. The same persistent
  executor and thread limits apply. Cold caches are cleared outside timing; warm
  caches populated outside timing in both dense and sparse arms. Copy-out/device
  plan preparation is included. All arms include actual source model prefill.
  Resident-source content, if evaluated, is a separately named arm that executes
  a real stored-content handoff. No stage duration is subtracted to simulate it.
- Paired checks require per-case generated token IDs, EOS, answer and all controls
  equal to dense. KL is KL(p_dense || p_optimized) using FP32 log_softmax over the
  first suffix final-position logits. Report raw/aligned source content and mapped
  target content max/RMS error plus recipient logits. Retain native, no-context,
  target-zero, source-zero and wrong-source where the frozen protocol defines them.
  All old cases/checkpoints/tokenizers/archive hashes and new-code hashes bind the
  benchmark. Pipeline timers synchronize only at boundaries; stage diagnostics
  cannot be used to claim CPU/GPU overlap benefits.

Record independent design review; run existing relevant CPU tests; implement and
test the two independent alignment lanes plus the session integration; benchmark
CPU costs and validate receiver numerics; review final code and artifacts. Prepare
the real-model benchmark without launching a second MPS job. At the next free GPU
slot, run the frozen paired benchmark, score all gates, preserve failures, and make
the next evidence-supported improvement. Keep the ongoing full training and its
scheduled quality scoring intact throughout.
