# Independent implementation review

Native reviewer `/root/alignment_opt_review` approved the four opt-in core modules
after fixes, with 57 focused CPU tests and randomized dense-reference comparisons.

Approved SHA256:

- cross_family_alignment_fast.py: 112e25621400919c1a8bbd1d37f13d37ff84c8191d3c7385f413e03c3e8f8bf2
- cross_family_preprocessing.py: 8d2c3cda88936532a31da7cb2b50f605ba1498fef2339559c477f52cba6a78aa
- cross_family_fast_pipeline.py: 83a595f509f4ab5bb0932a697b16f692f712ccf51628d76657cb144fbab04179
- mesh_alignment_fast.py: b127e1fc76371210579f5f64a0e4f282bc7df678c18819c397b8f4c876393a94

Repairs retained in tests: account degree-bucket index buffers in cache payload
bounds; place automatically built bucket tensors on the plan device; defensively
copy cached grouping buffers without rebuilding them. Cache identity includes
both immutable tokenizer fingerprints, text, rendering/version and alignment mode.
Concurrent session operations fail before mutation. Worker exceptions are drained
and propagated. Tests establish target plan construction can overlap the caller's
source-prefill callback, and that receiver calls contain suffix IDs only.

Grouped gathers preserve canonical within-row edge order and write unique output
rows. Equivalence with dense GEMM is numerical, not bitwise. Random stress checks
covered 1,000 offset cases and 500 mesh geometries. No model-quality conclusion
follows from these checks.

The reviewer separately rejected the initial GPU benchmark scaffold, identifying
historical baseline labels, unstable KL, weak row cardinality/trace checks,
retained GPU evidence across arms, missing peer exclusion, and missing historical
per-case parity. Its repair/review is separate from this core approval. GPU
execution, end-to-end speed and real-model answer preservation remain pending.

Final benchmark review: APPROVED after repairs at benchmark SHA
350be81ab00ec7fc712b9b310f7432d083bfd6fb23364fdb440b7963d06fb491 and test SHA
480df83f3eebcdf0c141c824dcaea951a2ddfb27d3f74ef18cf24d97b602a0b8.
Eight benchmark tests passed. Reviewer executed120fake CPU rows and a forced
second-preprocessor-construction failure, verifying cleanup and success/failure
markers. Separate cross-process verification blocked a second output while the
first held the shared lock, then allowed acquisition after release. Live dense
alignment is bound/snapshotted; source BF16 and all runtime arguments are checked.
This approves benchmark readiness, not any unexecuted GPU or quality result.
