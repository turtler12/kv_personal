# Qwen-to-Phi fixed multisource TRAIN probe

This diagnostic asks one bounded question: does the fixed normalized-depth source
layer contain complementary linear information after the accepted
primary-monotone source layer and layer-zero anchor are already present?  It does
not train or load either model, update an adapter, inspect a fresh DEV cohort, or
support a quality, routing, promotion, or generalization claim.

The inputs are the 128 already exposed TRAIN documents from the accepted GH200
layer-correspondence audit.  Their frozen split remains 32 FIT, 32 SELECTION, and
64 VALIDATION documents, with exactly eight probe positions per document.  The
cached `samples/*.pt` tensors stay on the GH200 host; no tensor is uploaded or
downloaded.  VALIDATION is held out inside this computation, but it was exposed
by the earlier audit, so it is not an independent confirmation cohort.

For target layer `t`, the exact baseline kernel uses the distinct source layers
`{primary_monotone[t], 0}`.  The treatment adds
`normalized_depth[t]`, deduplicating layer IDs before constructing the kernel.
Every source-layer feature is the accepted audit's aligned combined K+V vector
(2048 values: 1024 K followed by 1024 V); the companion null rotates that whole
combined vector.  Targets remain 6144-value combined K+V rows and are scored as
separate 3072-value K and V halves.
The maps differ in a way that adds a layer for exactly 25 targets
`[3,4,5,6,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,28,29,30]`.
The other seven targets `[0,1,2,7,8,27,31]` are untreated exact-replay checks;
target zero specifically deduplicates depth layer zero against the anchor.

Each source layer is centered and scaled from FIT rows only.  The linear kernel
for a set of layers is the sum of those standardized layer kernels.  Ridge is
fixed at `0.01 * mean(diagonal(K_fit))`, matching the accepted audit.  Target
centering also uses FIT rows only.  K and V are scored separately with
article-macro variance-weighted held-out R2.  SELECTION contains no search: it is
an inner replication.  The final fit is recomputed once on FIT+SELECTION and
evaluated once on VALIDATION.  A fixed within-document one-position rotation is
applied only to the added companion layer for the negative control.

The result is `MULTISOURCE_PROBE_SUPPORTED` only when both SELECTION and
VALIDATION satisfy every condition:

1. Across the 25 treated targets, mean treatment-minus-baseline R2 is at least
   0.02 separately for K and V.
2. At least 16 of 25 treated targets improve strictly on both K and V.
3. The paired-document bootstrap 95% lower bound for the equal-weight K/V delta,
   averaged across treated targets, is strictly positive (10,000 samples, seed
   2026100203).
4. Mean treatment-minus-shuffled-companion R2 is at least 0.02 separately for K
   and V.
5. All seven untreated targets reproduce the baseline exactly within 1e-10 for
   K, V, and per-document scores.

Any failure yields `MULTISOURCE_PROBE_NOT_SUPPORTED`.  All publication flags
remain false for every outcome.  The probe may justify a later prospective
matched architecture experiment; it cannot select or adopt an adapter.

Before interpreting either split, the implementation must reproduce the frozen
single-layer audit baseline for all 32 targets: per-target and per-document K/V
R2 and source-layer ridge lambdas must match within 1e-10 on SELECTION and
VALIDATION.  This is an execution-validity requirement, not a scientific gate.

The run uses the original GH200 GPU UUID, protected PID 25085, persistent lock
device 64769/inode 19190451, at least 50 GiB free, a 44 GiB allocator limit, and
the accepted process ceiling.  Only the scoped process may be signaled.  Runtime
is bounded at 1,800 seconds after admission.  Cleanup must report zero allocated
and reserved CUDA bytes.
