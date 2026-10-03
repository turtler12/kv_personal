# Qwen-to-Phi supervised initialization receiver study

## Prospective question

Does target-aware initialization of the existing rank-256 encoders and decoder
improve the trained receiver's held-out behavior, compared with its current
random-encoder initialization? This is an initialization intervention, not a
test that 256 dimensions are intrinsically sufficient or insufficient.

The accepted latent diagnostic found outer article-macro R² of approximately
K=.396/V=.140 for aligned raw features, versus K=-.111/V=-.477 for the trained
latent and K=-.156/V=-.512 for a random 256-dimensional projection. These were
historically exposed TRAIN documents, with unequal effective model capacity;
the result does not establish functional quality. The current initializer fits
only the decoder after random primary/anchor and companion projections. This
study changes that starting point while preserving the receiver architecture.

## Fixed comparison and data

The reference is the saved, accepted 2048-update multisource endpoint at
SHA-256 `24cf1dcaae711e80de9e7e2485c03ab7521b8e18ca67f93d6ddcaae3cbd22bd5`.
Reuse it without retraining. Its experiment protocol is
`98df90e88c43feb41322560bba31739d753fbf202ea21e28da9fbb1eace83d98` and its
accepted physical closure is
`f959ec4d928e1b889ae82f48b9db64a2ef98d8c20f77cd1fd1a8b53d807f645e`.

Train one fresh treatment endpoint of the same multisource adapter class:
36 source layers, 32 target layers, source width 2048, target width 6144,
rank 256, residual rank 64, and 110,444,544 trainable parameters. Keep the same
primary, anchor, companion, and treated-layer maps. Initialize on the same
16 TRAIN documents and exactly 6,491 aligned positions; preserve case order,
normalization statistics, sparse alignment, model versions, and native
FP16-load to FP32-execution Phi domain. Reuse the same 2048 TRAIN captures
in place and retain their accepted provenance. No cache tensor transport.

Before GPU execution, freeze a fresh 64-document DEV cohort: 32 documents per
approximately-256 and approximately-512 prefix bucket, eight per length
quartile, following the existing deterministic selector with seed 2026100208.
Exclude all articles
exposed by previous train, development, audit, and diagnostic artifacts,
including the latest multisource receiver cohort. Record exclusion provenance,
case IDs, article hashes, token IDs, rendering, and alignment. Do not inspect
receiver scores while selecting data. Freeze both endpoint identities before
evaluating either on these cases.

## Treatment initializer

For each target layer, form the existing normalized aligned source blocks
X=[primary, anchor, companion] for treated layers (6144 columns), or
X=[primary, anchor] otherwise (4096 columns). Use the same normalized native
target Y (6144 columns). Normalization uses only the 16 initialization TRAIN
documents. The FiLM weights initially remain zero, so linear projection and
row-stochastic alignment commute.

Set lambda = .01 * mean(diag(XᵀX)), without tuning. Compute in FP64:

1. G = XᵀX + lambda I = L Lᵀ by Cholesky.
2. B = L⁻¹ XᵀY.
3. B = U Sigma Vᵀ, retaining the leading 256 singular components.
4. E = L⁻ᵀ U_256 sqrt(Sigma_256), D = sqrt(Sigma_256) V_256ᵀ.

This factorization minimizes the fixed rank-constrained ridge objective
||XE D - Y||²_F + lambda ||E D||²_F. It is not a Euclidean truncation of
unregularized coefficient matrices. Canonicalize paired singular-vector signs;
use deterministic CUDA settings with TF32 disabled. Convert E and D to FP32 for
the existing runtime. Split E's rows into the existing base and companion
encoders; load D into the decoder. Do not change normalization buffers,
selection buffers, bias, residual-down/up, or FiLM. Bias and residual-up remain
zero; residual-down retains the same seeded random initialization.

Record input identities, dimensions, exact row counts, lambda, singular values,
Cholesky and factorization residuals, full-ridge and rank-constrained training
objectives, post-cast finite checks, parameter changes, and hashes. Numerical
tests must verify the mathematical solution, the actual adapter factor split,
initial alignment equivalence, and isolation of every untouched parameter.
Use chunked objective evaluation to bound memory. Nonfinite values, failed
solves, wrong shapes, or forbidden parameter changes fail the run; do not
change lambda, rank, data, or precision adaptively. These fit diagnostics never
select a checkpoint or certify route quality.

## Fixed training and source-only receiver evaluation

Keep the inherited 2048-update pure-KL schedule, training seed 2026100111,
initialization seed 2026100112, companion seed 2026100205, AdamW learning rate
1e-5, eps 1e-6, weight decay .01, clip norm 1, foreach disabled, and sole
2048-update checkpoint. No search, extra epochs, or intermediate DEV selection.
All adapter parameters train as before. The initializer changes their starting
values and conditioning; any effect is attributed to this bundled
initialization change, not to an isolated rank or encoder-direction cause.

Evaluate the frozen reference and treatment with 64 scored continuation tokens.
The receiver consumes only source caches and public alignment metadata. Native
target prefill is restricted to explicit reference/teacher measurements.
For each endpoint require physical source-zero before the adapter, shuffled
source, and fresh untrained controls of the exact same architecture, maps and
normalization. Preserve the existing control seeds and native-cache parity
tolerances (argmax exact, KL 1e-5, NLL 1e-4). Bind pre/post parameter manifests
and target-prefix token-ID proofs. Do not substitute translated-cache zero for
physical source-zero or invoke target prefill on the mapped inference path.

## Frozen decision and limits

In each DEV bucket independently, require treatment-minus-reference behavior
to meet every inherited gate: mean native-KL reduction >= .10; at least 20/32
paired KL improvements; mean NLL degradation <= .05; at most eight cases with
NLL degradation > .10; at least 20/32 same cases beat all three controls on
both metrics; bucket-mean controls worse on both metrics; and all 32 native
parity checks pass for each endpoint. Preserve the exact historical comparator
inequalities. Classification is
`SUPERVISED_INITIALIZATION_RECEIVER_RELATIVE_IMPROVEMENT_SUPPORTED` only when
all gates pass in both buckets, otherwise `_NOT_SUPPORTED`.

Report absolute mean native-KL <= .02 and mapped NLL delta <= .02 separately.
Passing this development comparison does not certify answers, long contexts,
other routes, or the four-model system. All quality, qualification, promotion,
route and winner flags remain false. Failed evidence is retained.

## Execution contract

Use the authorized GH200 directory under `/home/ubuntu/model-mesh-20260926/`.
Retain the original persistent exclusive lock and protected process 25085.
Keep the inherited 50-GiB free-memory admission floor, 44-GiB allocator limit,
48-GiB process ceiling, 64-GiB host-memory constraints, stage/overall timeouts,
and strict-zero cleanup. Inspect owners and capacity before one launch; never
signal another job or relax these limits. Scope the new input/code bundle with
SHA-256 verification and actual remote CPU imports before GPU execution.
Require focused mathematical and production-boundary regressions plus an
independent readiness review; then execute and independently replay the frozen
gates and physical/lifecycle closure once. No new external dependency.
