# Qwen-to-Phi token alignment diagnostic

## Question and scope

Does selecting a source cache state at the latest shared character-end boundary
preserve more linearly predictable target information than convex overlap
pooling? This is a bounded representation diagnostic on historically exposed
TRAIN articles. It is not receiver inference, route validation, an optimality
claim, or a replacement for any existing quality gate.

The supervised-initialization receiver completed 2048 updates and 128 paired
DEV measurements. Its independently replayed mean native-KL gains are
-.0207973 at approximately 256 tokens and +.0141681 at approximately 512,
below the frozen .10 requirement. Earlier layer selection and multisource
receiver changes also failed their functional gates. The latest negative
result is independently accepted as a valid negative experiment, bound by
completion acceptance SHA256
`20f71d4f590b454d9ab625c17c13f31c422454708df94fa51ec66680deef6a4b`.

A geometry-only readout of the existing 128 TRAIN articles finds 105/1024
fixed probe positions pool a source state ending after the target token end;
eight positions pool multiple source states. This refers to later content
inside the already shared prefix, never continuation answers. No scores or
new target activations were consulted for this readout.

The endpoint rule is motivated by HeteroFold section 3.1:
https://arxiv.org/html/2609.32259v1 . That paper proposes matching shared token
end boundaries rather than averaging intermediate states. Its results do not
establish that this change works for our models or preserves route quality.

## Fixed inputs and arms

Reuse the exact Qwen-to-Phi case list from
`layer-correspondence-audit-v1/cases-v1.json`, SHA256
`25418e12fe9db85542dee547f19d6cdc8f5b75ce8e1797821db2af8d3c68fa6d`:
32 FIT, 32 SELECTION, 64 OUTER articles, and the same eight probe positions.
OUTER is held out within this probe but historically exposed, not fresh DEV.
Reuse full source captures remotely and native target samples bound by
`layer-correspondence-audit-v1/multisource-probe-v1/cleanup-retry-v1/sample-manifest-v1.json`,
SHA256 `5f1cc87c8c2f3e2916c1152424185cf8ae9a27cfb39f1b8d8b1553853aa13602`.
Bind its accepted physical closure and acceptance; do not regenerate models,
prefill, caches, tokenization or targets. No tensor transport.

For all 32 target layers, freeze the accepted primary-monotone source-layer
map used by the current multisource receiver, plus source layer zero as an
anchor. Bind the exact map metadata and hash before execution. Use two raw
2048-wide blocks (primary and anchor), concatenated width 4096, in both arms.
No companion, encoder, FiLM, decoder, or checkpoint is loaded. This isolates
alignment in a linear probe of the same raw feature blocks; it is not a replay
of the trained receiver.

- **Baseline:** use the existing frozen `mesh_rendering.alignment_plan`
  overlap weights and aggregate source rows at the eight fixed target positions.
- **Treatment:** intersect source and target character-end boundaries. At each
  target end, select the source token at the largest shared end not exceeding
  that target end. Resolve repeated source ends to the greatest source token
  index. Before the first shared end, use source index zero and record fallback.
  The frozen actual cohort has no such fallback. Select one row with weight one;
  do not average several rows.

Support only the actual single semantic `document` region, equal character
counts, ordered nonempty token pieces and no added points. Reject unsupported
geometry. Validate all token indices and input/target/case bindings. A treatment
choice is determined only by public token geometry. Record per-case selected
indices, changed rows, duplicate selections and unique-source counts. Require
exact raw-feature equality wherever both plans select the same unit-weight row.
This equality is before arm-specific FIT normalization; normalized unchanged
rows need not agree because each arm has a different FIT distribution.

## Fixed fitting, controls and decision

Reuse the accepted `probe_math.py` dual-ridge implementation and pin its hash.
Each arm independently derives block centering/scaling and target centering
from its own FIT rows only. This is the same rule in both arms, not shared
numerical statistics. Set lambda=.01*mean(diag(K_FIT)); no search or tuning.
Extract FP32 features; normalize/solve in FP64 with TF32 disabled and
deterministic CUDA configuration set before process start.

First fit the 32 FIT articles and score SELECTION. Then fit FIT+SELECTION and
score OUTER once. Score native K and V halves separately using equal-weight
article-macro predictive R-squared, as in the accepted probe. Retain all
per-article/layer results, Gram/effective-rank, ridge degrees of freedom and
conditioning statistics. Equal feature width and procedure do not guarantee
equal effective degrees of freedom: disclose effects of duplicated rows.

Record FIT-mean target prediction, overlap-aligned layer-zero-only prediction,
and a fixed one-position cyclic rotation within each article of BOTH treatment
feature blocks. The rotation preserves feature dimensionality and values while
breaking their sampled position association. These controls are descriptive and
cannot rescue a failed primary comparison. No receiver source-zero control is
replaced or waived: this probe does not invoke a receiver; all later receiver
experiments retain the original physical zero/shuffle/untrained/native controls.

Report `TOKEN_ENDPOINT_ALIGNMENT_LINEAR_SIGNAL` only when treatment minus
baseline meets ALL requirements on BOTH SELECTION and OUTER:

1. Mean article-macro R-squared gain >=.02 separately for K and V, averaged
   equally across all 32 target layers.
2. Paired-document bootstrap 95% lower bound of the equally weighted K/V and
   layer mean gain >0, 10000 resamples, seed2026100213.
3. At least20/32 layers have strictly positive mean gains on both K and V.

Otherwise report `TOKEN_ENDPOINT_ALIGNMENT_LINEAR_SIGNAL_NOT_SUPPORTED`.
No arm, layer, position, or checkpoint is selected. Stratification by changed
alignment is descriptive only. All quality, qualification, promotion, route,
and winner flags remain false. Failed evidence is preserved.

## Execution and acceptance

Use authorized GH200 at
`/home/ubuntu/model-mesh-20260926/qwen-phi-token-alignment-probe-v1/`.
Reuse the protected service25085 and original persistent exclusive lock
device64769/inode19190451. Check live owners and absence of an existing task
before launch. Keep the previous small diagnostic limits: minimum12GiBfree,
8GiBallocator,10GiBownprocess,32GiBhostRSS,900second child timeout; no model
loads or optimizer. These are the accepted model-free diagnostic limits, not
relaxations of the full receiver's separate50GiB admission contract.

Upload only a frozen hashed code/config/metadata bundle; verify exact members
and remote CPU imports before one GPU run. Use the established deterministic
cuBLAS environment and strict-zero cleanup including cuBLAS workspaces.
No unlinking locks, changing services, global cache operations or repeated
historical tensor hashing. Record source checks while loading and bind prior
verified tensor identities; completion validates new small artifacts, current
file metadata, PIDs, original lock and preserved service. Collect metadata once.

Before launch require focused endpoint/overlap/equality/geometry and statistics
tests, actual staged imports, and independent readiness review. After exit,
independently replay the frozen numerical decision from raw article results
and close lifecycle/evidence. A positive signal only justifies a separately
frozen receiver intervention on fresh data; a negative result supplies no
support for this token-routing change at the tested probe capacity.
