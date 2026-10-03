# Qwen-to-Phi multisource receiver study

## Question and scope

This prospective study asks one bounded question: does installing the fixed
normalized-depth companion layer identified by the accepted multisource probe
improve held-out Qwen-to-Phi continuation fidelity after the same 2,048-update
training budget used by the frozen primary-monotone endpoint?

The reference is the already frozen 2,048-update `primary_monotone` endpoint
from `qwen-phi-selected-layer-comparison-v1`. The treatment is initialized
fresh and trained once on the same ordered 2,048 TRAIN cases with the same
pure-KL objective, AdamW settings, clipping, rank 256, residual rank 64,
runtime seed, receiver precision domain, and 16-case ridge-initialization
budget. Repeating the reference arm is unnecessary if its checkpoint,
training journal, initialization proof, model manifests, and independent
acceptance are bound and replayed exactly. No optimizer state is resumed.

This is a receiver-architecture comparison. The treatment has greater input
capacity, disclosed below. It is not a quality certificate, route
qualification, winner selection, weight sweep, or authorization to alter the
source or receiver models.

## Fixed representation

For target layer `t`, the reference adapter uses the accepted feature pair

`[source[primary_monotone[t]], source[0]]`.

The treatment retains that exact base path and adds
`source[normalized_depth[t]]` only when the companion is distinct from both
the primary layer and layer 0. The fixed audit maps produce exactly 25 treated
target layers and seven deduplicated layers: `0, 1, 2, 7, 8, 27, 31`.

Implement the treatment as two additive latent paths rather than replacing
the existing encoder:

- `base_encoder[t]` consumes the existing primary-plus-anchor width 4,096.
- `companion_encoder[j]` consumes one width-2,048 companion for the 25 treated
  targets only.
- Their rank-256 latent outputs are added before the unchanged alignment,
  decoder, bias, residual rank-64 path, and output normalization.
- Companion means and scales are stored only for the 25 treated targets and
  are fitted on initialization TRAIN cases only.
- The seven deduplicated targets have no companion parameters or execution
  path. Their treatment output must be exactly the base path, not a masked
  third copy of an existing layer.

This structure preserves the current base tensors and computation while
adding exactly `25 * 2048 * 256 = 13,107,200` trainable companion-encoder
parameters. The frozen reference has 97,337,344 trainable parameters; the
treatment has 110,444,544. Companion normalization tensors are frozen buffers,
not trainable parameters. Latent rank and residual rank do not change.

## Initialization and treatment isolation

Use the same prospective initializer case IDs, seed, ridge 0.01, and maximum
16,384 tokens as the accepted selected-layer study. Construct and record the
complete base adapter before allocating the companion path so the base
pre-initialization parameter manifest exactly reproduces the frozen
`primary_monotone` arm. Allocate the companion from a separately declared
deterministic RNG stream without advancing or changing the base stream.
The companion stream seed is `2026100205`. The study-local treatment
default-untrained control uses seed `2026100207`; the frozen reference keeps
its previously accepted default control seed and factory. The shared training
runtime seed remains `2026100111`, and the matched initializer seed remains
`2026100112`.

The initializer fits the decoder on the combined latent for the 25 treated
layers. For the seven deduplicated layers it runs the existing initializer
unchanged and must reproduce the frozen reference layer evidence and
post-initialization hashes exactly. Persist all input declarations, Gram/RHS
and coefficient hashes, backward errors, regularized objectives, and full
pre/post parameter manifests. The comparison is invalid if the shared base
pre-initialization tensors differ from the frozen reference, if any untreated
layer differs after initialization, or if the only treatment difference is
not the declared companion path.

The reference endpoint may be reused because it already received exactly the
same initialization budget and ordered 2,048-update schedule. Its physical
checkpoint hash, endpoint metadata, initialization proof, 2,048-row update
journal, source inventory, native manifest, and terminal acceptance must be
bound. If any of those bindings cannot be closed, rerun both arms from fresh
matched initialization rather than mixing incomparable lineages.

## Data and execution

- Reuse the exact 2,048 frozen TRAIN cases, order, and remote source captures.
  Do not upload or recapture those tensors.
- Freeze 64 new DEV articles before training: 32 per prefix bucket and eight
  per frozen Phi-prefix quartile. Exclude every article used by all prior
  TRAIN, DEV, fit, audit, diagnostic, and recovery cohorts, including the
  recently completed multisource probe inputs.
- The 64 DEV identities and renders are frozen prospectively, but their model
  measurements are unavailable until the treatment endpoint is frozen.
- Capture source tensors only for the 64 new DEV cases. Evaluation order is
  reference then treatment over the same 64 cases.
- Keep Qwen source-only capture, physical source-zero, shuffled-source,
  mapped-correct-source, and native full-versus-cached controls unchanged.
  The default-untrained treatment control must use a study-local exact
  multisource subclass factory because the frozen base factory rejects the
  added companion buffer inventory. It copies only the declared base and
  companion structural/normalization buffers, initializes fresh base and
  companion parameters from fixed independent seeds, copies no endpoint
  parameter, aliases no storage, and returns finite frozen FP32 eval state.
  Its versioned metadata records both parameter and buffer inventories. The
  physical-zero and shuffled-source arms use the treatment endpoint itself.
  The frozen reference retains its already accepted base control factory.
- Keep the accepted Phi native domain: FP16 load followed by FP32 execution,
  with the complete native parameter manifest equal before training and every
  evaluation runtime.
- Preserve the original GH lock, protected PID, GPU UUID, allocator/process
  limits, source-file before/after hashes, per-update and per-case lifetime
  barriers, strict-zero cleanup, and cuBLAS-workspace clear proven by the
  accepted cleanup retry.
- Freeze the treatment endpoint before any DEV forward. Evaluation performs
  zero optimizer updates and cannot choose or modify a candidate.

## Prospective decision rule

Replay the same per-bucket relative gates preregistered for the selected-layer
comparison, with treatment compared to the frozen primary endpoint:

1. mean native-to-mapped KL gain is at least 0.10;
2. at least 20 of 32 cases have a strict paired KL improvement;
3. mean mapped NLL degradation is at most 0.05;
4. at most eight cases have NLL degradation greater than 0.10;
5. treatment mean KL and mean NLL beat each of the three source controls, and
   at least 20 of 32 cases beat all three controls on both metrics;
6. all 32 cases pass the original native full-versus-cached parity gate.

All six gates must pass in both prefix buckets. The unchanged absolute
references, mean native KL at most 0.02 and absolute mapped NLL delta at most
0.02, remain descriptive and do not qualify a route. A relative pass supports
only the claim that the fixed companion-input receiver improves this frozen
continuation-fidelity study. Any parity, provenance, source-control,
initialization-isolation, or lifecycle failure yields `NOT_SUPPORTED`.

## Minimal implementation touchpoints

1. Add a study-local adapter subclass beside
   `qwen-phi-selected-layer-comparison-v1/selected_layer_training.py`. Reuse
   `PositionAwareAdapter` unchanged for the base path; add only the compact
   treated-target index, companion normalization buffers, companion encoder,
   and additive encode operation.
2. Extend the existing mapped CUDA-FP64 initializer locally to build combined
   latent values for the 25 treated layers and call the frozen initializer
   path for the seven controls. Do not modify the shared mesh adapter or prior
   study files.
3. Reuse `train_core.py`, `objective_switch.py`, runtime, rendering, scoring,
   and resource guard byte-for-byte. Add only a study-local treatment control
   factory with an exact companion-class contract; do not weaken or modify the
   frozen base transfer-control helper.
4. Adapt the selected-layer pilot driver to a single fresh treatment arm plus
   one bound frozen reference endpoint. Remove reference training, preserve
   the endpoint-freeze-before-DEV barrier, and validate the expanded endpoint
   schema and exact 110,444,544 treatment parameter count.
5. Adapt data preparation only to select the fresh all-history-disjoint 64 DEV
   cohort and bind the existing 2,048 TRAIN schedule/captures. No TRAIN
   selection changes are permitted.
6. Adapt the comparator to replay the frozen reference training evidence,
   treatment initialization and 2,048 updates, all 128 DEV rows, the six
   per-bucket gates, source controls, parity, manifests, inventories, and
   cleanup. Publish all quality, qualification, routing, promotion, and winner
   flags as false for every outcome.

Before any launch, CPU tests must prove exact seven-layer deduplication,
shared-base parameter identity, the declared parameter count, untreated
initializer equality, endpoint lineage, no DEV access before freeze, source
controls, cleanup ordering, and a production producer-to-comparator fixture.
The production measurement regression must reject a base-only control for the
treatment and accept only the exact multisource subclass plus its versioned
control metadata.
