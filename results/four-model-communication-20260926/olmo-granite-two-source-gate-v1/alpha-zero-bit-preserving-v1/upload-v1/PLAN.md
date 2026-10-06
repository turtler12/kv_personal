# OLMo → Granite: alpha-zero identity bridge diagnostic

Status: **prospective diagnostic only**. This phase diagnoses the observed alpha-zero treatment identity failure. It does not train, select an endpoint, qualify a route, or change the accepted two-source-gate design.

## Fixed question

On the accepted maximum-source TRAIN case `wikitext-train-c0ab49320a3fd6cb02adf251` (training step 1,692; OLMo prefix 639; Granite prefix 708), does a freshly replayed primary-only control reproduce the preserved control receipt, and does a fresh two-source treatment with all 40 scalar gates exactly zero reproduce that fresh control at every measured boundary?

The source activation is loaded and executed in its recorded FP32 representation. No BF16 conversion is permitted.

## Bound evidence

The implementation must bind the accepted two-source-gate plan and prospective inputs, the accepted TRAIN order and source manifest, calibration result and deterministic secondary mapping, initialized and seeded checkpoint identities, target model and helper manifests, and the accepted runtime/resource contract. It must also bind byte-for-byte:

- `feasibility-receipt-contract-v1/identity-failure-evidence-v1.json`, 45,267 bytes, SHA-256 `4221f689edd71d3c7504433ac36c5b78cc548bab4ce9e95f43b4de289083c0d3`;
- the preserved control receipt `run-v1/probes/probe-01.json` embedded in that evidence, 25,636 bytes, SHA-256 `f913da97dfd6c0942df7bcf3eca574ae3d0594a62af8b9f392a3f2ca070b63ab`;
- the preserved control cleanup receipt, proving strict zero after that arm.

The failed treatment details in the old receipt are not reusable evidence. They are discarded except for the fact that the prior run reached an identity comparison and failed. No old treatment digest or value may seed, constrain, or validate the new diagnostic.

## Fixed execution

The diagnostic runs exactly two isolated forward/backward arms in this order:

1. a fresh primary-only control loaded from the accepted initialized checkpoint;
2. a fresh two-source treatment loaded independently from the same checkpoint, with the accepted secondary mapping installed and every alpha initialized to exact FP32 zero.

Each arm loads the same accepted source file and exact rendered target geometry. Historical tensors are opened with `O_NOFOLLOW`, loaded through the same descriptor, and bracketed by matching `fstat`/`lstat` identities before and after use. Historical tensor contents are never hashed, copied, archived, or transported.

There is no optimizer construction, gradient clipping, optimizer step, parameter update, endpoint write, tensor output, DEV tensor load, DEV model execution, or data selection. The accepted fresh-DEV closure remains a metadata-only prerequisite of the inherited feasibility configuration. The totals are exactly two forward/backward passes, zero optimizer steps, zero updates, and zero endpoints. The recipient model and source remain frozen. The control arm is fully destroyed and CUDA returns to strict zero before the treatment arm is created.

The existing H100 contract remains fixed: GPU UUID `GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e`, protected service PID `68068`, process-owned memory ceiling 43 GiB, allocator ceiling 44 GiB, host RSS ceiling 64 GiB, outer timeout 900 seconds, and inner timeout 780 seconds. Caps, precision, rank, sequence geometry, helpers, mappings, and model identities cannot change.

## Recorded diagnostic evidence

For both arms, record dtype, shape, and a raw byte digest for exactly these nine forward boundaries:

1. selected/anchored feature;
2. normalized feature;
3. encoded latent;
4. aligned latent;
5. decoded content;
6. mapped cache;
7. logits;
8. KL scalar;
9. NLL scalar.

For mapped cache, preserve K/V structure and record dtype, shape, and raw digest for every component plus a canonical aggregate digest; every component is compared independently. Record dtype, shape, and raw byte digest for the gradients of the same nine normal adapter parameters used by the accepted initializer: `encoder`, `decoder`, `bias`, `residual_down`, `residual_up`, `film_scale_weight`, `film_scale_bias`, `film_shift_weight`, and `film_shift_bias`. The treatment additionally records that the alpha gradient is present and finite and records its FP32 norm; no minimum alpha-gradient norm is imposed by this diagnostic.

The fresh control is compared with the preserved control using an explicit `legacy_digest`: the historical tensor digest for tensor boundaries/gradients, the historical per-component aggregate for mapped cache, and `canonical(float)` for KL/NLL. This digest-only replay check is the only comparison available for the preserved receipt because it did not retain tensor/gradient values, dtype, shape, or new raw-byte digests. It can locate a repeatability difference but cannot quantify its numerical distance. The fresh treatment is compared with the fresh control using the new representations. Every fresh-pair comparison reports exact dtype equality, exact shape equality, exact raw-digest equality, element mismatch count, maximum absolute difference, and a defined relative error. Relative error is `0` when both compared values are exactly zero; otherwise it is the maximum absolute difference divided by the larger of the maximum absolute element value in the control tensor and the maximum absolute element value in the treatment tensor, using finite FP64 host calculations.

The fresh control retains bounded CPU reference copies only for the 18 logical boundaries. Physical reference tensors include every mapped-cache K/V component. Their aggregate storage must be computed over all actual component tensors and rejected before treatment if it is not strictly below 6 GiB. Numerical comparisons copy treatment values to CPU in bounded chunks and perform FP64 difference calculations per chunk; they never cast a complete large boundary to FP64. No GPU reference clone survives control cleanup. CPU references are released after the treatment comparison.

## Interpretation and stop conditions

The output is diagnostic metadata. It reports exact equality or the first localized divergence; it does not aggregate the comparisons into a quality gate or tolerance acceptance. All five flags remain false: `quality_certified`, `qualification_allowed`, `route_qualified`, `promotion_allowed`, and `winner_selected`.

The phase fails closed before or during execution on changed evidence, source/checkpoint stat identity, source dtype, case or rendering geometry, helper/model identity, mapping, gate initialization, boundary/gradient inventory, nonfinite values, frozen-model/source gradients, memory/cap violation, cleanup failure, tensor output, or any optimizer/update/endpoint activity. Regardless of success or failure, each allocated arm must emit a strict-zero cleanup receipt.

No result from this diagnostic authorizes training, changes the frozen feasibility contract, establishes a causal mechanism, or supports a quality claim.
