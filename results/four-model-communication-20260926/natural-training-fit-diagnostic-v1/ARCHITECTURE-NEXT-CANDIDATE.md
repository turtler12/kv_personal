# Architecture Next-Candidate Review

This note records a prospective, bounded architecture diagnostic. It is outside the frozen `natural-training-fit-diagnostic-v1` payload and does not authorize execution, select an architecture, or change any existing gate.

## Current information path

`DirectedAdapter.features` gives each recipient layer only its fixed depth-selected source layer plus source layer 0. The encoder, decoder, residual path, and geometry FiLM parameters are independently indexed by recipient layer. `PositionAwareAdapter.align_latent` aligns tokens within each layer and does not communicate across recipient layers.

The semantic alignment retains eight per-edge geometry features: normalized target/source centers and widths, target position within the source span, width ratio, and target/source collision-group positions. It then row-normalizes and sums the FiLM-conditioned incoming edge messages into one latent per target token. Individual incoming messages, explicit region identity, and higher-order token-edge structure are unavailable after that aggregation.

## Smallest function-preserving extension

If both predeclared TRAIN-fit studies fail the `0.02` fitting criterion, the smallest controlled architecture test is a zero-initialized residual target-layer mixer immediately after `align_latent` and before `decode`:

```text
z'_l = z_l + sum_j M[l, j] z_j
```

Initialize every entry of `M` to zero. This preserves the existing function exactly at initialization and adds only `32 × 32 = 1,024` parameters for Phi or `40 × 40 = 1,600` parameters for Granite. It gives each recipient layer access to latent views produced from the other fixed source-depth selections.

For the first diagnostic, keep the existing adapter frozen and train only `M`. Require a bit-exact `M = 0` replay before optimization and report the learned diagonal and off-diagonal mass. This isolates whether a small amount of cross-layer reuse improves the existing frozen representation.

## Limits on interpretation

Each recipient layer has an independently learned encoder. A fixed scalar layer mixer therefore combines latent vectors expressed in independent coordinate bases. Training only `M` also keeps every result inside the span already available to the existing decoder and residual output path. A negative result is weak evidence: it cannot isolate an architecture bottleneck from an optimization limitation, and it does not rule out projected cross-layer attention, richer depth mixing, or changes to token-edge aggregation.

The proposed mixer tests discarded source-depth context only. It does not restore the individual token messages or explicit region identity lost when sparse aligned messages are summed.

Do not select or implement this extension before the current fit curves and endpoint gates are available. Regardless of those outcomes, this test cannot establish structural impossibility or a root cause by itself.

## Source references

- `upload-v1/mesh_adapter.py:55-89`: fixed source-depth selection, source-layer-0 concatenation, and layer-indexed encoder/decoder paths.
- `upload-v1/mesh_adapter.py:166-239`: layer-indexed geometry FiLM and independent per-layer sparse alignment.
- `upload-v1/mesh_rendering.py:544-641`: row-normalized semantic alignment.
- `upload-v1/mesh_rendering.py:741-829`: eight edge-geometry features and sparse plan construction.
