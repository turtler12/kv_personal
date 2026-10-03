# Learned source-layer routing: CPU feasibility design

This is implementation-readiness evidence only. It does not authorize a GPU
run, choose scientific gates, certify quality, or modify any frozen adapter or
checkpoint.

## Minimal extension

The frozen `PositionAwareAdapter` currently selects one of 36 Qwen source
layers for each of 32 Phi receiver layers, concatenates that donor with source
layer 0, normalizes 4096 features, and applies the existing rank-256 encoder.
Routing therefore belongs immediately before `x_mean`/`x_scale`; token
alignment, the encoder, the rank-64 residual, and the decoder stay unchanged.

`ProjectedSimplexRouter` adds one 36-way simplex row per receiver layer. Each
row starts as the frozen adapter's exact one-hot selection. Its forward is
written in zero-compatible form:

```
routed = selected_source + (route_weights - initial_one_hot) @ all_source_layers
```

At initialization the residual coefficients are exactly zero, so routed
features and the existing encoder output equal the parent path exactly. Unlike
a finite softmax approximation to a one-hot route, every routing coefficient
has a direct gradient at initialization. After each optimizer update, the 32
rows are Euclidean-projected onto the probability simplex. This is projected
optimization rather than ordinary AdamW: the future training protocol must
bind the projection call after every step and audit nonnegativity and row sums.

An alpha-times-softmax residual was considered. It preserves exact output at
`alpha=0`, but all softmax-logit gradients are zero on the first step; a
sigmoid cannot represent exact zero at finite parameters. The projected direct
weights provide exact parity and immediately trainable alternatives with the
same 1,152 scalar parameter count as 32 alphas plus 32x35 alternative logits.

## Cost and integration

- Trainable routing parameters: `32 * 36 = 1,152` FP32 values (4,608 bytes).
  Parameters, gradients, and two FP32 Adam moments occupy about 18 KiB.
- Dense weights and projection temporaries are negligible. The implementation
  must use an einsum over `[32,36] x [36,tokens,2048]`; gathering a
  `[32,35,tokens,2048]` alternatives tensor would be several GiB and is
  prohibited.
- Routing adds about `32*36*2048 = 2,359,296` multiply-accumulates per source
  token. The frozen encoder and decoder together use about 83.9 million per
  token, so this is roughly 2.8% of their main matrix multiply count.
- The routed output is `[32,tokens,2048]`: about 257 MiB at 1,027 tokens in
  FP32. The existing source tensor is about 289 MiB at that length. Runtime
  memory must still be measured because autograd retains inputs and outputs.

The smallest production change is an additive routed adapter path that calls
`encode_with_router`, then the unchanged position alignment and decoder. The
current frozen `map_content`/`map_content_layers` use exact adapter-class
dispatch, so a reviewed integration must add an explicit routed type or
function; monkeypatching the frozen module would be inappropriate. A treatment
checkpoint must bind both the unchanged parent adapter state and the new
routing state. A control should use the identical parent and schedule with the
router fixed at its one-hot initialization.

## Limits and required evidence before execution

- Nonzero parameter gradients establish trainability, not useful information
  routing or downstream quality. Projection can keep a vertex unchanged when
  the local constrained direction is unfavorable.
- The direct simplex weights change optimizer geometry relative to softmax
  logits. Control and treatment therefore differ by both representational
  freedom and 1,152 optimized scalars, as the mechanism memo already requires
  reporting.
- Source layer 0 remains the fixed second feature block and is also an eligible
  routed donor. This preserves the stated all-36-layer candidate. A future
  protocol must not silently exclude or duplicate it differently.
- CPU tests prove exact initialization and usable routing gradients on finite
  tensors. They do not establish CUDA memory, throughput, mixed-precision
  parity, optimizer stability, or scientific benefit.
