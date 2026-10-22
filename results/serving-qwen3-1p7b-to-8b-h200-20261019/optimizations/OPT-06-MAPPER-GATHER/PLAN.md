# OPT-06 mapper gather elimination plan

Status: `REJECTED_BY_H200_TIMING`  
Date: 2026-10-21 PDT, 2026-10-22 UTC  
Scope: disposable, standalone, default-off probe only

## Goal

Test the next highest-value long-TTFT mapper optimization after OPT-05: remove the canonical Lily gather-mode activation materialization in `kvt.map_fused._apply_kind` without changing the production runtime.

The production gather path chunks tokens, executes
`xc.index_select(1, gather_index).view(tc, 36, 8192)`, and then calls BF16 `torch.bmm`. At 13,350 tokens, the full logical gather traffic is 7.33 GiB per K/V kind, although chunking caps the live gather near 910 MiB.

## Frozen geometry

- Mapper: exact Lily `G2n8-sup1k`
- Semantic digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Source feature layout: contiguous BF16 `[1, T, 28, 1024]`
- Target output layout: BF16 `[1, 36, 8, T, 128]`
- Gather mode: `nu=8`
- Every target reads one exact contiguous physical band of eight source layers, but the artifact's nearest-depth source order is preserved by `gather_index`
- Acceptance GPU: NVIDIA H200, SM90

## Candidate

`raw/opt06_gather_free_mapper_probe.py` is an explicit opt-in Triton probe. It is not imported by production and requires `--enable-candidate`.

The kernel:

1. reuses the exact production packed BF16 weights and means;
2. loads source feature blocks indirectly using each target's existing ordered `gather_index`, so it does not reorder the K reduction;
3. avoids materializing `[token_chunk, 36, 8192]`;
4. accumulates the dot product in FP32 and writes directly to the production output layout;
5. preserves the eager BF16 rounding points for centering and optional `y_mean` addition;
6. adds only a 1,152-byte int32 copy of the gather indices.

The first H200 compile attempt exposed a Triton lowering blocker: staged indirect BF16 loads produced an illegal two-byte `cp.async`. The disposable candidate was changed to `num_stages=1`, using synchronous loads. That compiled and completed the full gate.

## Gates

At 1,024, 8,192, 13,350, and 32,768 tokens, for both key and value packs:

- exact output shape, stride, dtype, device, and finite values;
- report bitwise equality, exact-element fraction, max/mean absolute error, and per-layer cosine;
- 10 warmups and 30 CUDA-event timing samples;
- peak request allocation measured after resident weights and input features are allocated;
- advance only if correctness passes and long-context apply p50 improves enough to matter to TTFT, with no HBM regression.

Any consistent timing regression rejects the candidate even if exactness and HBM improve.
