# OPT-05 plan: canonical source-feature plus inverse-RoPE fusion

Status: `REJECTED_SEMANTIC_MISMATCH`
Date: 2026-10-21
Branch: `optimization/qwen3-1p7b-to-8b`
Production baseline: OPT-00 fused mapper with the exact Lily artifact

## Final disposition

The frozen H200 gate completed on 2026-10-21 PDT, 2026-10-22 UTC. The compiled formulation is rejected and its runtime/test changes were removed.

The decisive failure is source-key semantics. BF16 key-feature maximum absolute error was `0.25` at 1,024 tokens and `2.0` at 8,192, 13,350, and 32,768 tokens. Mean absolute key error exceeded `0.001` at every tested length of 1,024 tokens or greater. These results violate the preregistered feature numerical gates and trigger early rejection before token or service integration.

The formulation also fails the intended systems objective. The value path was numerically exact but measured 1.5x to 4.3x slower and added as much as 1.75 GiB of HBM. The key path became faster at long lengths, but added memory at 13,350 and 32,768 tokens while failing numerical acceptance. Production remains on the OPT-00 eager source-feature path. See `RESULT.md` and `raw/README.md` for the final evidence record and raw-artifact handoff status.

## Goal

Test the smallest exact, default-off feature-preparation fusion for the Lily Qwen3 1.7B to 8B mapper. The candidate may change only how the existing fused mapper materializes source K and V features. Mapper weights, selected layers, centered math, GEMMs, target RoPE, cache layout, target decode, and API behavior remain unchanged.

## Frozen identity and canonical geometry

- Source: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- Target: `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`
- Mapper semantic digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Precision: BF16
- Hardware acceptance target: one NVIDIA H200, compute capability 9.0
- Runtime acceptance target: PyTorch 2.8.0+cu128 and CUDA 12.8
- Source cache: 28 layers, 8 KV heads, head dimension 128, layout `[B, H, T, D]`
- Target cache: 36 layers, 8 KV heads, head dimension 128
- Each target layer reads a relative-depth band of 8 source layers
- The union of source layers read by the 36 target layers is all 28 source layers
- Feature layout consumed by the current fused mapper is contiguous `[B, T, 28, 1024]`

Important correction to the optimization playbook: the canonical G2n8-sup1k artifact is not `map_fused.py` shared mode. Its target layers use different 8-layer relative-depth bands, so the packed mapper is gather mode with `nu=8`. OPT-05 can still fuse construction of the common 28-layer feature tensor. It must not assume the shared-mode GEMM geometry used by maps where every target reads every source layer.

A BF16 feature tensor at 13,350 tokens occupies 765,542,400 bytes, or about 730.1 MiB. The current key path additionally materializes grouped `torch.cat` and stripped-RoPE tensors. With the current six-layer grouping, those two temporaries are about 156.4 MiB each at 13,350 tokens, putting the feature-construction live-tensor lower bound near 1.04 GiB before allocator overhead.

## Existing H200 evidence

OPT-00 measured the approximately 13.35k-token request at:

- total mapper CUDA p50: 61.277 ms
- source-key feature preparation CUDA p50: 6.472 ms
- source-value feature preparation CUDA p50: 1.0445 ms
- key GEMM CUDA p50: about 23.61 ms
- value GEMM CUDA p50: 23.68 ms
- target RoPE CUDA p50: 6.399 ms

K plus V feature preparation is therefore about 7.52 ms, or 12.3% of measured mapper CUDA time. This bounds the whole-map benefit of a feature-only card and is why OPT-06 remains separate.

## Candidate

Add a default-off `torch.compile(fullgraph=True, dynamic=True)` path behind `KVT_MAP_COMPILED_FEATURES=1`.

For the exact canonical geometry only, compile two pure tensor functions:

1. Stack the 28 post-RoPE source key tensors, remove full-width Qwen/Llama half-split RoPE, permute once, and materialize the existing contiguous `[B, T, 28, 1024]` layout.
2. Stack the 28 value tensors, permute once, and materialize the same layout.

The key path computes source rotary angles once per request instead of once per source-layer group. The compiled function must preserve the reference operation order `(x * cos) + (rotate_half(x) * -sin)`. The existing eager `_source_features` remains the fallback.

The candidate is eligible only when all of these are true:

- the explicit environment flag is `1`
- CUDA tensors are used
- batch size is 1
- source layers are exactly `0..27`
- source and target KV heads are 8
- head dimension is 128
- target layers are exactly `0..35`
- gather mode is active with `nu=8`
- every source tensor is contiguous and has one common shape, dtype, and device
- source RoPE is the full-width, non-interleaved `QwenRotaryAdapter` with unit attention scaling

Any unsupported invariant or compile/runtime failure falls back before mapper GEMM. A runtime compile failure disables the candidate for later calls in that process. No production behavior changes while the flag is absent.

## Preregistered local gates

Before an H200 run:

1. Default-off dispatch must remain on the existing eager path.
2. Candidate and reference K/V features must have identical shape, dtype, device, contiguous strides, and values on deterministic float32 tests at multiple lengths and nonzero position offsets.
3. The compiled callable must be traceable as one full graph using a local non-codegen backend.
4. Unsupported geometry, layout, RoPE convention, scaling, device, and compile failure must take the eager fallback.
5. Existing fused mapper tests, serving tests relevant to mapper selection, Python compilation, and `git diff --check` must pass.
6. Only `kvt/map_fused.py`, the timing cache-key plumbing required to separate candidate evidence, focused OPT-05 tests, and this OPT-05 evidence directory may change. The pre-existing qwen72b modifications must remain byte-for-byte untouched.

## Preregistered H200 numerical gates

At lengths 1, 32, 1,024, 8,192, 13,350, and 32,768, and position offsets 0 and 137:

- feature shapes, strides, dtype, and device must match exactly
- all values must be finite
- float32 feature output must be bitwise equal to the eager reference
- BF16 K and V feature max absolute error must be at most `0.015625`
- BF16 K and V feature mean absolute error must be at most `0.001`
- full mapped K and V cache cosine similarity per layer must be at least `0.9999`
- maximum absolute mapped-cache error per layer must be at most `0.03125`
- first greedy token IDs must match on at least 100 real boundary states spanning short, medium, and 13.35k prompts
- full deterministic generated token sequences and API outputs must match on the service golden suite

Any token mismatch is `REJECTED_SEMANTIC_MISMATCH` regardless of numerical tolerances.

## Preregistered H200 performance and memory gates

Measure first-call compile cost separately. For steady state, use at least 10 warmups and 30 alternating baseline/candidate samples per length with CUDA events and profiling otherwise disabled.

The candidate advances beyond local-only status only if all correctness gates pass and:

- combined K plus V feature-preparation p50 is at least 20% lower at both 8,192 and 13,350 tokens
- source-key feature-preparation p50 is lower at 32,768 tokens without OOM
- peak allocated HBM during feature preparation is at least 128 MiB lower at 13,350 tokens
- total mapper p50 is at least 2% lower at 13,350 tokens
- mapped-request client TTFT does not regress by more than 2% at 1,024 tokens and improves at 13,350 tokens
- there is no monotonic allocated or reserved HBM growth across a 1,000-request soak

The 20% feature threshold is stronger than timing noise but does not itself justify production promotion. Promotion still requires exact service parity and repeated end-to-end H200 evidence.

## Early rejection conditions

Stop without service integration if:

- the full graph cannot compile on the frozen H200 runtime
- generated code still materializes the stack/cat and stripped-key intermediates separately
- feature numerical gates fail
- the candidate requires changing mapper weights, gather schedule, GEMMs, target RoPE, or cache ownership
- feature preparation improves by less than 20% at either 8,192 or 13,350 tokens
- peak allocated HBM falls by less than 128 MiB at 13,350 tokens

## Local limitation

The development Mac has PyTorch 2.9.1, no CUDA, and no standalone Triton package. Local Dynamo tracing accepts the key and value callables as full graphs. CPU Inductor reaches generated code but cannot compile it because the local toolchain does not expose standard C++ headers such as `<algorithm>` to the generated command. The emitted CPU wrappers are still useful negative evidence: the stack-based formulation reserves three feature-sized buffers for keys and three for values rather than proving the desired single-output allocation. CPU scheduling is not CUDA Triton scheduling, so this does not establish the H200 allocation plan, but it makes generated CUDA code and peak-HBM inspection a mandatory first H200 gate. Therefore local evidence can establish dispatch, graph traceability with a non-codegen backend, tensor exactness, fallback safety, and a likely allocation risk. It cannot establish H200 speed, CUDA generated-kernel structure, or HBM acceptance.
