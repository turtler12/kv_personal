# Llama sparse-context image status

GPU validation passed on two H100 80 GB GPUs. All 36 measured requests and 12
excluded warmups answered correctly, and all outputs finished normally.

- At 3,913–3,915 context tokens, median full HTTP latency was 2.390 s native
  and 1.617 s optimized (1.48×).
- At 15,613–15,615 tokens, it was 9.561 s and 4.257 s (2.25×).

These are synthetic, sequential document-QA tests of the resident NF4 runtime.
Throughput, Baseten performance, general customer quality and billing savings
remain unmeasured.

The first image failed GPU startup because Triton required a C compiler. The
Dockerfile now includes build-essential and Python headers. Fourteen actual
container CPU tests and compiler/CUDA-library checks passed. Successful evidence
is in `gpu-validation-v2`; the failed startup remains in `gpu-validation-v1`.

Tested image:
`sha256:1e0007e6fc39f8557f307b67111b47a88ad29dc2ad4fd92e6647f75c1842d7b3`.
A late background build changed the tag. The release image was recovered as
`sha256:e35eb95b64c633ff4846df2a040e997bfdf501a64fc80ce8230fcd16583551c6`,
with all 16 filesystem layers and the complete runtime configuration identical
to the GPU-tested image. See `image-recovery-comparison.json`. The canonical tag
`onetriangle-llama-sparse-context:20261010` now points to the recovered image.

The original Qwen8→32 development endpoint was restored and independently
verified ready, with PID 3391547. No Llama benchmark container remains.
No Baseten deployment or registry publication occurred.
