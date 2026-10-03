# CPU cache profile: preserve source tensor version tracking

Retain PLAN.md and PLAN-v2.md in full: same cases/checkpoint/metrics/chunk64/numerical
compatibility thresholds and all original resource limits. CPUv2 failed before its first
metric row because an FP32 source tensor created under the outer inference-mode context
has no version counter, which the chunk helper checks to detect source mutation.

Create the source FP32 CPU copy inside a narrowly scoped `torch.inference_mode(False)`.
The new copy has a version counter even when the caller is in inference mode. The
unchanged chunk helper still checks for mutation; never skip or weaken this guard.
This changes tensor bookkeeping only. Keep the original captured tensors untouched,
retain all failed attempts, and bind the v2 failure/review/process release. An integration
regression exercises the actual source-copy function and chunk helper inside an outer
inference-mode context. No outputs from v2 are reused; all24cases are recomputed.
