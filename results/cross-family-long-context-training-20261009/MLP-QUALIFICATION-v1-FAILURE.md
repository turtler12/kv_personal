# MLP chunking qualification v1: failed, preserved

The new 1024-token Qwen MLP wrapper passed seven of eight tiny-model A100
configurations. BF16 at2053tokens failed the predeclared elementwise tolerance
for second-layer keys/values and final logits. All relative-L2, loss and input
gradient checks passed. This is insufficient for admission; no training or
scientific evaluation has begun using this wrapper.

The raw outputs and original limits remain unchanged in
`qwen-mlp-qualification-v1-evidence/`. Source, input and model state hashes,
placement and counters were recorded. No tensor values were retrieved.

A plausible explanation is shape-dependent BF16 GEMM rounding. This is an
inference from the pattern, not yet a demonstrated cause. PyTorch2.7 documents
that slicing a matrix operation need not produce identical floating-point
results and that BF16 reduced-precision reductions default to enabled:
https://docs.pytorch.org/docs/2.7/notes/numerical_accuracy.html

A new qualification-v2 will test the same complete matrix and strict limits
with BF16 reduced-precision GEMM reductions disabled for both variants before
CUDA. This is a prospective numerical-runtime change; it does not relax the
failed test. Any pass still requires full-model capture and full training
capacity validation. All five training arms and native/evaluation paths must
ultimately use the same admitted numerical configuration.
