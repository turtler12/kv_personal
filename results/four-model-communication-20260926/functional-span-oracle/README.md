# Functional-span parameterizations

`parameterization.py` provides three separate oracle controls. The span control
optimizes independent `[layers, tokens, rank]` coefficients in the normalized
row basis of `concat(decoder, residual_up)`. The full-cache control optimizes every
normalized cache coordinate and starts from exactly the same projected content.
The functional runner initializes both trainable controls from source-derived mapped
content. The native target cache supplies teacher behavior and is retained as a
separate frozen reference; it never initializes either optimized arm.

All bases are computed with CPU float64 thin SVD and stored as float32 buffers.
The implementation requires equal numerical rank across layers because the
coefficient parameter is a dense tensor; the frozen scaled checkpoint satisfies
this condition with rank 320 in every layer. These are target-native oracle
diagnostics and cannot qualify source-only transfer or promote a checkpoint.
