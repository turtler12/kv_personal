# Numerical ridge initialization defect and correction

The v5 initialization was numerically wrong before behavioral training. A fixed
training-only diagnostic rehashed all1,024 captures on the original H100 host
and reproduced its worst-layer step-zero weights exactly. No held-out outcomes
were used in this diagnosis.

The FP32 Gram matrix, even after adding ridge0.01, had minimum eigenvalue
−0.0209814 and failed Cholesky. Its largest weight was76.868 and largest output
column norm1,340.315; the same-objective ridge bound was5.0000017. Its residual
against the accurately accumulated system was0.130713.

Accumulating the same normalized inputs in FP64 restored minimum eigenvalue
0.01, passed Cholesky, reduced the largest weight to0.234644 and column norm
to0.691225, and produced residual2.59e−15. The defect was in accumulating the
normal equations; converting an already corrupted FP32 matrix to FP64 for
the final solve did not repair it.

Campaign-v6 therefore preserves the data, regression objective, paired answer
training, inference configuration and evaluation gates while using chunked
FP64 accumulation and Cholesky initialization. Its full answer quality and
paired latency remain unproven until development and fresh-final evaluation.

Evidence: remote-evidence/ridge-diagnostic-v1/{result,DONE}.json and
remote-evidence/ridge-diagnostic-v1-validation.json. Source and inputs are hash
bound; all private tensor payloads remain on209.20.157.40.
