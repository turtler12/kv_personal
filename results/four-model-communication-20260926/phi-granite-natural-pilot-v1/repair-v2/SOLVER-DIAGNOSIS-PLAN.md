# Ridge solver diagnosis and one-layer probe

## Finding

The real diagnostic rules out a report-only overflow. Layer 0 has finite,
moderate normalized inputs, targets, and latent values, but its fitted decoder
coefficient reaches `7.20e22`; evaluating that fixed coefficient in float64
still gives normalized MSE `2.49e45`. All 40 layers have finite coefficients
and finite float64 MSE, but every layer is badly fit: the smallest recorded
float64 MSE is `3.84e9`. The failure is therefore upstream of the float32
report square.

The strongest code-level candidate is the precision boundary in
`mesh_adapter.py:147-153`. It forms both normal-equation products in float32:

```python
gram = latent.T @ latent
rhs = latent.T @ y
gram.diagonal().add_(ridge * x.shape[0])
coefficient = torch.linalg.solve(gram.double(), rhs.double())
```

Casting the completed products to float64 improves only the solve arithmetic;
it cannot recover precision lost while constructing `latent.T @ latent` and
`latent.T @ y`. Normal equations also square the condition number. This is a
numerical-construction hypothesis, not yet a proven root cause, because the
failed run did not retain Gram, RHS, eigenvalues, or solve residuals.

There is a useful hard bound. Layer 0 uses `n=7715` and ridge diagonal
`0.01*n=77.15`. For an exact positive-semidefinite `L.T@L`, the regularized
matrix has minimum eigenvalue at least `77.15`. With recorded
`max|L|=5.8567`, `max|Y|=19.8705`, and rank 256, the loose bound

`max|C| <= n*sqrt(256)*max|L|*max|Y| / 77.15`

is below `1.9e5`. The observed `7.20e22` violates that bound by more than 17
orders of magnitude. Therefore the matrix actually solved cannot have behaved
like the intended positive regularized normal matrix. The remaining causes are:

1. **High confidence class, medium confidence mechanism:** float32 normal-product
   construction made the regularized matrix indefinite or nearly singular.
2. **Lower confidence:** CPU `torch.linalg.solve` returned a bad solution for an
   otherwise well-conditioned matrix.
3. **Low confidence:** an interception, aliasing, or unexpected diagonal-update
   issue changed the matrix passed to the solve.

The bounded evidence does not support blaming target scale or semantic mismatch.
Normalized target maxima are at most `19.87`, and exact ridge regularization
would prevent a coefficient explosion even for poorly predictable targets.

## Smallest actual-input probe

Use only the same 16 TRAIN initialization IDs, immutable Phi source captures,
freshly recaptured Granite native-prefix teachers, seed
`2026100103`, rank 256, maximum-token selection, and ridge `0.01`. Do not load
DEV, construct an optimizer, copy an alternative coefficient into the adapter,
or evaluate a route.

Instrument the unchanged initializer for target layer 0 only by temporarily
wrapping `torch.linalg.solve`. Capture the exact matrix and RHS passed to its
first call, then invoke the original solve unchanged so the known helper failure
is reproduced. Persist CPU copies of the small matrix (`256x256`) and RHS
(`256x2048`) with hashes; retain no source or teacher tensors after strict
cleanup.

For that same reconstructed layer-0 `L` and `Y`, record:

- exact row count, ridge diagonal, tensor hashes, dtypes, shapes, finiteness,
  maxima, and symmetry error;
- eigenvalue extrema, singular-value extrema, inertia, condition number, and
  `cholesky_ex.info` for the captured regularized float32-built matrix;
- coefficient maximum, training residual MSE, ridge objective, and relative
  normal-equation residual for the unchanged CPU LU solve;
- the same CPU LU and Cholesky measurements after constructing Gram and RHS
  from `L.double()` and `Y.double()` **before** either matrix multiplication;
- one GPU-float64 construction/solve reference using the same detached `L` and
  `Y`, with coefficient and residual deltas against the CPU-float64 result; and
- a direct augmented ridge least-squares reference
  `[L; sqrt(lambda)I] C = [Y; 0]` on CPU float64, if it fits the bounded runtime.

The probe may save only Gram/RHS and scalar evidence. It must hash parameters
before and after, prove no alternative coefficient was copied into the adapter,
preserve the expected original helper failure, and finish with strict-zero GPU
cleanup.

## Prospective interpretation

- **Float32 normal construction confirmed:** captured matrix has a nonpositive
  or very small minimum eigenvalue, failed Cholesky, extreme condition, or a bad
  solve residual, while CPU- and GPU-float64 construction agree, are positive
  definite with minimum eigenvalue at least `77.15` within tolerance, and give
  bounded coefficients and residuals.
- **Solve backend implicated:** captured matrix is finite, positive definite,
  and reasonably conditioned, but the unchanged CPU LU solution has a large
  relative equation residual while Cholesky and GPU solve agree.
- **Data/representation limitation:** CPU/GPU float64 and augmented least
  squares agree algebraically but retain a large normalized residual with
  bounded coefficients. That would describe fit quality; it would not explain
  the current coefficient explosion.
- **Inconclusive:** CPU/GPU references disagree, the wrapper fails to capture
  the exact first solve inputs, hashes differ, or cleanup is not strict zero.

No branch authorizes training, DEV access, quality certification, or promotion.

## Evidence and limits

- `phi-granite-natural-pilot-v1/mesh_adapter.py:129-162` — exact sampling,
  normalization, float32 normal products, ridge addition, double solve, and
  report calculation.
- `phi-granite-natural-pilot-v1/fresh_adapter_init.py:183-220,230-264` — paired
  tensors are finite CPU float32, aligned before initialization, and the helper
  failed only at report validation.
- `repair-v2/diagnose_initializer.py:258-318` — reconstruction uses the copied
  coefficient without modifying it and evaluates both float32 and float64
  residuals.
- `repair-v2/retrieved-diagnostic-v1/diagnostic-v1/diagnostic-report.json` —
  complete 16-teacher/40-layer evidence, exact expected helper failure, finite
  unchanged parameters, and strict-zero cleanup.

Unknown until the solve probe runs: the captured matrix spectrum, whether the
ridge diagonal was present in the actual solve input, the CPU LU backward
error, and whether independently constructed CPU/GPU float64 references agree.
