# Supervised reduced-rank ridge initializer

This module fits one prospectively fixed rank-256 linear map from already standardized initialization TRAIN inputs `X` to their initialization TRAIN targets `Y`. Row selection, FIT-only means/scales, layer mappings, and the 16 TRAIN-case cohort are owned by the caller. No DEV or validation targets enter this function.

The objective is

`min_rank(W)<=r ||XW-Y||_F^2 + lambda ||W||_F^2`,

with `lambda = 0.01 * mean(diag(X^T X))`. Let

`G = X^T X + lambda I = L L^T` and `B = L^-1 X^T Y`.

For the truncated SVD `B = U Sigma V^T`, the optimal rank-`r` coefficient in the ridge metric is

`W_r = E D`, `E = L^-T U_r sqrt(Sigma_r)`, and `D = sqrt(Sigma_r) V_r^T`.

This is not the Euclidean truncated SVD of the unconstrained ridge coefficient. The truncation is performed after whitening by the regularized input Gram matrix, which is the geometry of the stated objective.

All Gram, triangular solve, SVD, factors, and objective checks use FP64. The implementation records and gates the chunked relative residual `||L L^T - G||_F / ||G||_F <= 1e-10`, plus the reduced-rank objective identity residual. SVD signs are fixed by making the lowest-index largest-magnitude element of each left singular vector nonnegative. Returned `E` and `D` are finite FP32 tensors; the caller splits `E` along the declared raw input blocks and copies those slices plus `D` directly into the adapter's identically oriented parameter tensors.

The implementation evaluates reconstruction and coefficient norms in chunks. It never materializes the full `N x output_width` fit prediction or full `input_width x output_width` coefficient solely to report the objective. It records both the chunked objective and the closed-form identities `J_full = ||Y||_F^2 - ||B||_F^2` and `J_rank-r = ||Y||_F^2 - sum_{i<=r} sigma_i^2`.
