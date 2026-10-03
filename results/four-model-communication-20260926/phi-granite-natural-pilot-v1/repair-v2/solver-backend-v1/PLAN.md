# Exact-system solver backend probe

## Purpose

The completed V2 probe established that the captured 256×256 matrix is symmetric positive definite (minimum eigenvalue 333.11; condition number 1136.63), while the original CPU `torch.linalg.solve` result has maximum coefficient 7.20e22 and backward error 0.03746. A fresh GPU FP64 solve on a separately reconstructed system was accurate, but that reconstruction used unaligned rows: 7152 rows and ridge 71.52 rather than the initializer's 7715 rows and ridge 77.15. Consequently, V2 cannot establish fit MSE or ridge-objective quality for the original initializer.

This TRAIN-only, no-update probe reloads the immutable captured original matrix, right-hand side, and original solution. It does not recapture teachers, access DEV, alter an adapter, train, qualify quality, or authorize promotion.

Execution retains the original persistent GPU lock, protected service PID, package pins, and the complete V2 admission and memory caps. Admission runs before importing torch or creating a CUDA context. Completion requires allocated and reserved CUDA bytes to return to zero before releasing the lock. The inner timeout is 120 seconds; the outer dispatcher may allow 140 seconds for process cleanup.

## Frozen inputs

- V2 report SHA-256: `13c361658e36be8a8b9c71cf4b59f7f98f4c444e81079330bfbba459206863f5`.
- Matrix: 525865 bytes, SHA-256 `5f7435a307fe2f41153e170db3bb0604dcef72b0faaa75e37c1238812ff97b52`.
- RHS: 4195881 bytes, SHA-256 `a1b9f5989478b66ec28122312473c431efce7f18e58c36a0ba388ab42f4fff5e`.
- Original solution: 4195881 bytes, SHA-256 `b9ee13734587c9271c3c4592f7b77fc4857622e9774ed5f7e0023ec0be4993dc`.

The probe validates exact file size and SHA-256, CPU float64 dtype, shapes 256×256 and 256×2048, finiteness, symmetry, and positive definiteness. It writes and fsyncs `input-evidence.json` before interpreting these checks or invoking a solver.

## Comparisons

On the exact same loaded `A` and `B`, run:

1. CPU `torch.linalg.solve` with eight threads.
2. CPU `torch.linalg.solve` with one thread.
3. `numpy.linalg.solve` with a C-contiguous RHS.
4. `numpy.linalg.solve` with a Fortran-contiguous RHS.
5. CUDA FP64 `torch.linalg.solve`.

Each returned solution is immediately copied to CPU, persisted, fsynced, and independently scored with NumPy's `||AX-B|| / (||A||||X||+||B||)`. The CUDA solve also computes that residual entirely on CUDA before copying its solution. Thread count is restored after CPU trials. Source files are hash-checked again at completion.

## Prospective interpretation

- A valid solve has backward error at most `1e-10`.
- A failed solve has backward error at least `1e-6`.
- Reference solutions agree when relative Frobenius difference is at most `1e-10`.
- `CPU_TORCH_BACKEND_FAILURE_SUPPORTED`: both CPU torch thread modes fail, while NumPy C/F and CUDA are valid and mutually agree.
- `CPU_TORCH_THREADING_SPECIFIC`: eight-thread torch fails while one-thread torch is valid.
- `RHS_LAYOUT_SPECIFIC`: NumPy C/F solves are individually valid but disagree.
- Otherwise: `BACKEND_DIAGNOSIS_INCONCLUSIVE`.

These classifications concern the linear solver backend only. Because correct aligned `L` and `Y` were not persisted, this probe makes no claim about original fit MSE, ridge objective, downstream transfer quality, or production repair.
