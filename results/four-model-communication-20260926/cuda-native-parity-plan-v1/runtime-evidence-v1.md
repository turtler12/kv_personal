# CUDA diagnostic: pinned runtime evidence

Prepared locally on 2026-09-28. This note performs no GPU execution, upload, or remote mutation. The proposed runtime is the already observed GH200 PyTorch 2.7.0 / Transformers 4.57.3 installation.

- [PyTorch 2.7 CUDA semantics](https://docs.pytorch.org/docs/2.7/notes/cuda.html) documents separate TF32 controls for matmul and cuDNN, reduced-precision FP16 reductions, full FP16 accumulation, and the distinction between live tensor allocation and allocator reservation. The diagnostic should set and record the precision controls explicitly. An allocator fraction is not a total-process GPU-memory guarantee; retain a non-allocator margin and process-level telemetry.
- [PyTorch 2.7 CUDA environment variables](https://docs.pytorch.org/docs/2.7/cuda_environment_variables.html) documents `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`, which can override the matmul precision setting. Reject a conflicting inherited override before importing Torch. Set the deterministic cuBLAS workspace before import as well.
- [PyTorch 2.7 numerical accuracy](https://docs.pytorch.org/docs/2.7/notes/numerical_accuracy.html) describes how mathematically equivalent operations can differ with execution shape and backend. CUDA-versus-MPS observations here also differ in Torch version (2.7.0 versus 2.9.1), so interpretation must remain about the tested runtime stacks.

Header-only inspection of the bound Phi snapshot `microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77` found 128 BF16 tensors in shard 1 and 67 BF16 tensors in shard 2. No model was instantiated. Independent FP16 and FP32 loads need not preserve identical coefficient values. The selected design therefore uses the FP16-converted coefficients in both arms, upcasting them exactly for FP32 execution and comparing per-parameter canonical FP32 hashes. This is FP32 execution on FP16-valued coefficients, not recovery of original training precision.

These controls support a diagnostic only. They do not certify cache translation, quality, or latency.
