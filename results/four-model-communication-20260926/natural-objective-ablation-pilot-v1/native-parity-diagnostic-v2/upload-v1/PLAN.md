# Native full-versus-cached parity diagnostic v2

Version 1 stopped before rendering or model forward because its upload bundle omitted the frozen `mesh_architectures.py` module imported by `transfer_runtime.py`. Version 2 is an additive packaging repair: it binds that unchanged module and imports every bound staged dependency during CPU validation before any CUDA initialization. The v1 code, protocol, bundle, and failure evidence remain frozen.

This is a prospective, training-free diagnostic of the single frozen validation case that stopped the objective-ablation pilot. It does not authorize training, adapter or checkpoint access, evaluation of another case, a relaxed parity rule, or a quality/promotion decision.

The probe binds the original ablation protocol and failure records and selects only `wikitext-train-ca15696364a5ca41a975a63b`. Before importing Torch it enforces the original CUDA visibility, offline-library, tokenizer, and cuBLAS-workspace environment. It then applies the original eight CPU threads, highest FP32 matmul precision, disabled TF32 and reduced-precision accumulation, disabled cuDNN benchmarking, deterministic algorithms, fixed seed, device selection, and allocator fraction, and persists their observed values. It loads the same frozen Phi model in FP32 on CUDA with eager attention and repeats the original execution pair three times without changing precision or kernel shape:

1. one full prefix-plus-continuation forward;
2. one fresh native prefix-cache forward followed by one cached continuation forward.

Every repeat persists both raw CPU FP32 logit tensors before diagnostic classification. The report records the frozen model manifest before and after, the model artifact manifest identity, exact render and target bindings, all native traces, full/cached consumed-token proofs, prefix-cache proofs, NLL/KL parity metrics, and tokenwise full-vocabulary maximum deltas, target-logit deltas, top-two IDs/logits/margins, and argmax mismatches. Within-path raw-logit hashes across the three repeats distinguish stable path-dependent drift from nondeterministic execution.

The only classifications are `STABLE_PATH_DEPENDENT_NATIVE_PARITY_DRIFT`, `NONDETERMINISTIC_NATIVE_PARITY_DRIFT`, and `NATIVE_PARITY_FAILURE_NOT_REPRODUCED`. This diagnostic does not weaken the original exact-argmax parity gate. The probe performs no optimizer step and reads no adapter or training checkpoint. All owned CUDA allocations must return to strict zero.

No alternate precision or kernel-shape arm is part of v2. If exact repeats show a stable path-dependent difference, a later separately reviewed probe may vary continuation chunk shape while preserving FP32/eager execution to localize sequence-length kernel sensitivity.
