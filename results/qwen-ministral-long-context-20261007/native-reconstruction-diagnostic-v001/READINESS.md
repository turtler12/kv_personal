# Frozen-receiver reconstruction diagnostic preparation

The local comparison core and seven-case design are implemented and independently
reviewed. Four focused CPU tests pass under the existing Torch2.9.1/Transformers4.57.3
runtime. This does not establish real Ministral BF16 equivalence. No diagnostic
GPU job, production fix, new source version, or rollout has been performed.

The four legs compare full prefill, genuine split prefill, reconstruction from
projections captured in that same native prefix call, and existing cache-disabled
capture/reconstruction. Every suffix receives an independent cloned cache. Common
forced histories stop at the earliest prior divergence; these outputs are explicitly
not free generations or task-quality scores. The seven cases are six distinct
natural DEV failures plus one passing32K synthetic control. Repeat each complete
comparison once; preserve all vectors, failures and cache comparisons.

Installed Transformers5 source is recorded in the parent runtime-source JSON.
Its textual RoPE arithmetic matches our formula, but kernel-dispatch decorators
mean source similarity is not proof. No causal defect has been established.

Before GPU use, implement/review a target-only immutable worker and locked launcher.
They must bind design, all input/model/runtime/helper hashes; verify the frozen
natural DEV file and exact synthetic control; load only the pinned receiver onto
cuda:1; acquire all four existing Lily locks; verify prior workers exited and both
GPU UUIDs idle; save full float32 logit vectors and per-layer cache comparisons;
repeat all legs and report reproducibility and peak allocated/reserved memory.
Budget roughly20–25GiB of cache storage plus receiver weights and activations.
No blind retry after partial execution; preserve every attempt and inspect first.

Priority: finish both preregistered v007 training arms and fixed-endpoint DEV
comparison. This diagnostic can use an idle slot afterward; never interrupt them.
Scientific gates, generation cap, scorer and final-data protections remain unchanged.
