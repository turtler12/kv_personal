# ifc_LAYOUT: GPU layouts from memory + per-device fast-path fallbacks (2026-10-21)

## Applied in the working tree (frozen interfaces changed; the task required it)
- `ModelSpec.gpus` -> `ModelSpec.weight_gb` (resident weights as loaded, 1e9 B, from a meta build of the pinned
  config; not identity, so no key moves). Every `configs/models/*.toml` updated.
- `PhaseLayout`, `LayoutConfig` and `PairConfig.layout` deleted (pairs no longer hold any GPU layout; the
  `[layout]` tables of the Mistral and GLM pairs and GLM's H200-pod `[speed] teacher_memo_gb = 420` removed).
- `PipelineConfig.gpus: int | "auto"`; every repo pipeline now says `"auto"`.
- New: `kvt.models.placement.{Gpus, Layout, LayoutError, pair_layout, step_layout, stage_tokens,
  kv_bytes_per_token}`, `kvt.models.kernels` (once-per-process fast-path verdicts), `PlanContext.gpus` /
  `.devices()`, `Dag.devices` / `Dag.layouts` (in plan.json too), `kvt run --plan --gpus <n>x<GB>`.
- Docs to sync (not mine): SCHEMAS.md lines 16, 415, 525 still name `PairConfig.layout`.

## Requested (not applied: env / pod setup files are not mine)
**B300 (compute capability 10.3) needs a CUDA >= 12.9 ptxas for Triton.** torch 2.9.1+cu128 ships triton 3.5.1
with a CUDA 12.8 ptxas, which fails on sm_103 ("PTXAS error: Internal Triton PTX codegen error"): the Triton paged
decode and the Inductor fusion then run on their fallbacks (reference decode without CUDA graphs, eager element-wise
ops: correct but slow). Verified on the B300 pod: with `TRITON_PTXAS_PATH` pointing at the ptxas of the pip wheel
`nvidia-cuda-nvcc-cu12==12.9.86` (`nvidia/cuda_nvcc/bin/ptxas`), every Triton check passes and decode is CUDA-graphed.
Proposal:
1. `pyproject.toml`: add `nvidia-cuda-nvcc-cu12>=12.9` (about 40 MB; only its ptxas is used), `uv lock`.
2. `scripts/env.sh`: `P="$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin/ptxas";
   [ -x "$P" ] && export TRITON_PTXAS_PATH="$P"` (a newer ptxas also compiles for every older GPU).
   Note: wheel files may lose the exec bit on extraction (`chmod +x` it in pod_setup.sh if so).
On the B300 pod today: `/root/ptxas-test/x/nvidia/cuda_nvcc/bin/ptxas` (12.9.86) is there, unpacked by me.
