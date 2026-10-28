# Tensor parallelism

TP is a speed knob: no key carries the degree, so a result made at TP 4 is a cache hit for a TP 1 run. Each degree is
bit-reproducible run to run; TP N vs TP 1 differ by bf16 reduction order (long sampled generations diverge after some
tokens, accuracy within rerun noise). Code: `kvt/dist/` (group, collectives, sharded layers), `kvt/models/placement.py`
(layouts), `kvt/pipeline/tensor_parallel.py` (launch). Validation record: `reports/docs_history/TP_VALIDATION.md`.

## How it runs
* One process per GPU under `torchrun` (NCCL; gloo on CPU for tests). Rank 0 alone writes artifacts, ledger rows and
  logs. Logits are identical on every rank, so seeded sampling gives identical tokens and control flow; anything sized
  from local memory is agreed (`tp.agree_min`). Inputs every rank must share (a fit's keys and stage-2 examples, a vLLM
  step's requests, an export's plan) pass `tp.lockstep_check(tag, obj)` before their collectives: a rank that differs
  raises `LockstepError` naming it instead of hanging.
* The receiver is head-sharded (Megatron: q/k/v and gate/up column-parallel, o_proj / down_proj row-parallel +
  all-reduce; embeddings, head, norms replicated). The source is replicated, or sharded too when it does not fit and
  splits. A map applies only the output columns of the rank's local heads (`SlotMap.shard`).
* With a replicated source the ranks split the source prefills and broadcast the slots (stage 2 and stage-1
  capture), bitwise what every rank would compute. Stage-1 fp64 moments that do not fit one GPU are sharded over the
  ranks' hosts (`moments_shard`), gathered on rank 0 for the stats file.
* `kvt step`, `kvt perf` and `kvt fit` started by hand re-launch themselves under `torchrun` at the
  planned degree (the runner passes the plan's source sharding as `KVT_TP_SOURCE_SHARDED`).

## Two-phase steps (source + receiver do not fit together)
`speed.two_phase` (`"auto"`: the planner picks it when the joint layout does not fit within the reserve but each model
fits alone at one degree; `true` / `false` pin it). The runner passes the plan's choice as `KVT_TWO_PHASE`; `--plan`
prints `TWO-PHASE` layouts and a warning. Slots go to pod-local scratch (`speed.scratch_dir`, default
`<hot>/_hot/scratch`), one atomic file per item (resumable), sized from the bytes per token written so far (a fill that
would overflow the disk stops with the numbers), removed when the step succeeds.
* stats: the receiver alone writes its fed target slots per doc (rank 0, gathered heads), is released, then the source
  alone accumulates the moments against them (`capture_moments(targets=...)`): the same sums bit for bit.
* fit: the source alone stores the held-out docs' slots (select stride) and every stage-2 prefix's slots (only the rows
  the receiver reads, repeated rows once; token features re-attached from its embedding table), then the receiver
  trains alone against a `StoredSource` (`kvt/maps/stored.py`): the same losses as the live source. A replicated
  source's ranks split the items. Not covered: `kvt fit --nu` (boundary NLL needs both), `kvt perf`, mapped evals
  on hf (a vLLM-decoded mapped eval exports its prefixes with the source alone instead: `docs/RUN.md`).

## Per family

| family | as receiver | as source |
|---|---|---|
| GQA (Qwen3, Mistral) | heads (a GQA MoE block is refused) | replicated |
| Qwen3.5 / Qwen3.8 | attention + DeltaNet heads, per-slot head plans (`shard_deltanet.slot_plan`) | replicated |
| MLA (GLM-4.7-Flash, GLM-5.3) | heads + whole experts per rank; degree must divide the heads; else expert-only (attention whole, inference only) | heads + experts, or expert-only |
| Gemma-4 | heads | replicated |
| DeepSeek-V4 | heads + sinks, whole output groups, indexer heads (index scores all-reduced before top-k), whole experts per rank (FP4 packed as stored), shared-expert columns; the one K=V head, compressors, mHC and routers whole (`kvt.dist.dsv4`, streamed from the DeepSeek key names); the degree must divide the heads, groups, indexer heads and experts | heads + experts |

## How the degree is chosen (automatic, per step)
`--plan` lists every layout. For each step `placement.tp_layout`: the layer split when the step fits one GPU (TP 1);
else the smallest power-of-2 degree whose ranks split the receiver and fit `(1 - TP_RESERVE)` = 87.5% of a GPU; else
the layer split over `ceil(total / 0.75 M)` GPUs (weights + map + working set, 25% reserve). Controls always plan
without TP. Configs keep `[speed] tensor_parallel = "auto"`; never pin a degree. Plan for another pod with
`kvt run P --plan --gpus 4x288`.

An `"auto"` fit may launch at any fitting degree, TP 1 up to the planned widest (`--plan` shows `gpus=1|2|4`). It
takes the widest within its share of the free GPUs: two ready fits on 4 GPUs run 2+2, a lone fit 4; ready fixed-size
GPU steps behind it keep up to half the free GPUs, a stats step feeding another fit claims a share. Stage-2 state pins
the degree that wrote it. An int `tensor_parallel` fixes the degree. Stats and other steps stay at the smallest layout.

## OOM handling
* A GPU OOM (exit 75, or a rank's `out of memory` ledger error) is retried at once at memory scale `0.5 ** OOMs`
  (`KVT_MEM_SCALE`: every `"auto"` sizer multiplies its room by it). The second OOM widens the layout
  (`runner.wider`: twice the TP degree when the receiver splits, else a layer split over twice the GPUs). A fresh set
  of retries starts again from the planned layout at full memory.
* In-process: decode pools retry once at half the pages (every rank alike); at TP 1 the engine and choice evals
  recover from an OOM without a restart. A host OOM (cgroup `oom_kill`) fails the step at once.

## Env knobs
| variable | effect |
|---|---|
| `KVT_TP_TIMEOUT_S` | collective timeout (default 7200 s, not NCCL's 10 min) |
| `KVT_TWO_PHASE=0/1` | set by the runner: the plan's two-phase choice for a stats / fit step |
| `KVT_TP_SPLIT_SOURCE=0` | every rank prefills every replicated-source doc (A/B check, exact) |
| `KVT_TP_LOCKSTEP=1` | debug: raise when ranks disagree at `tp.lockstep` tags |
| `NCCL_GRAPH_MIXING_SUPPORT=0` | set for rank processes unless already set (faster captured decode graphs) |
| `KVT_FP8_KERNEL_DIR` | local `finegrained-fp8` kernel snapshot (see below) |

## GLM-5.3 launch checklist
1. Weights local before launch (a TP launch never downloads): `python -m kvt weights --model glm5.3` and
   `--model glm4.7-flash` (set `HF_TOKEN` for the Hub rate limit).
2. FP8 kernels without the Hub (8 ranks hit its rate limit): once online,
   `python -c "from transformers.integrations.hub_kernels import lazy_load_kernel; lazy_load_kernel('finegrained-fp8')"`,
   then for the runner `export HF_HUB_OFFLINE=1 KVT_FP8_KERNEL_DIR=$HF_HUB_CACHE/kernels--kernels-community--finegrained-fp8/snapshots/<sha>`.
   Unset, a load takes the one snapshot in `$HF_HUB_CACHE`. MLA decode steps under TP are CUDA graphs (every
   rank captures the same window; a failed capture falls back to eager on all ranks).

Tests: CPU `tests/tp/` (gloo, 2 / 4 ranks, tiny models; TP vs TP 1 logits <= 1e-5), GPU `tests/tp/gpu_validate.py`.
