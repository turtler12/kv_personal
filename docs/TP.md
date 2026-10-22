# Tensor parallelism (branch `tp`): design spec every agent builds to

Goal (user, 2026-10-22): models too big for one GPU (Mistral-Medium-3.5-128B, later GLM-5.3, Qwen3.5) run FAST for
generation, stage-1 capture and stage-2 training, on any GPU type (H200 / B200 / B300; sizes from device memory). TP is
a SPEED knob only: no result / answers / map key changes, so existing results stay valid. TP = 1 is today's code path
(identity collectives), so single-GPU models are unchanged. Branch `tp` mirrors lily; lily stays usable.

Why our own TP (not vLLM): one multi-GPU path for generation AND training (vLLM has no backward), same receiver numerics
as the map was trained against, one venv (vLLM pins torch 2.13 vs our 2.9.1).

**Status (2026-10-22, fixer pass):** CPU tests pass (`tests/tp`, 26); nothing has run on a GPU yet. So
`SpeedConfig.tensor_parallel` defaults to `"off"` (CLAUDE.md rule 7): a pipeline or pair opts in with `"auto"` or an
int. Flip the default to `"auto"` only after the GPU smoke passes: TP2 Qwen3-8B decode with cuda_graphs on vs TP1, plus
one stage-2 step with recompute on and off. `"auto"` falls back to the layer split when no power-of-2 degree fits the
pod (e.g. the 128B on 3 GPUs). Control steps (fit and eval) are always planned without TP.

## Model (Megatron style, one process per GPU)
* Process group: one process per GPU, `torch.distributed` NCCL on CUDA (gloo on CPU for tests). Env `RANK`,
  `WORLD_SIZE`, `LOCAL_RANK`, `MASTER_ADDR`, `MASTER_PORT` (torchrun conventions). Rank r uses `cuda:{LOCAL_RANK}`.
* Receiver (and any model that does not fit one GPU) is sharded by HEADS: rank r holds KV heads
  `kv_slice(n_kv, world, r)` and the query heads grouped with them; q/k/v and gate/up are column-parallel, o_proj and
  down_proj row-parallel (+ all-reduce); embeddings, lm_head, norms, rotary replicated. World size must divide n_q; when
  world > n_kv, KV heads are replicated (rank r holds kv head `r * n_kv // world`), as vLLM.
* The SOURCE model (small) and the map's frozen base are replicated or column-sliced per rank (see maps below).
* Logits are identical on every rank (replicated lm_head on identical inputs after all-reduce), so sampling with our
  seeded per-row uniforms gives identical tokens on every rank: every rank runs the same control flow. Anything derived
  from LOCAL memory (pool sizes, slot counts, pack bytes, OOM halving) goes through `tp.agree_min(x)`.
* Rank 0 alone writes artifacts, ledger rows, heartbeats, logs; other ranks compute and discard.

## Interfaces (package `kvt/dist/`, owned by the CORE agent; others import, never edit)
```python
from kvt.dist import tp            # module-level singleton, world 1 until init
tp.init_from_env() -> None         # no-op when WORLD_SIZE unset or 1
tp.rank, tp.world, tp.is_main      # ints / bool
tp.device() -> torch.device        # cuda:{LOCAL_RANK} or cpu
tp.all_reduce(t) -> t              # in place SUM, identity at world 1
tp.all_gather(t, dim) -> Tensor    # concat of every rank's t along dim
tp.broadcast(t, src=0) -> t
tp.agree_min(x: int) -> int        # MIN over ranks
tp.agree_obj(obj) -> obj           # rank 0's picklable object on every rank
tp.lockstep(tag: str, value) -> None   # debug (KVT_TP_LOCKSTEP=1): raise if ranks disagree
# autograd (Megatron f / g):
tp.copy_to(x)      # fwd identity, bwd all-reduce   (input of a column-parallel linear)
tp.reduce_from(x)  # fwd all-reduce, bwd identity   (output of a row-parallel linear)
tp.gather_last(x)  # fwd all-gather on the last dim, bwd slice
from kvt.dist.shard import kv_slice, q_slice, ColumnParallelLinear, RowParallelLinear, shard_gqa_model
from kvt.dist.launch import spawn       # spawn(fn, world, backend="gloo") -> run fn(rank) in `world` processes (tests)
```

## Ownership (files each agent may edit; everything else read-only)
* CORE: `kvt/dist/**`; `kvt/models/gqa.py` (sharded loading: slice each checkpoint tensor while streaming / from
  `from_pretrained` on CPU, adapter `n_heads` / `n_kv` / CacheSpec slot widths = LOCAL), `kvt/models/placement.py`
  (`tp_layout`: smallest power-of-2 N dividing n_q with per-rank bytes ≤ (1 - RESERVE) * M; layout table for --plan),
  `kvt/config/schema.py` (`SpeedConfig.tensor_parallel: "auto" | "off" | int`), `kvt/config/keys.py`
  (tensor_parallel in FORBIDDEN_FIELDS), `tests/tp/test_core.py`.
* DECODE: `kvt/engine/padded.py`, `kvt/models/gqa_decode.py`, `kvt/models/paged.py`, `kvt/engine/base.py`,
  `tests/tp/test_decode.py`. Pools hold local heads; every memory-derived size through `tp.agree_min`; CUDA graphs
  with NCCL all-reduce inside (fallback eager, logged); greedy + sampled tokens identical across ranks.
* MAPS+RUN: `kvt/maps/**`, `kvt/evals/**`, `kvt/gen/**`, `kvt/pipeline/**`, `kvt/cli.py`, `kvt/perf.py`,
  `tests/tp/test_maps_run.py`. Mapped cache: each rank applies only its OUTPUT head columns of the map (W, y_mean,
  adapter B / V column-sliced), source replicated; `from_slots` builds local heads. Runner: a TP step launches
  `world` rank processes (`python -m torch.distributed.run --standalone --nproc-per-node N -m kvt step ...`), one
  pgid, CUDA_VISIBLE_DEVICES = the step's GPUs; rank 0 writes. `kvt perf` runs under torchrun too.
* TRAIN+CAPTURE: `kvt/train/**`, `kvt/methods/**`, `kvt/stats/**`, `kvt/fit.py`, `tests/tp/test_train_capture.py`.
  Stage 2: per-rank teacher memo (host budget / N), grads of column-sliced map outputs stay local, shared adapter
  params (low-rank A, mlp U) all-reduced, identical loss on every rank, `resolve_speed` via agree. Stage-1 capture:
  all-gather each layer's K/V heads, rank 0 accumulates fp64 moments. Capability hooks (`o_proj_inputs`,
  `attention_probe`, `per_layer_capture`) gather heads.
* Not tonight: GLM-5.3 (MLA + DSA + MoE: expert parallel), Qwen3.5 DeltaNet (after the qwen35 merge lands on lily).

## Testing (light, per the user): no exhaustive suites
* CPU: `tests/tp/` with `kvt.dist.launch.spawn` (gloo, 2 processes, tiny random Qwen3 / ministral3 fp32): TP2 vs TP1
  logits ≤ 1e-5 relative, greedy tokens identical over 32 steps, gathered caches / grads equal.
* GPU (4x H200 when the user gives it): Qwen3-8B TP2/TP4 vs TP1 logit KL at bf16 noise; Mistral-128B decode tok/s and
  stage-2 s/step TP4 vs the layer split.
* Run tests on a pod with `bash scratchpads/cleanup/podtest.sh <agent-id> <cmd>` (syncs THIS worktree; default pod the
  2x B300, whose GPUs are busy with Mistral evals: CPU tests only there, `CUDA_VISIBLE_DEVICES=`). No heavy Python on
  the lead VM. Never `pkill -f` patterns that match your own command line.
