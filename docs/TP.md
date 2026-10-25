# Tensor parallelism: design spec (built on branch `tp` 2026-10-22, promoted to lily; pre-TP lily = tag `backup/pre-tp-20261022`)

Goal (user, 2026-10-22): models too big for one GPU (Mistral-Medium-3.5-128B, later GLM-5.3, Qwen3.5) run FAST for
generation, stage-1 capture and stage-2 training, on any GPU type (H200 / B200 / B300; sizes from device memory). TP is
a SPEED knob only: no result / answers / map key changes, so existing results stay valid. TP = 1 is today's code path
(identity collectives), so single-GPU models are unchanged. Branch `tp` mirrors lily; lily stays usable.

Why our own TP (not vLLM): one multi-GPU path for generation AND training (vLLM has no backward), same receiver numerics
as the map was trained against, one venv (vLLM pins torch 2.13 vs our 2.9.1).

**Status (2026-10-22, second fixer pass).** Built and tested for Qwen3 / Mistral (GQA), Qwen3.5
(attention + DeltaNet) and GLM-4.7-Flash / GLM-5.3 (MLA + DSA + MoE): CPU gloo TP2 / TP4 vs TP1 at 1e-5 (`tests/tp`),
GPU checks on 4x H200 (`docs/TP_VALIDATION.md`: Qwen3-8B / 32B, Mistral-128B logits, decode, stage 2, evals; GLM and
Qwen3.5 numbers in the builders' tests `tests/tp/test_glm.py` / `test_qwen35.py`). `SpeedConfig.tensor_parallel`
defaults to `"auto"` on this branch (since the 4x H200 validation); a pipeline (`[speed] tensor_parallel = ...` in its
TOML) or a pair sets `"off"` (the layer split) or an int. `"auto"` = the layer split when the step fits one GPU (TP 1, today's path), else the smallest power-of-2 degree
that fits `0.875 x` GPU memory (`placement.TP_RESERVE` = 12.5 %; the layer split keeps 25 %), else the layer split
again (e.g. the 128B on 3 GPUs). An int forces that degree (into the reserve if it must, never past the GPU; a plan
error when the model does not split). Control steps are always
planned without TP.

Per family (receiver = head-sharded; source = replicated, or sharded too when it does not fit and its slots stay whole):

| family | TP as receiver (stage 1, stage 2, evals) | TP as source | notes |
|---|---|---|---|
| Qwen3 / Mistral (GQA) | heads (a GQA MoE block is refused: the GQA expert-parallel path was removed 2026-10-23) | replicated only | a head-sharded GQA source would need gathered slots in the bridge |
| Qwen3.5 | attention + DeltaNet heads; maps / captures / stage 2 per slot (`shard_deltanet.slot_plan`) | replicated only | 0.8B / 4B fit one GPU: TP only with an explicit int |
| GLM-5.3 / GLM-4.7-Flash (MLA) | heads + experts (degree must divide the heads) | heads + experts, or expert-only | Flash's 20 heads on 8 ranks: expert-only (attention whole, inference only) |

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
  from LOCAL memory (pool sizes, slot counts, pack bytes) goes through `tp.agree_min(x)`.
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
tp.agree_obj(obj, src=0) -> obj    # rank src's picklable object on every rank
tp.lockstep(tag: str, value) -> None   # debug (KVT_TP_LOCKSTEP=1): raise if ranks disagree
# autograd (Megatron f / g):
tp.copy_to(x)      # fwd identity, bwd all-reduce   (input of a column-parallel linear)
tp.reduce_from(x)  # fwd all-reduce, bwd identity   (output of a row-parallel linear)
tp.gather_last(x)  # fwd all-gather on the last dim, bwd slice
from kvt.dist.shard import kv_slice, q_slice, ColumnParallelLinear, RowParallelLinear, shard_gqa_model
from tests.tp.launch import spawn        # spawn(fn, world, backend="gloo") -> run fn(rank) in `world` processes (tests)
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
  pgid, CUDA_VISIBLE_DEVICES = the step's GPUs; rank 0 writes. `kvt perf` runs under torchrun too. By hand
  (`kvt/cli.py`): a plain `kvt step` of a node planned with `Resources.tp` > 1 re-launches itself under torchrun
  (with the plan's `SOURCE_TP_ENV`); `kvt answers|fit|eval|score P` run such a node as a torchrun `kvt step`
  child; `kvt perf` and `kvt fit --stage1-only` (nu sweep) re-launch at the recipe's planned training degree
  (`kvt.perf.perf_degree`, as the DAG plans stats / fit nodes). `--from-runner` never re-plans.
* TRAIN+CAPTURE: `kvt/train/**`, `kvt/methods/**`, `kvt/stats/**`, `kvt/fit.py`, `tests/tp/test_train_capture.py`.
  Stage 2: with a replicated source the ranks split the source prefills (`PairObjective.schedule`: a window of up
  to N packs, rank i prefills pack i and broadcasts its slots; `Stage2Speed.ahead_bytes` = half the slack a pack
  leaves; bitwise the slots every rank computed before; `KVT_TP_SPLIT_SOURCE=0` turns it off). Per-rank teacher memo
  (host budget / N), grads of column-sliced map outputs stay local, shared adapter
  params (low-rank A, mlp U) all-reduced, identical loss on every rank, `resolve_speed` via agree. Stage-1 capture:
  all-gather each layer's K/V heads; the fp64 moment sums stay whole on every rank's own GPU when they fit (0.8
  rule, as before), else they are SHARDED over the ranks (`stats.moments.plan_for`, `SpeedConfig.moments_shard`):
  each rank accumulates an equal share of the G / C columns on its host (staged K-doc adds; on its own GPU first only
  with the opt-in, not GPU-validated `moments_gpu_shard`), and the whole tensors are gathered (sent per piece) onto
  rank 0's host for checkpoints and the stats file, or onto every rank's host when the fit solves next (then moved to
  the solve device a reload would pick); rank 0 writes; a replicated source's
  slot-cache misses are split over the ranks too (`capture.Lookup.slots_split`: groups of N docs, rank i prefills
  the i-th miss at batch 1 with the agreed chunk and broadcasts its slots; bitwise the moments of every rank
  prefilling every doc, CPU-tested; off with `KVT_TP_SPLIT_SOURCE=0` or when N docs' source slots exceed 10 % of free
  GPU memory). Capability hooks (`o_proj_inputs`,
  `attention_probe`, `per_layer_capture`) gather heads.
* MLA (`kvt/dist/mla.py`, `kvt/dist/moe.py`): heads column / row as above, `q_a_proj` / `kv_a_proj_with_mqa` /
  norms / DSA indexer / router replicated (the latent cache and the indexer's top-k identical on every rank), whole
  experts per rank (expert parallel: one all-reduce per MoE block), streamed sharded load (`load_sharded`; rank 0
  resolves the LOCAL snapshot only, `cached_checkpoint`: never a download inside a TP launch). `adapter.tp` = one
  replicated KV head (`n_kv = 1`). Expert-only mode (`mla_mode`: the world does not divide the heads): attention whole
  on every rank, experts and dense widths split; for inference only (a training load refuses it, the planner never
  plans a training receiver that way). FP8 linears / experts on a rank run Triton (`mla_dsa.triton_fp8`), the same
  kernels transformers forces on the multi-device layer split.
* Load speed (exact, any degree): a streamed GQA checkpoint (Mistral-128B FP8) is read as each rank's slice
  (`stream_state_dict(cut_of=...)`: `get_slice`, per-tensor FP8 dequantized after slicing; a block-scaled FP8 tensor
  is still read whole then cut): TP4 load 24-26 s -> 11 s per rank, 795 / 795 tensors `torch.equal`. Transformers'
  FP8 preprocessing (meta model at TP > 1, `from_pretrained` at TP 1) runs under `mla.fp8_regex_cache`: GLM-5.3's 541
  `modules_to_not_convert` keys (1082 regexes) thrashed Python's 512-entry `re` cache, 39 s -> 2 s per load, same
  1660 modules (types / shapes / dtypes).
* Qwen3.5 (`kvt/dist/shard_deltanet.py`): attention like GQA, DeltaNet by value head with the key heads of their
  groups. Each slot has its own head geometry (`slot_plan`: `k` / `v` attention KV heads, `q_pre` / `k_pre` DeltaNet
  key heads, `v_pre` / `a` / `b` value heads, `h` replicated): `SlotMap.shard` / `gather_heads`, `TrainableMap`,
  `GradSync` (per-slot replication), `stats.gather.full_cache` / `gather_slots` all go through it.
* Runtime memory (`kvt/engine/padded.py`): before a decode state is sized the adapter's `prepare_decode` runs (GQA
  fuses q / k / v) and free segments return to the driver; the budget is capped by FREE memory less 10 % and 1 GiB; a
  failed pool allocation retries once at half the pages (every rank alike). A budget that holds fewer pages than
  the longest request raises `torch.OutOfMemoryError` on every rank (the pages are agreed), so the runner records an
  OOM like any other (the retry runs at half the memory scale, the second widens the layout). `placement.sync_all()` in a rank process
  synchronises only `tp.device()` (another ordinal would open a CUDA context on a full GPU).
* Process group (`kvt/dist/group.py`): collective timeout 2 h (`KVT_TP_TIMEOUT_S`), not NCCL's 10 minutes. The
  runner hands the plan's source sharding to the ranks (`KVT_TP_SOURCE_SHARDED`; a hand-launched step re-derives it).
  Rank processes run NCCL with `NCCL_GRAPH_MIXING_SUPPORT=0` (unless the environment sets it): no serialization nodes
  inside captured decode graphs (same kernels, bitwise-equal tokens, faster decode: `docs/TP_VALIDATION.md`). NCCL's
  condition for that, no eager collective while a graph launch is outstanding, is kept by the group: the engine
  reports every replay (`tp.graph_launched()`) and the next eager collective first synchronizes that stream.
* Runner GPUs: a step's planned devices are mapped through the runner's own `CUDA_VISIBLE_DEVICES`
  (`runner.visible_devices`), so two runners started on `0,1` and `2,3` use their own GPUs.
* Reproducibility across degrees: each degree is bit-reproducible run to run, but TP N and TP 1 differ by bf16
  reduction order (the row-parallel all-reduce), so sampled / long greedy generations diverge after some tokens
  (Qwen3-8B answers: 1/12 texts identical TP2 vs TP1; accuracy within TP1 rerun noise). Keys do not carry the degree
  (TP is a speed knob), so an answer set or a generated eval made at TP 2 is a cache hit for a TP 1 run, like a rerun
  on another GPU type. A forced int degree on a pair that fits one GPU only serializes the DAG (every step holds N
  GPUs; per-step times about equal): use `"auto"` there.

## GLM-5.3 launch checklist (morning)
1. Weights in the local caches BEFORE launch (a TP launch never downloads; rank 0 refuses a missing shard with a
   `kvt weights` hint): `python -m kvt weights --model glm5.3` and `--model glm4.7-flash` (745 + 60 GB; set `HF_TOKEN`
   for the Hub rate limit).
2. FP8 kernels without the Hub (needed at TP 1 too: every process otherwise resolves `kernels-community/finegrained-fp8`
   on the Hub and 8 ranks hit the 429 rate limit). Once, online:
   `python -c "from transformers.integrations.hub_kernels import lazy_load_kernel; lazy_load_kernel('finegrained-fp8')"`;
   then export for the RUNNER (every step inherits it, TP or not):
   `export HF_HUB_OFFLINE=1 KVT_FP8_KERNEL_DIR=$HF_HUB_CACHE/kernels--kernels-community--finegrained-fp8/snapshots/<sha>`
   (`HF_HUB_OFFLINE=1` alone fails: the kernels package cannot resolve its version spec offline). Unset, every
   GLM-5.3 load still takes the ONE snapshot in `$HF_HUB_CACHE` (`mla_dsa.fp8_kernel_dir`). Exact commands:
   `docs/GLM_MORNING.md`.
3. Degree: `configs/pipelines/archive/glm.toml` sets no `[speed]`, so it runs the default `"auto"` (`"off"` = the layer
   split; an int forces a degree); check `python -m kvt run configs/pipelines/archive/glm.toml --plan --gpus <N>x<GB>`. Planned on
   2026-10-22 (fit = train step, map evals = infer step, 32768 tokens):

   | pod | `"auto"` (TP_RESERVE 12.5 %, 2026-10-22 evening) |
   |---|---|
   | 8x H200 (141) | TP 8 fit + evals, Flash expert-only sharded: 10.4 + 98.3 GB + 11.1 (train) of 123.4 usable |
   | 8x B200 (180) | TP 8 fit + evals, Flash expert-only sharded (10.4 + 98.3 GB) of 157.5 usable |
   | 4x B300 (288) | TP 4 fit + evals, Flash head-sharded 4 ways: 16.1 + 190.8 + 11.1 GB of 252 usable |
   | 8x B300 (288) | TP 4 fit + evals (as 4x B300) |

   The nu sweep (`kvt fit --stage1-only`) re-launches at the fit's degree (`kvt.perf.perf_degree`) and its ranks
   re-derive the same source sharding. `[speed] tensor_parallel = "off"` in the PAIR file
   (`configs/pairs/glm4.7-flash__glm5.3.toml`) returns both the pipeline and the sweep to the layer split.
4. Caveat: MLA decode is eager under TP (no CUDA graphs; ~94 NCCL calls per step on Flash), so the decode win for
   GLM is unproven beyond equal step time on the 4-layer cut; the first steps at a new degree pay FP8 Triton autotune.

## Testing (light, per the user): no exhaustive suites
* CPU: `tests/tp/` with `tests.tp.launch.spawn` (gloo, 2 / 4 processes, tiny random Qwen3 / ministral3 /
  Qwen3.5 / GLM fp32): TP vs TP1 logits ≤ 1e-5 relative, greedy tokens identical, gathered caches / grads equal
  (`spawn` returns any `torch.save`-able result, read while the ranks run).
* GPU (4x H200 when the user gives it): Qwen3-8B TP2/TP4 vs TP1 logit KL at bf16 noise; Mistral-128B decode tok/s and
  stage-2 s/step TP4 vs the layer split.
* Run tests on a pod with `bash scratchpads/cleanup/podtest.sh <agent-id> <cmd>` (syncs THIS worktree; default pod the
  4x H200 TP pod; GPU commands under `flock /root/gpu.lock`, CPU ones with `CUDA_VISIBLE_DEVICES=`). No heavy Python on
  the lead VM. Never `pkill -f` patterns that match your own command line.
