# Fast paths and their fallbacks

Every place kvt can take a slower path than the fastest one it has. "Loud" = how it showed before `kvt.slow` (all now report as above); cost =
the slowdown when it triggers (measured where a number exists, else an estimate).

## Strict by default (`kvt/slow.py`)
* Every fallback below calls `kvt.slow.report(what, why)`: one `SLOW PATH <what>: <why>` WARNING per process, a line
  in the step's `runs/<p>/logs/<step>/<pod>-<attempt>.slow.jsonl` (`$KVT_SLOW_LOG`, set by the runner), and on a hot
  path a `SlowPathError` (no retry) unless `[speed] allow_slow` (fnmatch patterns over `what`, e.g.
  `["kernel torch grouped_mm experts"]`, `["eager decode"]`) or `KVT_ALLOW_FALLBACK=1` allows it. CUDA only: a CPU run is not
  a fallback. Hot: every `kernel <name>` verdict (`kernels.decide` / `record`), `kernel sdpa` (math only left),
  `kernel triton paged decode` (Triton missing), `eager decode` (with its cause), `DeltaNet kernels` (fla missing),
  `DeltaNet backward` of the chunk kernel (probe failed, unprobed under TP). Cold (report only): `DeltaNet conv`
  (causal_conv1d missing), `vllm prefix on gpu` (a served mapped arm's prefix build on the source GPU ran out of
  memory: it and the rest of the step build in host RAM). The recurrent kernel's backward (fla has none) is not a fallback.
* `kvt status` / `scripts/board.py`: one alert per distinct report, `slow path <what>: <why> [refused|allowed|cold]
  (<n> steps, e.g. <step>)`; a running step with reports shows `SLOW` before its label. Each step prints
  `fast paths: {<path> @ <device>: null | reason}` at its end (also in the `.slow.jsonl`); a map record keeps them as
  `fast_paths`.
* Engine heartbeat (`kvt.gen.base.Heartbeat`, HF engine and vLLM client): every 60 s `engine heartbeat <engine>: rows
  R (r/min, r/min overall), decode T tok/s, mean width W of S slots, queued Q, up Xs` in the step log. Alerts: `decode
  width <1.5 while N rows queued`, and rows/min since the start below `[runner] decode_floor_rows_per_min` (0.5)
  after `decode_floor_after_s` (900 s) with rows queued.
* Plans list every generate-eval backend (`generate-eval backends:`) and `SLOWER:` lines for hf ones that `"fastest"`
  would move to a vLLM server; `kvt status` alerts `slower backend: ...` while such steps are not done.
* Not reported: explicit choices (`cuda_graphs = false`, choice evals, `tensor_parallel = "off"`), SDPA backends while
  one fused backend works.
* Known to need `allow_slow` today (strict fails them): GLM MoE on B300 (`kernel torch grouped_mm experts`: padded bmm),
  layer-split or MoE-GQA decodes (`eager decode`), any pod without fla for Qwen3.5 / 3.8 (`DeltaNet kernels`).

## Kernels (one verdict per process and device, `kvt.models.kernels.decide`)
| Fast path | Where | Trigger | Loud | Cost |
|---|---|---|---|---|
| DeltaNet fla kernels (no grad + grad) | `kvt/models/gated_delta.py` `Dispatch.__init__` (`falls_back`) | fla not installed: transformers binds its torch chunk / recurrent functions | silent | stage 2 ~3x per step and OOM at TP2 (CLAUDE.md); the kernel alone ~10x |
| DeltaNet fla backward | `gated_delta._decide` | probe raises or rms ratio > 0.05 | log.warning | as above, stage 2 only |
| DeltaNet fla backward under TP | `gated_delta.fast_backward` | TP active and `probe` not called first | silent | as above (`warm` probes before stage 2) |
| DeltaNet conv (causal_conv1d) | `kvt/models/qwen3_5.py` `_fold_range` | causal_conv1d missing: transformers binds `None` (fold raises) or its torch conv | none / raises | conv only, small |
| Triton paged decode | `kvt/models/paged.py` `fast` | no CUDA, Triton not importable (silent), or check fails (warning) | silent / warning | the reference gathers + syncs every step and disables CUDA graphs: decode several x |
| Triton paged decode (window / ring / wide heads) | `paged.fast(wide=True)` | as above, Gemma 4 / Qwen3.5 (head_dim > 128) | silent / warning | as above |
| SDPA fused backends | `kvt/models/base.py` `sdpa_backends` | a fused backend fails its check (falls to the next; math last); B300 (sm_103, cuDNN 9.10): cuDNN builds no plan, flash / efficient pass (expected, not reported) | warning per backend | none while one fused backend works; math only: prefill several x |
| flash varlen (packed stage 2) | `kvt/models/gqa.py` `_packed_attention` | no flash for the shape or check fails | warning (check) / silent (shape) | one attention per segment, ~1.2x stage-2 step |
| inductor fusion | `kvt/models/fuse.py` `fuse_elementwise` | compile check fails | warning | ~1.1-1.25x prefill / step |
| bf16 GEMM fp32 out | `kvt/gemm.py` `mm32` | check fails | warning | fp32 matmul, moments ~2x |
| torch grouped GEMM (MoE experts) | `kvt/models/mla_dsa.py` `bf16_experts` | probe fails (B300: every logged verdict is `cublasCreate(handle)` failing in the probe process) | warning | padded bmm / per-expert mm, small |
| ptxas for the GPU arch | `kernels.ensure_ptxas` | no ptxas knows the arch | warning | every Triton path above falls back |

## Decode engine (`kvt/engine/padded.py` `PaddedEngine._decode`)
| Fast path | Trigger | Loud | Cost |
|---|---|---|---|
| CUDA-graph decode | `state.graphable` False: multi-device layer split, MoE GQA family (`GqaFamily.graphs`), Triton paged decode unavailable, CPU | warning only when `speed.cuda_graphs = true`; silent under `"auto"` (the default) | ~2-3x decode (Mistral-128B: layer-split eager 304 tok/s vs TP4 graphs 846) |
| CUDA-graph decode | capture raises (or fails on another TP rank) | warning (`kernels.record`) | as above, rest of the stream |
| CUDA-graph decode | `speed.cuda_graphs = false` | silent (explicit choice) | as above |
| choice evals | `kvt/evals/choice.py`: `cuda_graphs=False`, one step per request | by design | none (one step) |
| inductor fusion in eager steps | `fuse.eager()` around eager steps | by design | none |

## Placement / tensor parallelism
| Path | Where | Trigger | Loud | Cost |
|---|---|---|---|---|
| layer split instead of TP | `kvt/models/placement.py` `tp_layout` | `tensor_parallel = "off"`, or no power-of-2 degree fits | plan | eager decode (above) + one GPU busy at a time |
| TP decode graphs | `PaddedEngine._decode` (`tp.agree_min`) | any rank's state not graphable | silent | eager on every rank |
| unprobed DeltaNet backward under TP | above | | silent | reference kernel |

## Backends (configs; `kvt/evals/arms.py` `resolve_arms`, `kvt/config/load.py` `_auto_backends`)
Backend `"fastest"` (docs/RUN.md) picks the vLLM server where one fits; plans and `kvt status` name every hf step it
would move (`SLOWER:` / `slower backend:`). Existing pipelines keep their explicit backends.

| Choice | Trigger | Loud | Cost |
|---|---|---|---|
| mapped arm on hf although a vLLM server of the receiver exists (`configs/vllm.toml`, plugin in `kvt_vllm.arch`) | `mapped` / `backends.mapped` unset or `"hf"` | silent | kvt HF decode vs vLLM: several x at long context, and HF needs the receiver's weights on the step's GPUs |
| source prefill on hf although a capture server of the source exists | `source_backend` / `backends.source` unset | silent | source weights + prefill on the step's GPUs; vLLM prefill faster, step needs only the map |
| native arm on hf although a vLLM server of the model exists | `backends.natives` = `"hf"` / `"auto"` without an OpenRouter pin | silent | as mapped |
| native on OpenRouter vs local | `"auto"` with an OpenRouter pin | explicit | remote, rate-limited (`rpm`, `workers`); other key |
| choice evals | always hf (`native_backend`: option NLL needs prompt logprobs) | by design | prefill only |
| vLLM server down | `kvt/gen/vllm.py` health check | raises (step fails, retries) | no slow path |

## Prefill sizes
| Knob | Where | Effect |
|---|---|---|
| `speed.prefill_chunk` / `ModelSpec.prefill_chunk` | `registry.resolve_prefill_chunk` | chunked prefill bounds memory; smaller chunks cost relaunch overhead (models' own values) |
| `VllmServer.build_chunk` | `kvt/gen/vllm.py` | source tokens per mapped-prefix range |
