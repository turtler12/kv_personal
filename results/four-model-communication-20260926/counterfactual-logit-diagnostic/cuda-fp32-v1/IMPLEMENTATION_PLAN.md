# CUDA FP32 counterfactual diagnostic implementation plan

Status: interface proposal only. This document does not authorize implementation, packaging, upload, model loading, or a GPU run. The existing MPS implementation, its 384 rows, protocols, scorer, and all CUDA native-parity artifacts remain frozen.

## Fixed experiment

The CUDA run consumes the existing `protocol-v4.json`, `selection-v4.json`, and `tokenization-v1.json` without changing their cases, inventories, aliases, thresholds, or classifiers. It produces the same 384 physical rows: six arms by two variants by 32 cases. Wrong-source remains the frozen alias of the counterfactual mapped measurement and never causes another physical call. The existing `scorer.py`, `runtime_validate.py`, `runtime_measure.py`, `runtime_cache.py`, rendering code, adapter code, architectures, and all 13 memory4 execution files remain byte-identical.

The source process runs Qwen FP16 on CUDA, writes the same 64 CPU FP32 content artifacts and manifest, writes a durable completion record, and exits. The supervisor verifies the source PID exited and the manifest/completion hashes before starting the recipient process. The recipient loads Phi checkpoint coefficients on CPU as FP16, verifies that basis, upcasts those exact values to FP32 on CPU, and then transfers the model to CUDA for FP32 execution. The step-04608 adapter remains the exact bound FP32 checkpoint and executes in FP32. No source and recipient model weights coexist.

This migration is a runtime-stack diagnostic. It preserves the frozen scorer gates but does not inherit MPS quality, qualify a route, or promote a model.

## Small additive implementation

Add three implementation modules and focused tests under this directory:

- `cuda_device.py` owns pre-Torch environment checks, CUDA precision configuration, model-loader adaptation, GPU admission and telemetry, per-call cleanup, final workspace cleanup, and dtype evidence.
- `cuda_stages.py` exposes `run_stage(stage, output, plan, core, bundle) -> dict`. It invokes the frozen `runtime_stages.py` source and recipient algorithms under a scoped replacement of only their `_new_runtime`, `_cleanup`, and `_memory` hooks. It also wraps the frozen campaign model and adapter loaders for dtype verification. Every replaced hook is restored in `finally`; each stage is a single-threaded isolated process.
- `cuda_driver.py` is stdlib-only at module import and exposes `run_internal_stage(...)` and `run_supervisor(plan_path, review_path, output)`. It consumes the portable plan built by root, validates it before importing Torch, holds the inherited exclusive lock, launches source then recipient serially, and records process exits and immutable failure evidence.

This scoped hook boundary avoids copying roughly 550 lines of case iteration, provenance, spool, cache, measurement, and scoring code. Tests must prove that the frozen `run_source` and `run_recipient` functions are the executed functions and that only the three declared hooks plus the two loader globals are replaced. If that cannot be demonstrated without state leakage, implementation must stop rather than copy or silently modify the frozen stage algorithms.

Root owns the portable plan builder, bundle packaging, independent review artifact, upload, and launch. The implementation only consumes a reviewed plan and review file.

## Plan interface

The additive driver expects the existing MPS plan-compatible path and binding fields needed by `read_bundle` and the frozen stages, plus this exact CUDA block:

```json
{
  "device": "cuda:0",
  "source_dtype": "float16",
  "recipient_checkpoint_load_dtype": "float16",
  "recipient_execution_dtype": "float32",
  "adapter_dtype": "float32",
  "attention": "eager",
  "cuda": {
    "minimum_free_bytes": 68719476736,
    "allocator_limit_bytes": 55834574848,
    "observed_process_ceiling_bytes": 64424509440,
    "disk_bytes": 32212254720,
    "resident_copy_bytes": 2147483648,
    "spool_bytes": 4294967296,
    "preserved_service_pid": 25085,
    "lock_path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
    "cublas_workspace_config": ":4096:8",
    "gpu_uuid": "<reviewed UUID>",
    "driver_version": "<reviewed driver>"
  }
}
```

The plan binds the three additive modules/tests; the frozen driver, stages, cache, measure, validator, scorer, tokenizer helper; all 13 execution files; config, manifest, checkpoint, protocol, selection, tokenization; both ten-file model manifests; Transformers `cache_utils.py` and `modeling_phi3.py`; and the completed CUDA native-parity release used to justify FP32 recipient execution. The memory4 manifest remains training provenance and is validated for identities, integrity, and token budgets. Its historical `device=mps,dtype=float16` fields are never rewritten or treated as CUDA execution settings; the reviewed CUDA plan is the sole execution-setting authority.

Before importing Torch, the internal stage requires `CUBLAS_WORKSPACE_CONFIG=:4096:8`, rejects `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, sets `NVIDIA_TF32_OVERRIDE=0`, and sets all Hugging Face offline variables. It validates the review, bindings, GPU UUID/driver, free disk, free GPU memory, protected service PID, peer process exclusion, and inherited lock descriptor.

## Runtime construction

`cuda_device.build_runtime(stage, plan, campaign, frozen_stages, output)` returns the same public runtime shape consumed by frozen measurement code: `model`, `tokenizer`, `device`, identities, geometry, EOS fields, trace, `cleanup_callback`, and the existing `ids()`/`sync()` methods.

For source, call the frozen `campaign.ModelRuntime` with `qwen3`, `cuda:0`, `float16`, and `eager`. Validate every floating parameter is CUDA FP16 after placement and preserve the existing forward-provenance hook.

For recipient, call that same frozen constructor under a process-local loader proxy:

1. require the constructor request to be Phi, FP32, eager, offline, safetensors, and the bound local revision;
2. delegate to the original `AutoModelForCausalLM.from_pretrained` with CPU FP16;
3. verify all floating checkpoint parameters are CPU FP16 and produce the canonical FP32-value parameter manifest;
4. call `model.float()` on CPU, verify every floating parameter is FP32 and the canonical manifest is unchanged;
5. return the model to the frozen constructor, which moves it to CUDA and installs its existing trace hook;
6. restore the original loader in `finally`.

The recipient record states “FP32 execution on FP16-valued weights.” It records the coefficient manifest, actual model/config identity, 32-layer/32-KV-head/96-head-dimension geometry, model parameter dtype/device, Torch/Transformers/CUDA/driver/GPU versions, and bound implementation hashes. Loading the BF16 checkpoint directly as FP32 is an error.

Wrap `campaign.load_adapter` only during recipient execution. Delegate to the frozen function unchanged, require the bound step-04608 metadata, require every floating parameter and normalization buffer to be CUDA FP32, and record a canonical state manifest. The wrapper never casts or edits adapter state and restores the original function in `finally`.

## Reuse of frozen stage and measurement behavior

The frozen source algorithm remains responsible for rendering both model views, validating token IDs and semantic geometry, capturing Qwen content, saving CPU FP32 artifacts, accumulating source norms, and writing the source manifest. Source artifacts remain exactly 7,626,424,320 declared bytes across 64 captures; the 2 GiB resident-copy, 4 GiB case-local spool, and 30 GiB disk gates remain unchanged.

The frozen recipient algorithm remains responsible for mapping each case and for all six arms. Its current ordering already enforces the required interventions:

- source-zero calls `zero_content` on CPU FP32 source content before transfer to CUDA and before the unchanged FP32 adapter;
- mapped and source-zero content use the frozen CPU alignment plan and unchanged `mesh_adapter.map_content`;
- target-zero is a separate post-mapping intervention in `_artifact_from_content`;
- `CacheArtifact.from_pairs` stores immutable CPU prefix K/V, and every teacher/generation execution obtains a fresh DynamicCache clone;
- `runtime_measure` records three unique execution IDs and three unique cache IDs per row, verifies the cached prefix before and after legal suffix growth, and records every call;
- mapped and source-zero traces require cache present, `prefix_tokens_forwarded=0`, `used_native_prefix=false`, `generated_native_prefix=false`, and `source_only=true` on every call;
- full-native, split-native, zero-target, and no-context retain their existing distinct semantics.

`runtime_validate.validate_runtime_row`, per-case `scorer.validate_rows`, final `scorer.score_rows`, raw-row ordering, and failure retention are called unchanged. CUDA dtype and precision evidence is additive process/stage evidence. If supplemental row provenance is needed, it may add only `runtime_provenance.execution_dtype` and `coefficient_basis`; an acceptance test must first prove the frozen validator and scorer accept those fields without changing any score. Otherwise dtype evidence stays outside rows.

## CUDA controls and cleanup

Both stages set TF32 off for matmul and cuDNN, float32 matmul precision `highest`, deterministic algorithms on, flash and memory-efficient SDP off, math/eager SDP on, FP16 reduced-precision reduction off, and FP16 accumulation off. No autocast is used. Source operands and cache are FP16; source content remains FP32. Recipient model, adapter, mapped content, native/mapped caches, and scored logits are FP32. Forward hooks fail on a wrong model/cache/logit dtype or device before a row is written.

Before either model load, require at least 64 GiB free and enforce the reviewed 52 GiB allocator limit with an 8 GiB non-allocator margin under the 60 GiB observed own-process ceiling. Sample Torch allocated/reserved/peaks and own-process `nvidia-smi` memory at model load, each completed case, and stage cleanup. Missing process telemetry fails closed.

The normal physical-call callback synchronizes, clears process-local cuBLAS workspaces through the pinned Torch 2.7 hook, empties only unused allocator blocks, and records the live model baseline; it does not require zero while model/adapter weights are resident. At stage return, the scoped runtime, model, adapter, caches, hooks, and temporaries leave their helper frames. Then collect, synchronize, record allocated-before-clear, require and call `torch._C._cuda_clearCublasWorkspaces()`, collect, `empty_cache`, synchronize, and require `memory_allocated()==0`. Reserved bytes and the CUDA context process floor are recorded but need not be zero. Write per-stage scientific evidence before final cleanup and write cleanup evidence even when the zero gate fails.

## Driver sequencing and failure contract

The supervisor acquires the persistent nonblocking CUDA lock once and passes its descriptor to both children. It rejects any compute PID other than the protected service and its own process tree. It launches source, waits for exit, writes source exit/result hashes, verifies the PID is absent, verifies source `DONE` and source manifest, and only then launches recipient. A source failure makes recipient launch impossible.

Each child writes `RUN`, append-only memory telemetry, a stage result, `DONE` on success, or `FAILED` with exception type and allocator observations. Existing output paths are never overwritten. A failed case keeps its temporary spool and prior raw rows. A successful case deletes only its validated temporary spool. The final supervisor release binds raw rows, score, stage results, terminal logs, exits, and independent review, while keeping `quality_certified=false` and `promotion_allowed=false`.

## CPU verification before review

Focused tests use tiny CPU Phi/Qwen doubles and the existing tiny real-transformer fixtures; they never load production weights or call CUDA.

They must prove:

1. exact 32-case order, 384 physical inventory, and alias inventory come from the frozen protocol;
2. source and recipient are separate child processes and recipient cannot launch before verified source exit;
3. the source constructor requests FP16 while the recipient loader performs CPU FP16 then FP32, with equal canonical coefficient manifests;
4. adapter state stays FP32 and bit-identical;
5. only the declared frozen-stage hooks/loaders are replaced and all are restored after success and failure;
6. source-zero occurs before adapter mapping; target-zero remains after mapping;
7. mapped/source-zero executions retain fresh-cache, immutable-prefix, source-only, and zero-prefix-forwarding evidence;
8. the frozen validator and scorer accept a synthetic complete 384-row CUDA inventory and reject missing, duplicate, extra, reordered, or malformed evidence without threshold changes;
9. resident, spool, disk, peer-process, protected-service, lock, dtype/device, precision, and offline gates fail before model loading;
10. per-call cleanup records a nonzero live-model baseline, final cleanup calls the pinned cuBLAS workspace hook in order, and residual allocation after the hook still fails;
11. failures preserve stage, allocator, raw-row, and case-spool evidence; and
12. no MPS API, network call, pretrained download, or quality/promotion path is reachable.

After implementation, run the focused CPU pytest, Ruff, Pyright, CLI plan validation, and a CPU-only frozen-bundle import probe. Root then owns independent review, packaging, upload approval, and the sole CUDA launch.

## Known implementation boundary

The scoped frozen-stage hook is the smallest design that preserves the validated scientific path. Its main risk is private-function coupling. The implementation will bind exact frozen stage hashes and test hook restoration and call identity. If the frozen stage accesses an unpatched MPS-only path or the loader proxy cannot prove FP16-basis equivalence, stop and report the boundary; do not copy the whole stage, weaken evidence, alter the protocol, or reinterpret the run.
