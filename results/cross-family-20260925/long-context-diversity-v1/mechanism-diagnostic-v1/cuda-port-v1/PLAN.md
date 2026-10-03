# CUDA port plan for the training-only mechanism diagnostic

Status: planning and input mapping only. This is a new platform-port experiment that requires a separately frozen protocol, CPU validation, and independent implementation/resource review. It is not a retry of `mps-v1`, does not reopen any held-out evaluation, and does not change the four-model task scope. No model, capture tensor, upload, or GPU process was used to prepare this plan.

## Purpose and preserved failure

The frozen local run `mechanism-diagnostic-v1/mps-v1` is terminal evidence. It passed launch admission at 84% system memory free and child pre-load admission at 80%, then failed the unchanged 70% post-load memory gate at 35% after loading the target and mapper. Disk still passed and no measurement row was produced. The CUDA port must bind that failure tree, its exit records, `diagnostic-readout-v1.json`, and an independent process-release record. It must never edit, replace, or present itself as continuation of the local output.

CUDA is proposed because model residency is separated from the host-memory gate. The numeric 70% host-memory threshold and its check points remain unchanged: before model load, after model load, and before each of the 48 case repeats. The port also adds CUDA-specific free-VRAM and own-process ceilings. It does not lower or reinterpret the failed MPS gate. The preferred authorized execution surface is GPU1 on `192.222.52.111`, UUID `GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e`, so this diagnostic can remain independent of the GH200 reserved for the main pilot. PID 68068 is a protected existing service and must never be signaled or displaced.

## Frozen scientific design

The future CUDA protocol must preserve these values from `protocol-v1.json` and `prepared-metadata-v1.json`:

- The exact ordered 24 training cases, ordered-ID SHA256 `b319475aba0c9d6bf2423c6c73d41fda0b244f724f1b5f03867cccb4025ead6f`. No held-out case or outcome is consulted.
- Five arms in the existing rotated order: `native`, `mapped`, `fact_hybrid`, `nonfact_hybrid`, and `native_clone`.
- Two repeats per case and exactly 240 independently executed semantic rows. The native donor is recomputed live from the target prefix; each recipient cache has independent storage.
- Target `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554`, FP16 weights, eager attention, frozen/eval mode. No source model is loaded.
- Selected step-256 translator SHA256 `fe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae`, FP32 mapper, shape `[22,512,36,2048]`, rank 64, overlap alignment, normalization disabled, frozen/eval mode.
- Captured K/V remain BF16. Decode one selected compressed shard at a time on CPU, transfer only its active source tensor to CUDA, convert that tensor to FP32, and execute the frozen FP32 mapper on CUDA. The capture adapter verifies the full decoded file, clones only its CPU BF16 source tensor, releases all file-backed tensors, and closes the decoded spool before yielding that independent source. At most one file-backed raw spool is live. The frozen caller may briefly retain the previous heap source while the next is prepared; budget two maximum-size BF16 CPU source clones (46,272,512 bytes total), in addition to the CUDA footprint below. The original MPS coordinator likewise places the mapper on its GPU; this preserves the frozen numerical runner's device assertions while changing the platform to CUDA.
- Existing target tokenization, suffix, maximum 16 generated tokens, exact answer-plus-EOS secondary metric, gold first-token NLL primary metric, finite checks, hooks, cache fingerprints, source-model-absent assertion, and immutable donor/recipient checks.
- Existing post-RoPE native donor semantics and exact queried/nonfact row masks. The transplant helper continues to replace both K and V across every layer/head and must retain dtype/device equality and no aliasing.
- Native versus `native_clone` parity tolerance `1e-5`, repeat parity, scorer, all per-case/length/placement summaries, and the prohibition on quality, route, speed, checkpoint-selection, or causal claims.

Only platform mechanics may change: `mps:0` becomes the reviewed `cuda:0`, MPS synchronization/telemetry becomes CUDA synchronization/telemetry, and lifecycle/resource checks use the reviewed remote host surfaces.

## Exact input closure

`input-mapping-v1.json` is the executable inventory for planning. Its SHA256 is `a13edc5cb93672d635c43da8159bf6de8b119dad036ba54b93da61d00cbe118d` and it contains an ordered, actual-file SHA/byte verification for every required binary input.

The exact target model is already staged and inventoried on GH200 at:

`/home/ubuntu/model-mesh-20260926/models/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554`

The public revision and config binding match the local frozen protocol. On the preferred H100 host, only the Phi staging state is currently established; the Qwen snapshot must be staged later from the verified GH200 copy or the exact public revision. This plan does not authorize or perform that copy/download. Before importing Torch/Transformers or constructing a model, the new H100 preflight must rehash all ten staged model artifacts against the exact local artifact list in the mapping. The GH200 preflight establishes a verified source path/revision and exact config; it does not establish H100 staging and does not replace a fresh full-file check.

Only these scientific binary inputs require new transfer:

- 24 selected `.pt.zlib` capture shards: 1,575,624,826 compressed bytes total.
- One step-256 mapper checkpoint: 331,969,187 bytes.
- Total binary transfer: 1,907,594,013 bytes.

No full 256-shard capture corpus, raw decoded corpus, source model, alternate checkpoint, training state, optimizer state, or held-out artifact is transferred. Small code, protocol, prepared metadata, capture manifest, scorer, and reviews are separately hash-bound protocol inputs and are excluded from the binary byte total.

The shards are zlib streams, not gzip members. Use the exact bound `capture_codec.decode_to_verified_spool` path with stdlib zlib, `wbits=15`, and 524,288-byte chunks. It verifies compressed SHA/bytes, bounds decoded output, verifies raw SHA/bytes, rejects truncation/trailing data, and removes the private spool in `finally`. The largest raw spool is 174,575,621 bytes. Load it with `torch.load(..., map_location="cpu", weights_only=True)`, verify the complete CPU capture dtype/geometry/token counts, then create a bitwise-identical independent BF16 source-only clone. Drop the full decoded tensors and close/remove the spool before yielding the clone to the frozen numerical consumer. This keeps raw file mappings out of the five-arm execution and subsequent decode. Encoder zlib version `1.2.12` is provenance; decoder compatibility and the decoded raw hash are the acceptance conditions.

## Resource contract

The new protocol must retain the 70% host-memory guard at launch, before model load, after model load, and before each repeat. On Linux, compute this from `/proc/meminfo` as `MemAvailable / MemTotal`; bind the parser and record both byte values and percentage every time. A parse failure is fatal.

Adapt the telemetry and fail-closed allocator controls used by the successful reviewed CUDA native-parity execution, with ceilings sized for this smaller target-only workload rather than copied from the 96 GB GH200 experiment:

- Require at least 32 GiB free on the selected GPU before model load, with the persistent remote task lock held and no unapproved compute process on GPU1. This is compatible with the last read-only observation of 62,599 MiB free; that observation is not launch admission.
- Set the PyTorch CUDA allocator ceiling to 24 GiB using `torch.cuda.set_per_process_memory_fraction(min(24 GiB / total_memory, 0.95), device)`.
- Enforce an observed own-process ceiling of 28 GiB from `nvidia-smi` telemetry, and an allocator peak ceiling of 24 GiB from `max_memory_allocated` and `max_memory_reserved`.
- Record GPU UUID, driver, total/free bytes, all compute processes, allocator allocated/reserved/peaks, and own-process bytes before load, after load, before every repeat, and after cleanup.
- Set `CUBLAS_WORKSPACE_CONFIG=:4096:8`, disable TF32 (`NVIDIA_TF32_OVERRIDE=0`, matmul/cudnn TF32 false), keep eager attention, and bind exact Python, Torch, Transformers, Safetensors, Tokenizers, CUDA, driver, and relevant installed modeling/cache source hashes.
- Keep HF/Transformers/Datasets offline and fail if a model or package would be downloaded.

The static footprint basis is 8,044,982,000 bytes of FP16 target weights, a 331,969,187-byte FP32 mapper checkpoint, at most 302,874,624 bytes for one full K/V cache pair at 1,027 tokens, five simultaneously retained arm caches (about 1.515 GB), one approximately 303 MB mapped-content tensor, one approximately 46 MB FP32 source tensor, and transient generation/CUDA workspaces. The 24 GiB allocator ceiling is more than twice this enumerated static footprint, and the 28 GiB observed ceiling allows 4 GiB for CUDA context/nonallocator memory. These are upper guards, not expected-use claims; the runner must still record actual peaks and fail closed.

The authorized H100 observation recorded GPU1 UUID `GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e` with 62,599 MiB free while protected PID 68068 occupied memory on the host GPUs, including GPU1. A fresh UUID/process/free-memory admission is mandatory. The launcher must select GPU1 explicitly, verify the physical UUID after any visibility mapping, permit only the explicitly bound protected service plus its own process, preserve PID 68068, and refuse a topology or process assignment it cannot prove. The historical GH200 preflight remains useful model-staging evidence but is not the execution-capacity record.

The execution disk floor remains 33,674,481,669 bytes: 30 GiB reserve, one 174,575,621-byte decoded spool, at most 145,858,560 bytes of FP32 vocabulary-vector payload, 64 MiB other output, and 1 GiB headroom. Check it after staging, before load, and before every repeat with remaining committed output subtracted exactly as in the local protocol. Staging itself must use exclusive destinations, verify each transferred file before publication, and budget temporary plus final transfer bytes without consuming the 30 GiB reserve. Never retain both the complete decoded and compressed corpora.

## Implementation and lifecycle

Implement a new CUDA runner/launcher under this directory. Do not edit or dynamically patch frozen MPS files. Reuse pure numerical/scoring helpers only after binding their exact hashes; isolate platform calls behind the new runner so CPU fixtures can exercise admission, device assertions, cache transplantation, ordering, and failure cleanup.

The launcher must validate every binding before importing Torch, acquire a persistent remote lock, reject conflicts, create exclusive output/supervisor artifacts, spawn one owned process group, and enforce a frozen timeout. Every failure path must write durable `RUN`, `FAILED`, `exit`, supervisor-exit, and incremental JSONL evidence, then TERM/KILL/reap only the owned process group. The lock remains held by the child if the parent descriptor closes. No automatic retry or alternate device is allowed.

The child must verify the exact CUDA device and GPU UUID, model/mapper/capture identities, parameter dtypes/devices/frozen state, no source model, and dependency hashes before the first forward. It must journal target forwards, cache audits, arm execution IDs, saved-logit bindings, semantic rows, and resource events incrementally. A record error still triggers cleanup and preserves all earlier evidence.

At completion, delete live runtime references, synchronize, clear cuBLAS workspaces where supported, run GC, empty the CUDA cache, and require zero PyTorch allocated/reserved bytes above a separately measured context floor. Require the decoded-spool directory empty, exactly 240 bound logit files/rows, unchanged model and mapper parameter versions/hashes, and revalidated small inputs before writing `DONE` and exit 0.

## Required CPU tests and review gates

Before any upload or GPU launch, CPU tests must prove:

1. Exact mapping closure: 24 unique ordered case IDs, 24 exact compressed files, one exact mapper checkpoint, and rejection of missing/reordered/stale bytes.
2. Model staging map: exact public revision and ten artifact hashes; config-only validation is rejected.
3. Zlib decode failure behavior for compressed/raw hash drift, truncation, trailing bytes, expansion beyond the declared bound, and spool cleanup after exceptions.
4. Platform substitutions affect only device/synchronization/telemetry paths; arms, repeats, cache geometry, masks, target IDs, scorer fields, and row order remain byte-identical at the CPU fixture boundary.
5. Host-memory admission at all 50 required points (before/after load plus 48 repeats), 32 GiB preload VRAM floor, 24 GiB allocator ceiling, 28 GiB observed-process ceiling, exact H100 GPU1 UUID mapping, protected-process preservation, and failure on missing own-process telemetry.
6. Exclusive lifecycle artifacts, pre-spawn hash validation, inherited lock behavior, timeout, signal/reap paths, durable partial journals, no orphan, no retry, and process-release verification.
7. CUDA mocked cache fixtures validate native/native-clone tolerance, K/V row boundaries across all layers/heads, independent cache storage, repeat parity, and cleanup accounting.

Freeze a complete protocol only after these tests, static checks, validate-only replay, and independent review pass. The independent review must bind the new plan, mapping, runner, launcher, tests, frozen MPS failure, exact model/checkpoint/capture/scorer inputs, runtime source hashes, resource arithmetic, and fresh remote capacity observation. Approval authorizes one CUDA mechanism diagnostic only. It does not authorize training, held-out reuse, threshold changes, broader four-model work, or scientific promotion.

## Prospective device-placement correction (September 30)

Before protocol freeze or any H100 upload/execution, review found that the initial plan incorrectly described CPU mapping. `PLAN-v1-preserved.md` retains those original bytes. The actual frozen MPS coordinator `run.py` constructs `mapper.float().to("mps")`; the port uses the same FP32 mapping on `cuda:0`, with CPU-only shard decoding/loading. This correction resolves the plan to match that unchanged numerical method. The enumerated CUDA footprint already includes the mapper, active FP32 source, and mapped output, so the 24 GiB allocator and 28 GiB observed-process ceilings are unchanged. No result or measured quality is claimed; the prospective protocol and review must bind this corrected plan.
