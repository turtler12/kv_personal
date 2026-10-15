# Mapper gradient attribution v001 — local preparation only

This is an operator-free, read-only development diagnostic, with no GPU execution or deployment performed during preparation. It is not a training candidate, quality evaluation, or campaign-success result.

`protocol.json` fixes the common starting checkpoint SHA `767e6b3afe4a5da4256241468e679f7feed5122e4f74cd887fa6718643df9b6a`, v007 source hashes, seed 20261016, joint mode/rank64/chunk512, and the exact original DEV case hashes for indices12–17 at each16K/32K budget. These are the already-seen uniform fresh evaluation cases, two per task per budget; no new/final examples. The reference snapshot SHA is recorded.

## Objective and numerical attribution

Reuse the hash-verified external v007 Experiment, case generation, tokenizer/chat framing, source capture, mapper, receiver, `supervised_objective`, and unchanged cache-position helper. Compute KL +0.5CE +0.05cache, where cache is the exact original per-layer/per-kind standardized mean-squared loss. Sampling is original uniform128 or uniform64+fact64, including duplicate-position multiplicity. The fact helper's train-only guard receives a shallow sampling-only proxy with split changed to train, after requiring the original case to be DEV. Both hashes and the split-only difference are recorded; original generation, identity, framing, and results stay DEV. This adapter was explicitly accepted by root.

Six independent `torch.autograd.grad` passes on one retained forward graph measure unweighted KL, CE, each cache term, and **both actual combined losses**. Combined gradients are not inferred by summing separately differentiated terms, because BF16 intermediate rounding can make that inaccurate. No `.backward()`, optimizer, optimizer step, mapper `.grad` assignment, or checkpoint write exists. Detached gradient holders call the exact v007 `torch.nn.utils.clip_grad_norm_(...,1.)` default implementation on the original device/dtype. Before/after clipping comparisons use CPU-offloaded tensors and FP64 block reductions, without a giant flattened vector. Whole-mapper, K/V side, layer, and parameter-type groups expose norms/dots/cosines/differences. Each parameter pair is read once and scalar statistics reused across overlapping groups.

Each case records scalar losses, actual positions/proxy receipt, complete token-stream digest, original identity/hash, answer IDs, source/target lengths, mapped receiver forward lengths, per-case elapsed time, and allocated/reserved CUDA peaks. A mapped forward must contain only suffix+teacher-forced-answer tokens; receiver context capture is confined to the explicitly separate teacher path. Both LMs stay frozen/eval, with no populated gradients and unchanged parameter version counters. All mapper state tensors and buffers are hashed before and after every case. Model assets are SHA-bound before loading. No model-state hashes after loading are claimed for the full frozen LMs; immutable execution-path evidence and version counters are recorded instead.

The root criterion is reported separately for lookup/composition × budget, before and after clipping: median relative combined-gradient change <=5% and median cosine >=.999 in every cell. All12 cases, including prose, remain in the output. Zero vectors produce explicit null cosine/undefined relative change and cannot satisfy the criterion. No original campaign gate is changed.

## Operator interface

`worker.py cpu-preflight --bindings FILE --bindings-sha256 SHA --protocol-sha256 SHA --output NEWDIR`

`worker.py gpu --bindings FILE --bindings-sha256 SHA --protocol-sha256 SHA --output NEWDIR`

Both modes verify bindings, runtime, every model snapshot asset, target-path config, starting checkpoint, and v007 source before importing/loading. CPU preflight loads tokenizers/config only, regenerates all12 fixed cases and both samplings, and records exact hashes/positions without CUDA calls or LM weights. GPU mode requires the prior SHA-bound CPU receipt and reproduces its complete case/token/sampling evidence before every case. It initializes the exact Experiment, which creates NEWDIR, loads the fixed checkpoint, and writes diagnostic rows under NEWDIR/attribution (fresh subdirectory). GPU mode requires physical visibility `0,1`, source/mapper cuda0 and receiver cuda1. CPU threads8 match v007. A SIGALRM wall cap is required in1..1800 seconds; asynchronous GPU/C-extension handling may delay Python signal delivery, so the parent operator must enforce an external hard wall cap as well. No automatic retries or queueing are included.

Bindings JSON keys:
- `root`, `production_dir`, `checkpoint`: exact remote campaign root, hash-bound v007 source directory, fixed starting checkpoint path.
- `source_path`, `target_path`: only the existing Lily public HF snapshot paths hard-coded in worker.py are accepted.
- `source_files`, `target_files`: maps of **every snapshot-relative regular asset path** to SHA256 (including weight shards, configs, tokenizer assets; exact inventory enforced).
- `target_path_json_sha256`: campaign root/target-path.json checksum; path and receiver revision also checked.
- `python_sha256`, `torch_version`, `transformers_version`, `runtime_files`: actual interpreter hash, versions, and absolute-runtime-file SHA map, including resolved torch/transformers `__file__`; root should bind all executable runtime sources/shared objects as its existing operator does.
- `wall_seconds`: integer1..1800.
- GPU only: `cpu_preflight` and `cpu_preflight_sha256`, pointing to the completed CPU output/cpu-preflight.json. Adding those keys creates a new binding hash; prior protocol and exact rows must still match.

Root must supply separate hash-bound bundle/protocol/worker admission, verify no existing work, acquire/retain all four shared locks and confirm GPU UUIDs before GPU mode. There is no SSH, deployment, lock acquisition, or GPU launcher here. The internal library is not an alternative admission path.

## Resource and validation limits

Extra GPU gradient storage is at most one full mapper gradient set, plus the retained long-context forward graph and standard captures/activations. CPU storage is six raw plus two clipped mapper gradient sets (approximately8×trainable_parameter_bytes), plus one tensor for state hashing and small reduction blocks. No gradient/checkpoint tensors are written to disk. RAM/VRAM feasibility and runtime are not measured locally. Six VJPs plus CPU pairwise reductions can exceed the requested30-minute cap; a timeout is an incomplete diagnostic, never a selected subset or success. Preserve partial rows and failure evidence, then reassess before any retry. Root must check available host RAM as well as VRAM before admission.

Targeted CPU math/config/identity/purity tests, Ruff, and compilation pass. Full v007/tokenizer integration requires the remote TF5 environment; local TF4.57.3 cannot validate the actual Ministral model path. Independent review and real CPU preflight remain required before GPU execution. No new dependencies.

## Prepared operator, 2026-10-14

`operate_gradient_lily.py` is local-only prepared; it has not been uploaded or invoked remotely. This filename deliberately avoids shadowing Python's standard `operator` module. Reviewed `worker.py`, `diagnostic.py`, and `protocol.json` are unchanged.

The operator packages precisely the three pinned core files, itself, generated SHA-bound helper source, and a deployment manifest into a fresh tar archive. It embeds the **unchanged** existing `launch_transfer_lily.remote_sources()` admission functions after verifying base SHA `ea0f09394794c74d5c6c3638237fa0919815409898aeb7e208e578ca68cea4cc`; it reuses the native diagnostic's `runtime_fingerprint` after verifying bindings.py SHA `f4787019b012b8e75421ef405433cb8e1a895f0c3d93159ebf99feb8a16f8ea2`. Packaging generates no remote action. Installation rejects unexpected/duplicate archive members, links, oversized entries, changed core files, wrong destination/host, or an existing destination. Files are copied explicitly from verified bytes into a fresh directory, never extracted using archive paths.

Explicit root execution sequence:

1. Locally run `python3 operate_gradient_lily.py package --output NEW.tar`; preserve printed archive/deployment checksums. Root uploads this archive plus a checksum-verified temporary copy of the operator to Lily. The tooling never initiates SSH itself.
2. Invoke that temporary trusted operator's `install --archive PATH --archive-sha256 SHA`. The only accepted installation destination is `/home/ubuntu/qwen-ministral-long-context-20261007/mapper-gradient-diagnostic-v001`.
3. Under the actual campaign runtime with `CUDA_VISIBLE_DEVICES=''`, run the installed operator's `bind --deployment-sha256 SHA --output NEW-CPU-BINDINGS.json`. It inventories every existing source/target snapshot file, all executable runtime package payloads from the reused fingerprint helper, actual interpreter/runtime versions, target-path config, and the fixed common-start checkpoint. This is a CPU-only hash scan, with no model loading. Root must externally bound this synchronous hash scan (e.g. the existing bounded CPU operator); it is not a detached worker.
4. Invoke `admit --deployment-sha256 SHA --binding CPU-BINDINGS --binding-sha256 SHA --mode cpu-preflight --attempt mapper-gradient-v001-lily-cpu-preflight-TIMESTAMP`. This launches a detached, externally monitored CPU worker. Inspect its supervisor and result receipts before proceeding.
5. After reviewing the completed CPU preflight, invoke the same admission with `--mode gpu --attempt mapper-gradient-v001-lily-gpu-TIMESTAMP --cpu-directory ROOT/runs/CPU-ATTEMPT`. The CPU completion, worker binding/protocol hashes, and exact12-case/no-model/no-CUDA receipt are checked; a fresh GPU-binding file includes the CPU receipt SHA.

GPU admission reuses the existing nonblocking regular-file/no-symlink lock acquisition and exact UUID/empty-process check for physical GPUs0/1. It acquires campaign-supervisor.lock, source64-resource.lock, and both `/tmp/onetriangle-gpu-{0,1}.lock` files. It additionally rejects `MemAvailable <48GiB`. Admission owns a fresh attempt directory and an exclusive per-mode intent, so duplicate/retried launches fail closed. An admission failure preserves both intent and failure receipt for explicit root inspection. There is no automatic intent removal or retry.

The external supervisor starts only its worker in a new process group, inherits the same lock descriptors, and retains them through worker death. It kills **only that newly created worker process group** on a hard1800-second deadline or summed process-group RSS above64GiB, using SIGKILL and waiting/reaping before closing locks. It never sets `RLIMIT_AS`; CUDA virtual address reservations remain unrestricted. Polling is250ms, so hard-limit observation has up to one polling interval plus OS scheduling latency. The worker's own SIGALRM remains an additional guard. Normal and exceptional exits preserve logs, partial result rows, launch/exit status, reason, peak group RSS and timing. Parent/supervisor/worker close inherited descriptors rather than unlocking the shared open-file descriptions early.

Operator tests verify original UUID/occupancy rejection, regular-file lock exclusion/release/partial failure/symlink rejection, RAM admission rejection and retained intents, duplicate prevention, immutable packaging, clean completion, hard timeout, RSS termination with partial logs, group-only RSS counting, lock retention until child death, and preservation of an unrelated live process. Tests use local mocks/tiny subprocesses only; no SSH/GPU/corpus execution.

Remaining resource risk: actual twelve-case six-VJP runtime and long-context peak VRAM/RAM are still unknown. The30-minute/64GiB bounds may stop a valid diagnostic before all12 cases; partial completion does not satisfy the attribution criterion. No threshold, subset, or campaign-success gate changes are authorized by an operator timeout.
