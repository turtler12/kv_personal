# Target-only worker and operator preparation

Local preparation only. No SSH, upload, GPU operation, public download, production source modification or scientific-gate change was performed. The original `diagnostic.py`, `test_diagnostic.py`, `design.json`, `READINESS.md` and `preparation-verification.json` remain untouched.

New implementation files are `bindings.py`, `worker.py`, `launch_diagnostic.py` and `test_worker_operator.py`. `worker-operator-verification.json` records exact hashes and local validation. The target is the pinned BF16 Ministral snapshot on logical CUDA1; Qwen weights and its tokenizer are never loaded. Only target tokens are needed to reproduce the frozen seven cases. The existing v007 framing/data/modeling/offset files remain hash-pinned and unchanged.

The worker executes all seven frozen cases twice, with four legs each (14 comparisons,56 legs). Native forced histories come solely from the frozen design. Every completed leg immediately saves its full CPU float32 vocabulary vectors for every forced-history position, with an exact hash receipt. Each completed comparison saves per-layer cache max/RMS/equality/dtype/shape metrics, pairwise logits, top-two logits/margins, forward lengths, elapsed time, peak allocated/reserved receiver memory and frozen/eval flags. The second repetition records per-position logit differences and equality of cache metrics/forward traces across repetitions. Forward events, partial leg artifacts and error status survive later failures. These are forced-history diagnostic outputs, not new task accuracy or free generations.

The launcher reuses the hash-pinned original Lily admission/supervisor implementation, guarded source replacements, all four existing nonblocking locks, exact two GPU UUIDs, idle compute checks and inherited file descriptors. The worker independently verifies those four descriptors still reference the admitted regular lock files. Parent lock copies are closed without unlocking. Admission refuses busy GPUs and never queues or preempts. Fixed local and remote exclusive intent files prevent blind duplicate runs; a failed/uncertain intent requires inspection, not deletion or automatic retry.

## Future CPU preflight, after immutable deployment and review

The receipt does not exist yet. The root operator must deploy the exact five-file payload (`bindings.py`, `worker.py`, `launch_diagnostic.py`, frozen `diagnostic.py`, frozen `design.json`) to the directory below, preserving all previous bundles. Preflight reads model bytes only to hash them; it does not load model weights or use CUDA.

```sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/ubuntu/qwen-ministral-long-context-20261007/runtime/bin/python /home/ubuntu/qwen-ministral-long-context-20261007/native-reconstruction-diagnostic-v001/worker.py preflight --root /home/ubuntu/qwen-ministral-long-context-20261007 --output /home/ubuntu/qwen-ministral-long-context-20261007/native-reconstruction-diagnostic-v001/cpu-bindings.json
```

Preflight verifies the frozen design/core, all seven v007 source files, frozen natural DEV bytes, regenerated synthetic32K control case hash, all seven exact token streams and the installed Ministral source hash. It records all target weight-shard and tokenizer/config asset hashes; installed executable Python/native files (including versioned `.so.12`/`.so.9` libraries) and versions for Torch, Transformers, Mistral Common, tokenizers, accelerate and safetensors, plus present NVIDIA, Triton, kernels, tiktoken, torchvision, NumPy and sentencepiece distributions. Admission and the worker rehash these receipts before GPU work. This may involve tens of GB of local read I/O; hashes are not cached on trust. Pinned GPU driver/firmware binaries are not part of Python package hashes; hardware UUID admission and actual runtime/device records remain separate.

Copy the verified CPU receipt back alongside the local operator. The local and remote payloads must remain byte-identical, including the launcher. Any changed code or installed package invalidates the receipt. The CPU preflight must run in the existing Lily runtime; local tests mock the production GPU/runtime path and do not establish real Ministral equivalence.

## Priority prerequisite schema

No GPU admission is possible until `ROOT/paired-v007-completion-audit.json` exists, has its independently reviewed SHA256 supplied to the launcher, and contains:

- `passed: true`, `development_only: true`, `final_outcomes_seen: false` and `source_files` equal to the exact seven v007 hashes.
- `arms` with exactly `uniform` and `fact-mixed`. Each arm contains `training_attempt`, `evaluation_attempt`, `training_manifest_sha256`, `training_rows_sha256`, `evaluation_manifest_sha256`, `evaluation_rows_sha256` and `fixed_endpoint_sha256`.
- Referenced attempts must have supervisor completed/returncode0 and result complete. Training must contain all128 ordered updates on the exact188–251 synthetic IDs per budget. Both evaluations must contain the exact48 fresh DEV IDs12–35 per budget, seven controls on all48 rows and paired timings on exactly indices12–19 per budget (16 rows total), from that arm's exact `step-00128.pt`. `best.pt` is refused.

The launcher additionally checks the frozen new-native prerequisite audit and native attempt named by the design. The paired audit is an external review product; this diagnostic operator never creates or infers a passing audit while jobs are active.

## Future explicit launch, after both paired arms and fresh evaluations finish

```sh
python3 results/qwen-ministral-long-context-20261007/native-reconstruction-diagnostic-v001/launch_diagnostic.py --bindings-sha256 REVIEWED_CPU_BINDINGS_SHA256 --completion-audit-sha256 REVIEWED_PAIRED_COMPLETION_AUDIT_SHA256
```

The placeholders are intentionally invalid until actual reviewed receipts exist. No source checkpoint, final-data option or alternative cases are accepted. A unique timestamped `native-reconstruction-v001-lily-*` attempt preserves supervisor/worker logs, exact commands, admission state and result artifacts.

Remaining integration limits: immutable deployment and both prerequisite receipts are not yet prepared by this slice; actual target-only BF16 GPU memory/behavior is untested; package fingerprinting is conservative and can reject changed installations. Approximately20–25GiB cache workspace plus receiver weights/activations is still an estimate. The binding receipt is file-based rather than an archive receipt; later packaging must preserve and independently verify the exact five file hashes. No production fix is proposed or applied.
