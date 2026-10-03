# CUDA native-parity diagnostic plan v1

This is a diagnostic-only, additive plan. It does not authorize a GPU run, remote access, private-code upload, training, route qualification, threshold changes, or promotion. Implementation and transfer wait for separate review and explicit upload approval. The active local MPS benchmark is outside this scope.

## Question and frozen evidence

Test whether the deterministic full-prompt versus live cached-continuation difference observed on MPS also appears on CUDA, separately in FP16 and true FP32. Compare only within the same CUDA backend and dtype; do not require or imply bit parity across MPS/CUDA or FP16/FP32.

Bind the completed native-parity MPS release and independent review. Their relevant fixed observations are: A/B prefix K/V values are bitwise identical; B/C/D/E full logits are bitwise identical; A versus every split path has maximum full-logit absolute difference `0.15625` and selected-token log-probability difference `0.15059471130371094`; repeats are identical. This localizes the observed result to full one-shot versus cached continuation, without identifying a first divergent operation.

Use the same disclosed post-result selection:

- case `mesh-comparison-16-202d38cae3300b616fd2df50`, variant `counterfactual`
- prefix: 442 IDs, SHA-256 `4da2d6d09016ca43399b13d0f302f0237e111a98b4b4be386c187e3541950860`
- common suffix: 31 IDs, SHA-256 `630ab2d912fdc1301e623171648ab65a195e91c68bb38f0eb3e3379b15beae55`
- original content `[1034, 284]`, labels `[1034, 284, 32007]`
- counterfactual content `[301, 309, 562]`, labels `[301, 309, 562, 32007]`

Recompute these values from bound tokenization before model import. Preserve the post-selection disclosure; this single case cannot estimate prevalence.

## Two paths and exact call budget

For each teacher, repeat, and dtype:

- **A — full native:** one forward over `prefix + suffix + content`.
- **B — live cached native:** one prefix-only forward retained on CUDA, immediately followed by one forward over `suffix + content` using that exact returned cache object.

Score the last `len(content + [32007])` logits. There is no adapter, source model, alignment plan, training, zero control, CPU cache artifact, or reconstructed cache. In particular, the FP32 arm never passes K/V through an FP16 or CPU `CacheArtifact` round trip.

Run FP16 first, release the model and every tensor, verify allocator drain, then run FP32. Each dtype has 8 scored calls and 4 prefix preparations, for **12 forwards per dtype and 24 model forwards total**:

1. original repeat 1: `A, prep-B, B`
2. counterfactual repeat 1: `prep-B, B, A`
3. counterfactual repeat 2: `A, prep-B, B`
4. original repeat 2: `prep-B, B, A`

Reverse the A/B block order in FP32:

1. original repeat 1: `prep-B, B, A`
2. counterfactual repeat 1: `A, prep-B, B`
3. counterfactual repeat 2: `prep-B, B, A`
4. original repeat 2: `A, prep-B, B`

Every B must consume and return the identical live cache object from its immediately preceding preparation. Retain at most one pending A-prefix or B-prefix snapshot for comparison, then release it.

## Numerical controls

Load the same frozen local Phi model artifacts twice, once as `torch.float16` and once as `torch.float32`. Bind every model/config/tokenizer artifact hash and record Python, Torch, Transformers, CUDA runtime, driver, GPU model, and attention implementation.

Before importing Torch in the future runner, set `CUBLAS_WORKSPACE_CONFIG=:4096:8`. For both arms use `eval()`, inference mode, eager attention, no autocast, no dropout, and no generation. Disable TF32 for CUDA matmul and cuDNN, set float32 matmul precision to `highest`, disable flash and memory-efficient SDP, enable math SDP, and request deterministic algorithms. Record the effective flags and fail if eager attention, dtype, cache dtype, or device differs. FP16 means FP16 weights/K/V/model execution; FP32 means FP32 weights/K/V/model execution.

Do not pass explicit positions, cache positions, or masks. Observe the model-generated values with hooks, as in the reviewed MPS diagnostic. Require absolute positions `0..` for A and `442..` for B scoring; record external mask absence and every decoder layer's derived causal-mask digest, shape, dtype, cache class, K/V shape/stride/dtype/device, and before/after prefix digest.

## Evidence and analysis

Save FP32 full-vocabulary logits for every scored label position: 56 vectors total, about 7.2 MB of raw tensor data. Each file records shape, dtype, SHA-256, selected-token logits, and FP32 `log_softmax` values. Recompute all scores from the saved files.

Within each dtype only, report:

- A/B per-token full-logit maximum absolute and RMS differences
- selected-token log-probability deltas and original-minus-counterfactual preference deltas
- A-prefix versus independent B-prefill K/V bitwise equality and per-layer FP32 maximum/RMS differences
- A and B repeat differences
- positions, masks, cache identity, prefix immutability, finite values, and exact call inventory

Cross-dtype and cross-backend values may be listed descriptively but are never equality gates. Retain the earlier `0.01` token-log-probability and `0.02` preference-delta references as descriptive overlays only.

A complete valid run is the success condition. Interpretation is bounded:

- CUDA FP16 gap with FP32 closure supports a precision-amplified execution-shape effect.
- gaps in both dtypes support an execution-shape effect that is not removed by FP32.
- closure in both CUDA dtypes supports an MPS/backend-specific effect for this case.
- repeat variation or invalid trace evidence makes the result ambiguous.

None of these outcomes identifies a first divergent kernel, proves an attention-only cause, estimates frequency, or certifies a route.

## Resources and launch boundary

Run only after independent protocol, code, and launch review. Preserve existing CUDA service PID `25085`; never signal, restart, inspect its private state, or claim its memory. Acquire a dedicated nonblocking diagnostic lock and reject any conflicting model job. Record pre/post `nvidia-smi` process and memory snapshots. Require at least 64 GiB free before loading each dtype.

Cap this diagnostic's added resident allocation at **60 GiB**, derived from allocator telemetry and process-level GPU memory. Fail before a predictable allocation that would exceed it. Load one dtype at a time. The expected FP32 Phi weights are about 15 GiB; prefix K/V is about 0.35 GiB, so this cap leaves conservative room for load-time copies, activations, allocator reserve, and one pending prefix snapshot. Save at most 4 GiB of evidence and require 30 GiB free disk. Synchronize only around individual forwards needed for clean evidence, not for performance claims; latency is out of scope.

No network, remote service call, upload, or download is permitted by this plan. The existing GPU compute authorization does not authorize transferring private code. The reviewed implementation bundle must remain local until explicit upload approval.

## Small implementation proposal

After plan approval, add only `protocol.json`, `runner.py`, and focused `test_runner.py` in this folder. Port the frozen selection/token validation, forward hooks, logits persistence, cache-identity checks, and evidence scoring from the local native-parity runner. Delete paths C/D/E, `CacheArtifact`, MPS handling, generation, adapter code, and generic experiment abstractions.

The future CPU tests use a tiny Phi model and CUDA-control doubles to verify the exact 24-call schedule, FP16/FP32 separation, no autocast, no cache reconstruction, A/B identity and parentage, saved-logit recomputation, resource fail-before-allocation, immutable outputs, and fail-before-model-load authorization. They do not claim CUDA numerical evidence. Freeze a source manifest and review it locally; a later transfer manifest must bind identical bytes if upload is explicitly approved.
