# CUDA native-parity diagnostic plan v2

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

The checkpoint contains exactly 195 BF16 tensors. For both arms, load it on CPU and cast coefficients to FP16 first. The FP16 arm transfers those coefficients to CUDA unchanged. The FP32 arm upcasts those exact FP16-valued coefficients on CPU before CUDA. Generate a canonical per-parameter FP32 manifest containing name, shape, element count, tensor hash, and aggregate hash for both arms and require exact equality. This isolates execution dtype while deliberately discarding BF16-only coefficient detail; call the second arm **FP32 execution on FP16-valued weights**, not original-precision FP32 weights. Record model buffers and exposed module input/output dtypes, plus declared internal FP32 operations such as RMSNorm accumulation, FP32 log-softmax scoring, and CPU FP64 comparison reduction.

Bind every model/config/tokenizer artifact hash and record Python, Torch, Transformers, CUDA runtime, driver, GPU model, and attention implementation. The reviewed target stack is CUDA Torch 2.7.x with Transformers 4.57.3; bind its installed `cache_utils.py` bytes by SHA-256 `f4e11caf14c75bdefa5e3003b93ef0e8b97fb6103375705ad944b0b344d7da8a` and `modeling_phi3.py` by SHA-256 `2b242b7d45a968747f0edbc73a55a2824673d0dc0e073981b11a32cd73f35c0f`. The MPS evidence used Torch 2.9.1.

Before importing Torch, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `NVIDIA_TF32_OVERRIDE=0`; reject inherited `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` or conflicting values. For both arms use `eval()`, inference mode, eager attention, no autocast, no dropout, and no generation. Disable TF32 for CUDA matmul and cuDNN, set float32 matmul precision to `highest`, disable flash and memory-efficient SDP, enable math SDP, enable deterministic algorithms, and require both FP16 reduced-precision reduction and FP16 accumulation controls to be false. Record and verify every effective flag. FP16 uses FP16 operands/storage with FP32 reduction where the runtime specifies it; FP32 uses upcast FP16-valued coefficients and FP32 operands/storage.

Do not pass explicit positions, cache positions, or masks. Observe the model-generated values with hooks, as in the reviewed MPS diagnostic. Require absolute positions `0..` for A and `442..` for B scoring; record external mask absence and every decoder layer's derived causal-mask digest, shape, dtype, cache class, K/V shape/stride/dtype/device, and before/after prefix digest.

## Evidence and analysis

Save FP32 full-vocabulary logits for every scored label position: 56 vectors in 16 files, about 7.2 MB of raw tensor data. Compute the authoritative selected-token logits and FP32 `log_softmax` plus label gather from the same saved-format CPU FP32 tensor, then independently recompute them from the persisted files and require exact agreement. Each file records shape, dtype, SHA-256, selected-token logits, and token log probabilities; reject nonfinite data, metadata drift, duplicate, missing, or extra files. For logits and every per-layer K/V comparison, transfer operands to CPU FP32, compute the difference there, then square and sum in FP64; report `max(abs(diff))` and `sqrt(sum(diff^2)/numel)`.

Within each dtype only, report:

- A/B per-token full-logit maximum absolute and RMS differences
- selected-token log-probability deltas and original-minus-counterfactual preference deltas, with the primary split effect reported as `D_B - D_A`
- A-prefix versus independent B-prefill K/V bitwise equality and per-layer FP32 maximum/RMS differences
- A and B repeat differences
- positions, masks, cache identity, prefix immutability, finite values, and exact call inventory

Cross-dtype and cross-backend values may be listed descriptively but are never equality gates. Retain the earlier `0.01` token-log-probability and `0.02` preference-delta references as descriptive overlays only.

A complete valid run is the success condition. Interpretation is bounded:

- CUDA FP16 gap with FP32 closure is a dtype-stack-dependent difference in the tested CUDA runtime; it does not isolate precision alone.
- gaps in both dtypes support an execution-shape effect that is not removed by this FP32-on-FP16-valued-weight stack.
- closure in both CUDA dtypes distinguishes the tested CUDA 2.7 stack from the tested MPS 2.9.1 stack for this case; it does not isolate hardware, backend, or library version.
- repeat variation or invalid trace evidence makes the result ambiguous.

None of these outcomes identifies a first divergent kernel, proves an attention-only cause, estimates frequency, or certifies a route.

## Resources and launch boundary

Run only after independent protocol, code, and launch review. Preserve existing CUDA service PID `25085`; never signal, restart, inspect its private state, or claim its memory. Acquire a dedicated nonblocking diagnostic lock and reject any conflicting model job. Record pre/post `nvidia-smi` process and memory snapshots. Require at least 64 GiB free before loading each dtype.

Treat **60 GiB** as an admission and observed process-residency ceiling, not a hard allocator guarantee. Limit the Torch allocator to **52 GiB**, leaving an explicit **8 GiB** non-allocator margin, and require the predictable FP32 weight footprint plus a conservative **16 GiB** activation, K/V, and workspace reserve to fit below the allocator limit before model placement. Combine those static bounds with Torch peak allocated/reserved telemetry and mandatory own-process `nvidia-smi` observations; unavailable process telemetry fails the run. Fail before a predictable allocation or after an observation exceeding the ceiling. Bind the selected GPU UUID and driver version, reject an inherited CUDA device remapping, and load one dtype at a time. After FP16, delete all model/tensor references, collect garbage, synchronize, empty the allocator cache, synchronize again, require live allocated bytes to equal zero, record reserved bytes and the CUDA-context process-memory floor, then recheck at least 64 GiB free before FP32. The expected FP32 Phi weights are about 15 GiB; the reviewed prefix K/V contains 86,900,736 elements, exactly 173,801,472 bytes in FP16 and 347,602,944 bytes in FP32. Precheck the 56-vector full-logit spool before the first write, save at most 4 GiB of evidence, and require 30 GiB free disk. Latency is out of scope.

No network, remote service call, upload, or download is permitted by this plan. The existing GPU compute authorization does not authorize transferring private code. The reviewed implementation bundle must remain local until explicit upload approval.

## Small implementation proposal

After plan approval, add only `protocol.json`, `runner.py`, and focused `test_runner.py` in this folder. Port the frozen selection/token validation, forward hooks, logits persistence, cache-identity checks, and evidence scoring from the local native-parity runner. Delete paths C/D/E, `CacheArtifact`, MPS handling, generation, adapter code, and generic experiment abstractions.

The future CPU tests use a tiny Phi model and CUDA-control doubles to verify the exact 24-call schedule, FP16/FP32 separation, no autocast, no cache reconstruction, A/B identity and parentage, saved-logit recomputation, resource fail-before-allocation, immutable outputs, and fail-before-model-load authorization. They do not claim CUDA numerical evidence. Freeze a source manifest and review it locally; a later transfer manifest must bind identical bytes if upload is explicitly approved.
