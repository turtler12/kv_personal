# CUDA migration notes for the 32-case counterfactual diagnostic

This is a code and artifact map for a future GH200 run. It does not authorize a launch, certify quality, or select a numerical hypothesis. The existing 384-row MPS result and the pending CUDA native-parity result remain separate evidence.

## Minimal execution closure

The existing driver is [`counterfactual-logit-diagnostic/runtime_driver.py`](../counterfactual-logit-diagnostic/runtime_driver.py). It loads these frozen memory4 execution copies at runtime, in order: `mesh_architectures`, `mesh_data`, `mesh_manifest`, `mesh_rendering`, `mesh_adapter`, `mesh_mixer`, and `mesh_campaign`. It then loads `runtime_cache.py`, `scorer.py`, `tokenizer_prepare.py`, `runtime_validate.py`, `runtime_measure.py`, and `runtime_stages.py`. Its configuration also hash-validates all 13 memory4 execution copies, including sender, receiver, transport, evaluation, acceptance, and freeze modules even when they are not imported by the driver.

A CUDA migration therefore needs the same 13 frozen execution copies, the six diagnostic helpers above, the driver or an additive CUDA driver, and the frozen inputs below. The runtime must continue to use the bound memory4 execution copy of `mesh_rendering.py` (34,984 bytes, SHA-256 `267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded`), rather than an unbound working-tree module. Its token rendering, semantic geometry, FP32 alignment weights, and integer indices are part of the experiment definition.

Required frozen inputs are:

- memory4 `config.json`: 14,592 bytes, SHA-256 `3cb612e7faecce98d11aac1929333584d517a330dad7b62f9b19af944ea77539`;
- learned adapter `step-04608.pt`: 392,225,205 bytes, SHA-256 `222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137`;
- `protocol-v4.json`: 57,595 bytes, SHA-256 `69c67ce2d97ee8a98f6c84275de187d116fb39e9659a924692481ec046084c46`;
- `selection-v4.json`: 95,343 bytes, SHA-256 `bce5942249b645df2be16672cba1a23b1374996bc315b6263e083f8123043443`;
- `tokenization-v1.json`: 660,893 bytes, SHA-256 `b30c5c9e7bb027f0619ecc71148ef321bea32fd91806fae26931018a36302186`, including its 18 tokenizer, model-config, selection, checkpoint, and render-code bindings;
- the diagnostic plan/design and bound source/tests listed by `protocol-v4.json`.

The public model snapshots are unchanged: Qwen source `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554` (10 manifest files, 8,060,896,487 bytes) and Phi recipient `microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77` (10 manifest files, 7,644,550,943 bytes). Both were already found in the approved GH200 public cache inventory; a future launch must still hash-verify the exact manifest files locally.

The source stage creates 64 FP32 content artifacts for 32 cases and two variants. Its frozen aggregate storage is 7,626,424,320 bytes and its largest artifact is 189,923,328 bytes. The recipient stage creates four temporary FP32 mapped-content records per case; the largest target artifact is 526,123,008 bytes, so the largest four-record case spool is 2,104,492,032 bytes. These artifacts are produced during the run and are not checkpoint uploads. The current 2 GiB cache, 4 GiB spool, and 30 GiB disk integrity limits must not be silently relaxed.

## Precision path

The generic frozen `mesh_campaign.ModelRuntime` supports CUDA and accepts `float32`, `float16`, or `bfloat16`, but the 32-case diagnostic plan has one shared `device="mps"` and `dtype="float16"` for both models. It has no target-specific dtype field. Its exact plan, training-config, environment, and tokenization checks reject changing that field in place.

Recipient FP32 execution over FP16-valued coefficients therefore needs an additive, independently reviewed CUDA loading path matching [`cuda-native-parity-plan-v1/runner-v3.py`](runner-v3.py): load the pinned Phi checkpoint on CPU as FP16, verify every parameter is FP16, call `model.float()`, and only then move it to CUDA. Loading the BF16 checkpoint directly with `dtype=float32` would preserve BF16-valued coefficients instead and would define a different experiment. The Phi weight shards total 7,642,181,880 bytes; the upcast coefficient tensors require approximately 15,284,363,760 bytes before runtime buffers and cache allocations.

The Qwen source should retain its frozen FP16 execution path. It is run in a separate process and must exit before Phi is initialized, so source and recipient model weights are not resident together. The learned step-04608 adapter is a separate FP32 state dict loaded by `mesh_campaign.load_adapter`; it must remain bit-identical and must not be treated as part of the recipient FP16 coefficient conversion.

## MPS assumptions requiring an additive CUDA boundary

The present driver and stages contain these MPS-specific assumptions:

- pinned `device="mps"`, `dtype="float16"`, `mps_memory_fraction=0.75`, exact plan keys, and exact agreement with the frozen memory4 config;
- absolute local macOS paths and `.mps-benchmark.lock` naming;
- exact environment matching to the original Torch 2.9.1 and Transformers 4.57.3 config, while the inventoried GH runtime uses Torch 2.7.0 and Transformers 4.57.3;
- `PYTORCH_ENABLE_MPS_FALLBACK=0`, MPS-only allocator telemetry, MPS synchronization, and MPS cache cleanup in `runtime_stages.py`;
- macOS `caffeinate` support and MPS-oriented conflict/status messages;
- a process guard that does not inspect NVIDIA compute processes or protect the existing service PID;
- no frozen CUDA evidence for TF32, reduced-precision reductions, SDP selection, deterministic algorithms, CUDA allocator state, or the exact model-source hashes used by Transformers.

`mesh_campaign.initialize_runtime` has a generic CUDA branch, but using it directly would apply its existing 0.9 memory fraction and shared dtype semantics without the admission and precision evidence required here. A CUDA driver must bind its own environment, model implementation hashes, precision controls, process guard, persistent shared lock, synchronization, memory telemetry, and cleanup behavior before model loading.

## Experiment invariants

A CUDA migration must keep the following unchanged:

- the same 32 selected case IDs and order, `tokenization-v1.json`, rendered prefixes, question suffixes, gold token IDs, accepted EOS handling, and 32-token generation cap;
- the same 384 physical rows: 64 each for split-native, mapped, source-zero, full-native, zero-target, and no-context, plus the same 32 wrong-source aliases without rerunning inference;
- the exact Qwen and Phi revisions and the exact step-04608 adapter hash and FP32 state;
- FP32 source content, original/counterfactual semantic geometry, and the frozen rendering/alignment implementation;
- source-zero intervention before adapter mapping, with its measured zero evidence; target-zero remains a separate post-mapping intervention;
- mapped and source-zero receiver calls remain source-only: no native recipient prefix forwarding, fresh physical cache instances, observed forward hooks, and immutable cached-prefix checks;
- the source process writes its durable completion evidence and exits before the recipient process loads Phi. This sequencing is both an experiment invariant and the model-memory bound;
- per-case validation before temporary spool deletion, retention of failed-case evidence, unchanged scorer gates, and no promotion or quality claim inferred from migration alone;
- offline, local-file-only execution and exclusive GPU admission. The CUDA guard must preserve protected services and reject overlapping compute jobs rather than translating only the MPS process checks.

The smallest honest implementation is a new bound CUDA driver/stage wrapper around the frozen rendering, adapter, cache, measurement, validation, and scoring code. It should introduce separate source and recipient execution dtypes plus the explicit FP16-basis recipient loader, while leaving the frozen MPS driver and all prior protocols untouched.
