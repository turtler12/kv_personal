# Conditional quality-repair candidates

**Status:** conditional research note, written while the frozen MuSiQue native baseline was still running. No route has been chosen or trained. Nothing here authorizes training, changes the frozen baseline, or reports a GPU or behavioral result. A repair may be selected only after the complete native baseline and, if its gate passes, the conditional mapped baseline are reviewed.

The pinned objects remain Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218`, Qwen3-32B `9216db5781bf21249d130ec9da846c4624c16137`, and V4 mapper `f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c`, as recorded in [MUSIQUE-PLAN.md](MUSIQUE-PLAN.md). This note does not amend [RESEARCH.md](RESEARCH.md), the frozen selection, or any saved QASPER, V2, V3, or V4 result.

## Why a repair is only a hypothesis

V4 maps each target layer from a relative-depth selected source layer concatenated with source layer 0. Its feature width is 4,096 and its output width is 2,048; the learned module is a layer-specific affine map plus a rank-64 nonlinear residual ([implementation](../../research/router/research/real_kv_transfer/cross_family_prefill.py), [frozen manifest](../onetriangle-qwen-studio-20261003/training-v4/best.manifest.json), [weight geometry](../onetriangle-qwen-studio-20261003/training-v4/weight-geometry.json)). The stored FP32 state contains `562,954,304` tensor elements and occupies `2,251,817,472` bytes.

The current behavioral objective uses answer/EOS cross-entropy, native-teacher KL on those supervised positions, and normalized cache MSE ([train_mapper.py](../../demos/onetriangle-transfer/train_mapper.py)). It has not established broad reasoning transfer. On the preserved unseen-question probe, V4 scored `11/64`, native 8B `10/64`, and native 32B `20/64`; in the small reasoning-mode probe, mapped 32B scored `4/8` versus `8/8` for each native model ([RESULTS.md](../onetriangle-qwen-studio-20261003/RESULTS.md)). These outcomes motivate behavioral objectives and lexical alignment hypotheses. They do not show which repair will work.

## Tested CPU building blocks

The following implementation pieces have CPU evidence. They have not been integrated into the production mapper or evaluated for model quality.

- [target_lexical.py](../../demos/onetriangle-transfer/target_lexical.py) computes target embedding, decoder-layer-0 input RMSNorm, K/V projections, and Qwen K norm from exact token IDs. It deliberately runs no RoPE, Q projection, attention, output projection, MLP, or later decoder layer. Seven tiny-Qwen tests exercise exact equality with hooked pre-RoPE layer-0 K/V, parity with the repository's unrotated cache-content layout, the called-module set, and fail-closed input/model contracts ([tests](../../demos/onetriangle-transfer/tests/test_target_lexical.py)). This is tiny-model CPU parity, not production-Qwen or GPU evidence.
- [reasoning_loss.py](../../demos/onetriangle-transfer/reasoning_loss.py) computes full-vocabulary FP32 CE and native-to-mapped KL only at labeled continuation positions. It chunks positions and uses non-reentrant checkpoint recomputation so it does not retain full-sequence logits and softmax tensors ([tests](../../demos/onetriangle-transfer/tests/test_reasoning_loss.py)).
- [reasoning_distillation.py](../../demos/onetriangle-transfer/reasoning_distillation.py) runs only suffix tokens through a frozen receiver from supplied mapped and native prefix caches, keeps the native teacher under `no_grad`, and preserves gradients into mapped content ([tests](../../demos/onetriangle-transfer/tests/test_reasoning_distillation.py)). The two reasoning helper suites reported `12 passed, 1 skipped`; the skipped case requires multiple CUDA devices. Tests establish full-logit loss and mapper-gradient parity on tiny models. They establish no H100 memory bound, production sharding behavior, latency, convergence, or behavioral improvement.

## Required control: natural full-continuation KL on the existing mapper

Any feature change must be compared with the unchanged V4 feature architecture trained on the same natural `(prefix, continuation)` records. Every retained continuation token, rather than only a short synthetic answer and EOS, should contribute full-vocabulary native-teacher KL. Corpus, prefix/continuation length strata, continuation mask, supervised-token budget, updates, optimizer, warm start, checkpoint-selection rule, and held-out split must be identical across arms.

This control adds no serving parameter or latency cost. It separates a gain caused by natural continuation supervision from a gain caused by a new feature. The chunked helper preserves exact full-vocabulary loss while bounding logits memory; the continuation horizon and chunk size still require a preregistered production-memory smoke. Earlier Qwen-to-Phi work used a different family, boundary, and length regime and is not validation for this Qwen3 pair, as already recorded in [RESEARCH.md](RESEARCH.md).

## Candidate A: exact target layer-0 lexical K/V residual

For the pinned Qwen3-32B, hidden width is `5,120`, there are eight K/V heads of width `128`, and the unrotated joint K/V content width is `2,048`. Exact target layer-0 lexical content is tokenwise:

1. look up the exact prefix token IDs in the target embedding table;
2. apply decoder layer 0's input RMSNorm;
3. apply its K and V projections;
4. apply Qwen's K norm;
5. return flattened post-K-norm K followed by V, omitting RoPE because the mapper's cache builder applies target RoPE later.

This is a receiver-native lexical basis. It contains no causal history: source contextual KV must remain the history signal.

A safe warm-start form keeps all V4 outputs unchanged at step zero and adds a per-target-layer rank-64 residual driven by the 2,048-wide target layer-0 channel. Initialize the new down projection nonzero and its up projection to zero. Do not replace V4's source-layer-0 half when warm-starting: V4's second-half weights were trained for the source basis, so silently feeding target-layer-0 features through them creates an immediate distribution change.

The count derivation is:

- tokenwise target K/V projection work: `2 × 5,120 × (8 × 128) = 10,485,760` multiply-accumulates per prefix token, plus embedding lookup and norms;
- residual parameters and multiply-accumulates: `64 target layers × (2,048 × 64 + 64 × 2,048) = 16,777,216`;
- residual storage: `67,108,864` FP32 bytes or `33,554,432` BF16 bytes;
- combined added matrix work: `27,262,976` multiply-accumulates per prefix token, about `4.85%` of the current mapper's `562,036,736` affine/residual multiply-accumulates per token.

The target embedding, layer-0 norm, K/V projection, and K-norm weights are already resident with the receiver, so they add no model-weight copy in serving. Production placement and temporary activations still require measurement.

This route changes the operational disclosure. The receiver consumes the exact prefix token IDs and performs target embedding, normalization, and K/V projections over them. It may be described as **no target prefix attention, output projection, MLP, or later-layer forward**. It must not be described broadly as zero target prefix computation, or as hiding prefix token identities from the receiver. The feature IDs, count, and SHA-256 must match the source session. With refresh enabled, the lexical feature must use the same retained `[:keep]` prefix as the sliced source cache.

Before any training, a production-Qwen smoke would have to compare the tokenwise helper against native captured target layer-0 content over fixed IDs and multiple lengths, audit the called modules, verify no attention/MLP/later-layer prefix calls, and record peak temporary memory and stage timing. The tiny-Qwen CPU tests do not satisfy this production gate.

### Required tokenwise-only control

Train a separate arm with the source selected-layer and source-layer-0 channels masked, leaving only the exact target layer-0 lexical channel, under the same natural corpus and supervised-token budget. This measures how much behavior can be reconstructed from token identities without transferred source history. It must be reported as a **tokenwise reconstruction control**, not cache transfer.

For the contextual candidate, also score the trained model with the lexical channel zeroed and with the source contextual channel zeroed. Those evaluation-time masks are useful causal diagnostics, but they are out of distribution and do not replace the separately trained tokenwise-only control.

## Candidate B: raw target embeddings through a small bottleneck

Raw target embeddings are a weaker but cheaper-to-implement receiver-native signal. Concatenating all 5,120 embedding dimensions to every target-layer map is not cheap:

- added trainable affine/residual elements: `64 × 5,120 × (2,048 + 64) = 692,060,160`;
- added feature-statistic buffers: `2 × 64 × 5,120 = 655,360`;
- total added stored elements: `692,715,520`, more than the entire current mapper;
- added FP32 storage: about `2.77 GB`, before optimizer state.

A conditional ablation may instead use one shared `5,120 -> 128` projection and concatenate the 128-wide feature to each target layer. An illustrative bias-free schema adds:

`5,120 × 128 + 64 × 128 × 2,048 + 64 × 128 × 64 + 2 × 64 × 128 = 17,973,248`

stored elements, about `3.2%` of current state (`71.9 MB` FP32 or `35.9 MB` BF16), and about `17.96M` multiply-accumulates per token. The target embedding table remains frozen. This remains an untested quality hypothesis, and source layer 0 already supplies a token-local lexical anchor, so redundancy is a material failure risk. If this arm is run, it needs the same tokenwise-only control and a fixed permuted-vocabulary or random token-code control to distinguish receiver-basis alignment from extra capacity and token identity.

## Later candidate: mapped-only receiver Q/O LoRA

A rank-8 LoRA on Qwen3-32B Q and O projections across 64 layers would contain:

`64 × 2 × 8 × (5,120 + 8,192) = 13,631,488`

parameters, about `54.5 MB` in FP32, and the same order of added multiply-accumulates per suffix/decode token. It could adapt receiver queries and attention readout to imperfect mapped K/V without running target transformer blocks over the prefix.

This is not a mapper-only repair. The current trainer freezes the receiver, optimizes and saves only mapper state, and the runtime has no mapped-only adapter identity or switching contract ([train_mapper.py](../../demos/onetriangle-transfer/train_mapper.py), [engine.py](../../demos/onetriangle-transfer/engine.py)). Applying LoRA globally would change native Qwen3-32B. A valid later arm therefore requires adapter-off native evaluation, mapped-only routing, sharded-device support, session/checkpoint identity, and safe switching under the service's concurrency contract. It should be tested only after mapper-side controls, as a separate factorial arm; a joint mapper-plus-LoRA result alone cannot identify what repaired quality.

## Honest minimum ablation and stop rule

After the complete frozen baseline is reviewed, a separately authorized repair experiment would minimally contain:

1. unchanged V4 inputs plus natural full-continuation KL;
2. exact target-layer-0 rank-64 residual plus the identical KL/data/budget;
3. separately trained target-layer-0-only control;
4. optional 128-wide raw-embedding arm only if the budget supports a second feature hypothesis;
5. Q/O LoRA only as a later mapped-only factorial arm.

Select no route on cache MSE alone. Predeclare held-out natural continuation KL and a frozen behavioral development score, retain exact continuation coverage and failures, and preserve a native 32B adapter-off arm. Any claim that the 32B decoder adds value after task exposure also requires the equally exposed 8B control mandated by [MUSIQUE-PLAN.md](MUSIQUE-PLAN.md).

The current MuSiQue cases must not be altered, replaced, or used to tune a repair after their outcomes are observed. If the native headroom gate fails, the frozen plan stops before mapped MuSiQue and this note remains an unexecuted research proposal. If the gate passes, the conditional V4 baseline completes before any intervention is selected. No sentence in this document is evidence that a candidate improves model quality.
