# Research plan: KV-cache transfer between two related open models

## Goal

Allow a conversation to switch from model A to model B at a **turn boundary** without
forgetting earlier messages and without paying the full cost of rebuilding model B's
KV cache.

The central rule is:

> The conversation transcript is the source of truth. The KV cache is disposable
> acceleration state.

Keeping the complete system, user, assistant, and tool transcript guarantees that a
failed transfer can fall back to a normal model B prefill without losing context.
KV transfer should improve latency, never become the only copy of the conversation.

## Recommended first model pair

Start with two small checkpoints derived from the same open-weight model:

- **Model A:** a pinned small instruct checkpoint, such as Qwen2.5-0.5B-Instruct.
- **Model B:** a derivative the team creates by fine-tuning only the final 25% of
  transformer layers and the final norm. Keep the embedding, lower 75%, and language
  model head frozen. If the checkpoint ties its input embedding and output head, keep
  both tied weights frozen.
- Use the same tokenizer, chat template, architecture, RoPE settings, precision, and
  inference runtime for both.

Model B is deliberately constructed for this first experiment, not expected to exist
off the shelf. This setup guarantees a known compatible region before testing naturally
occurring sibling checkpoints.

This pair is intentionally simple. Its identical lower layers create a region where
cache reuse can be proven correct. Do not begin with different model sizes or unrelated
checkpoints. Equal tensor shapes alone do not imply compatible caches.

After this controlled pair succeeds, test a harder sibling pair with the same
architecture and tokenizer but no guaranteed identical layers.

## Best initial transfer method

### Exact lower-layer reuse plus partial target prefill

Suppose layers `0..N-1` are byte-identical and layers `N..L-1` differ.
While model A processes the conversation, retain:

1. The K and V tensors from shared layers `0..N-1`.
2. For every token, the boundary hidden state. For this pre-norm model, this is the
   residual stream emitted by layer `N-1`, before layer `N` applies its input norm.
3. The canonical token IDs and positions.

Capture boundary states during the initial prefill and append one for every token later
processed through prefill or autoregressive decode. This is mandatory. Otherwise,
reconstructing older boundary states at switch time requires rerunning the shared lower
layers and removes most of the intended saving. At hidden size 896, an 8,192-token BF16
boundary buffer is about 14 MiB.

When switching to model B:

1. Verify that both checkpoints pass the compatibility manifest.
2. Copy the shared lower-layer K and V tensors.
3. Feed the saved boundary hidden states through model B's layers `N..L-1` over the
   full prefix.
4. Store the newly produced upper-layer K and V tensors.
5. Continue decoding with model B's final norm and output head.

Because the lower layers are identical, their boundary hidden states are exactly what
model B would have produced. Recomputing only model B's changed upper layers should
therefore match a full model B prefill within the runtime's normal numerical tolerance.
The saved work is approximately the shared fraction of the prefill computation.

```mermaid
flowchart LR
    T[Canonical conversation] --> A[Model A prefill and decode]
    A --> K[Shared lower-layer KV]
    A --> H[Boundary state for every token]
    K --> B[Model B cache]
    H --> U[Run only B upper layers]
    U --> B
    B --> D[Continue with model B]
    T --> F[Full B prefill fallback]
```

This should be the production candidate. It preserves model B's behavior rather than
approximating every changed layer's cache.

## Experimental transfer methods

Test these in order. Each method must be compared with a real model B prefill.

| Method | Purpose | Expected status |
|---|---|---|
| Full model B prefill | Correctness and latency baseline | Always available fallback |
| Same-checkpoint cache copy | Validate runtime cache extraction and injection | Must match exactly |
| Shared lower KV plus partial prefill | Reuse provably compatible work | Primary method |
| Direct model A cache injection | Negative control for changed layers | Expected to fail |
| Learned per-layer KV map | Recover similarity where weights differ | Research only |

For learned transfer, fit separate small maps for each layer and for K and V:

- Remove RoPE from keys before fitting, then apply model B's RoPE after mapping.
- Start with affine or low-rank linear maps before trying an MLP.
- Train only on training conversations and evaluate on entirely separate conversations.
- Measure changed layers separately so exact shared layers do not hide errors.
- Evaluate long generated rollouts, not only the first predicted token.

A hidden-state map at the shared boundary may also be tested, but it does not by itself
create model B's lower-layer caches. It is useful only in a clearly defined hybrid
runtime or together with target-side recomputation.

## Compatibility manifest

A transfer is allowed only when the session and model pair match a versioned manifest:

- tokenizer vocabulary and special-token hashes
- identical prompt serialization and token IDs
- checkpoint revision and per-layer weight hashes
- layer count, hidden size, KV-head count, and head dimension
- RoPE type, base, scaling, and token positions
- attention implementation and cache tensor layout
- dtype, quantization, device placement, and sharding
- index of the last byte-identical shared layer
- transfer method and adapter version

Any mismatch triggers full model B prefill. Never guess compatibility from model names.

## Research experiment

### 1. Build the oracle

For each test conversation, collect model B's full-prefill cache and logits. This is the
ground truth. First confirm that model B cached decoding matches model B full-sequence
decoding within a same-model tolerance.

### 2. Prepare conversations

Use at least three prefix lengths, for example 512, 2,048, and 8,192 tokens. Include:

- facts introduced early and queried after the switch
- system instructions that remain active
- multi-turn references and corrections
- tool calls and tool results
- ordinary chat and code prompts

Split data by complete conversation, not by individual prefix, to prevent leakage.

### 3. Run controlled comparisons

For every prefix, switch A to B using each method in the table. Compare the resulting
cache, next-token distribution, and 128-token continuation with the model B oracle.
Repeat across several seeds and both short and long contexts.

### 4. Measure

**Correctness**

- cache NRMSE per changed layer
- target-logit NRMSE and KL divergence
- top-1 and top-k token agreement
- continuation perplexity
- exact recovery of earlier facts, system rules, and tool state
- task-quality difference from a normal model B prefill

**Performance**

- switch time and time to first token at p50 and p95
- mapping, copying, serialization, and resharding time
- GPU memory used by KV and boundary hidden states
- bytes transferred between workers
- total cost relative to full model B prefill

### 5. Acceptance gates

Promote shared-layer partial prefill only if:

1. Token sequences and all manifest fields match.
2. Its logits match full model B prefill within the measured same-model numerical
   tolerance for the chosen dtype and runtime.
3. Conversation-memory and task-quality tests show no statistically meaningful loss.
4. For the initial pair with 75% shared layers, P95 switch time is at least 50% lower
   than full model B prefill. A 20% floor may be used only for later pairs with a smaller
   shared fraction. Missing the 50% target requires profiling before promotion.
5. Every manifest mismatch, timeout, or numerical check failure falls back safely.

Promote a learned KV map only if it additionally passes held-out, long-rollout, and
absolute-quality thresholds. Relative improvement over direct injection is not enough.

## Serving design

A session record should contain the canonical transcript, current model revision,
serialized token IDs, cache manifest ID, cache location, and boundary-state buffer
location. A switch should be a two-phase operation:

1. Freeze the session at a completed turn and prepare model B's cache.
2. Validate the prepared state, then atomically point the session to model B.

If preparation fails, keep model A active or prefill model B from the transcript. Do
not expose partially converted cache state to generation. Initial scope should exclude
switching halfway through an assistant response.

Most stock inference servers cannot begin prefill at an arbitrary transformer layer.
Prototype with Hugging Face Transformers or a custom PyTorch forward path that exposes
individual layers and cache writes. vLLM and TGI do not provide this path out of the box,
so modify a production runtime only after correctness and latency gates pass.

## Phased work plan

1. **Construct model B:** fine-tune only its top 25% and final norm, then verify all
   frozen embedding, lower-layer, and head hashes remain identical to model A.
2. **Compatibility scanner:** hash tokenizers, layers, RoPE settings, and cache layouts.
3. **Same-model control:** extract, inject, and verify an unchanged checkpoint's cache.
4. **Shared-layer prototype:** use explicit PyTorch or Transformers layer execution to
   capture every token's boundary state and run partial model B prefill.
5. **Conversation benchmark:** validate context retention and long continuation quality.
6. **Latency benchmark:** determine the context length and shared-layer fraction where
   transfer beats full prefill.
7. **Learned mapping study:** test de-RoPE affine and low-rank maps on the harder pair.
8. **Gateway integration:** add atomic switching, telemetry, and guaranteed fallback.

## Main risks

- Different chat templates can produce different token sequences from the same messages.
- RoPE, GQA, quantization, and runtime layout can invalidate otherwise similar tensors.
- Small cache errors can compound during long generation.
- Saving boundary hidden states consumes memory and may erase the latency benefit.
- Moving cache tensors between GPUs may cost more than recomputing the prefix.
- A hybrid of model A's lower layers and model B's upper layers is not necessarily model B.

## Recommendation

Begin with exact shared-layer reuse and target-side upper-layer recomputation. It has a
clear correctness argument, a safe fallback, and a measurable prefill saving. Treat
learned raw-KV conversion as a later optimization for model pairs that are demonstrably
close, not as the mechanism that preserves chat context.

The repository's controlled mathematical probe and current evidence are documented in
[`kv-cache-transfer.md`](kv-cache-transfer.md). That probe supports the experiment
design, but real open checkpoints must independently pass every gate above.

The paper-aligned Qwen3 learned-mapper experiment, including its exact GPU, storage,
time budget, and go/no-go thresholds, is specified in
[`qwen3-linear-kv-transfer-poc-plan.md`](../qwen3-linear-kv-transfer-poc-plan.md).
