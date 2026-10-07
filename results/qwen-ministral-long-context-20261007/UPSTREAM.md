# Upstream implementation findings: Qwen3-8B -> Ministral-3-14B (2026-10-07)

## Decision

Use the full `Mistral3ForConditionalGeneration` checkpoint, at the pinned model
revision below, with `transformers==5.0.0`.  The existing remote runtime's
`transformers==4.57.3` cannot load this checkpoint faithfully: the checkpoint's
text sub-config is `model_type: ministral3`, while 4.57.3 has no `ministral3`
entry in `CONFIG_MAPPING`.

The runnable text path is the full wrapper's `model.language_model` plus its
top-level `lm_head`; do not load the outer checkpoint with
`AutoModelForCausalLM`.  The outer config is `mistral3`, which is mapped to the
multimodal `Mistral3ForConditionalGeneration`, while the receiver text module
is constructed from its `ministral3` sub-config.  The checkpoint conversion map
also locates decoder weights under `model.language_model` and logits under the
wrapper's `lm_head`.

Suggested isolated environment, retaining the remote environment's Torch 2.7:

```text
transformers==5.0.0
tokenizers>=0.22.0,<=0.23.0
huggingface-hub>=1.3.0,<2.0
safetensors>=0.4.3
mistral-common[image]>=1.8.8
```

Pin the source as already staged by the experiment if it is
`b968...`; otherwise record the full resolved Hugging Face revision in the run
manifest.  A currently published Qwen3-8B config revision is
`21073ac5a57f8ac6b159dae129728af51ac707e8`; it changes the source to static
YaRN 3.2 and therefore must not silently replace the previously pinned source.

Pin the target exactly:

```text
mistralai/Ministral-3-14B-Instruct-2512-BF16@62fe147ff09274aafff903249ac86f3e6c827a85
```

## Receiver geometry and rotary rules

The target text tower has 40 layers, 32 attention heads, 8 KV heads, 128-dim
heads, 5,120 hidden size and 256K maximum positions.  Its configured RoPE is
YaRN with factor 16, original maximum position 16,384, theta 1e9, and
`llama_4_scaling_beta=0.1`.

For this target, the transferred key must be the **pre-RoPE output of
`k_proj`** and the transferred value must be the `v_proj` output.  The
Ministral3 attention implementation has no `k_norm`; it applies receiver RoPE,
then multiplies only the **query** by the Llama-4 positional scale, then stores
the post-RoPE keys and values in the `Cache`.  Never apply the query scale to
transferred keys or values.  At 16K+ the receiver's own YaRN configuration and
position IDs must be used for every transferred target token.

The Qwen3 sender differs materially: it performs `k_proj`, then a per-head
`k_norm`, then RoPE before cache insertion.  Cache tensors from ordinary Qwen
prefill are therefore not enough to recover the pre-keynorm source key exactly.
Hook or instrument `k_proj` to capture the source's pre-`k_norm`, pre-RoPE K;
capture V from `v_proj`.  Train the map to target pre-RoPE K/V, then allow the
receiver to apply native RoPE.  Mapping Qwen's cached K directly into this
target is an invalid baseline for the HeteroFold-style formulation because
RMS normalization is non-invertible without discarded magnitudes.

## Smallest HeteroFold-compatible recipe

1. Tokenize raw text separately with Qwen and Mistral tokenizers.  Align by
   shared character-end boundaries; for an unmatched target boundary choose the
   latest preceding source boundary.  Do not pool many-to-one source states.
2. For target layer `l`, concatenate source K or V from proportional source
   layers around `pi(l)` at offsets `(-4, 0, +4)`.  Flatten all heads so the map
   can mix heads.  Here that is 3 * 1,024 source features to 1,024 target
   features per role.
3. Initialize an affine map separately per target layer and role with Recolor;
   calibrate a rank-16 output-aware K and V correction, then fold it into the
   affine map before inference.  A source-only nonlinear MLP is not part of the
   HeteroFold release/paper recipe.
4. Start with 16K and then 32K held-out RULER/needle plus natural long-context
   prompts.  Keep position IDs based on target-token count, not source-token
   count.  Use a `DynamicCache` populated with receiver-post-RoPE K/V or a
   preallocated compatible cache; its tensor layout is `[batch, kv_heads,
   seq_len, head_dim]`.

## Upstream evidence

### Official docs / model artifacts

- HeteroFold paper v2 (2026-09-29):
  https://arxiv.org/html/2609.32259v2
  It defines pre-keynorm/pre-RoPE K mapping, target native normalization and
  RoPE, character-boundary token alignment, three adjacent sender layers,
  rank-16 folded calibration, and reports Qwen3-4B -> Ministral3-14B at
  4K/16K/32K.  It does **not** evaluate Qwen3-8B -> Ministral3-14B.
- Paper repository: https://github.com/daniel-eai/Prefill-Free-Multi-Agent-LLMs
  At its public state it contains only a README and says code is coming soon;
  no upstream implementation can be vendored.
- Target pinned config:
  https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16/blob/62fe147ff09274aafff903249ac86f3e6c827a85/config.json
- Current Qwen3-8B config (do not substitute for an existing run pin):
  https://huggingface.co/Qwen/Qwen3-8B/blob/21073ac5a57f8ac6b159dae129728af51ac707e8/config.json

### Transformers source-reference evidence

- Stable receiver support is present in Transformers 5.0.0:
  https://raw.githubusercontent.com/huggingface/transformers/v5.0.0/src/transformers/models/ministral3/modeling_ministral3.py
  and
  https://raw.githubusercontent.com/huggingface/transformers/v5.0.0/src/transformers/models/mistral3/modeling_mistral3.py
- `transformers==5.0.0` requirements:
  https://raw.githubusercontent.com/huggingface/transformers/v5.0.0/setup.py
- Installed 4.57.3 lacks `ministral3` configuration support:
  https://raw.githubusercontent.com/huggingface/transformers/v4.57.3/src/transformers/models/auto/configuration_auto.py
- Qwen3 4.57.3 attention order (`k_proj -> k_norm -> RoPE -> cache`):
  https://raw.githubusercontent.com/huggingface/transformers/v4.57.3/src/transformers/models/qwen3/modeling_qwen3.py
- Cache layout and dynamic-cache semantics:
  https://raw.githubusercontent.com/huggingface/transformers/v4.57.3/src/transformers/cache_utils.py

## Caveats

- HeteroFold reports transfer-only latency: sender prefill and offline
  calibration are excluded. Its 32K results are evidence for scalability, not
  proof of end-to-end latency improvement in this deployment.
- The outer target checkpoint is multimodal, but this experiment is text-only.
  Loading the full wrapper still loads its vision tower.  Avoid touching it;
  invoke the text language model through the wrapper path so checkpoint weight
  names and the top-level LM head remain correct.
- `transformers==5.0.0` is the first stable minimum identified here.  Before a
  costly train, run native receiver 16K/32K smoke tests and compare its logits
  against the full wrapper path.  Treat a different Transformers version as a
  new runtime and revalidate native long-context behavior.

## Inference memory retention triage — 2026-10-07 03:27 UTC

A bounded primary-source review found no documented CUDA/H100 fix specific to
PyTorch 2.7.0 plus Transformers 5.0.0. This is a search result, not proof that no
such issue exists. Observed growth is approximately one receiver cache per
quality case (40 layers × 2 K/V × 8 heads × 128 channels × context length ×
2 BF16 bytes). Its cause remains unproven.

- [Transformers 5.0 cache implementation](https://raw.githubusercontent.com/huggingface/transformers/v5.0.0/src/transformers/cache_utils.py): DynamicCache creates/grows per-layer key/value tensors.
- [Ministral3 implementation](https://raw.githubusercontent.com/huggingface/transformers/v5.0.0/src/transformers/models/ministral3/modeling_ministral3.py): a native cache is created when use_cache is enabled without an input cache.
- [PyTorch 2.7 memory management](https://docs.pytorch.org/docs/2.7/notes/cuda.html#memory-management): allocated tensor memory differs from allocator reservation; empty_cache cannot release live tensors.
- [PyTorch 2.7 SDPA](https://docs.pytorch.org/docs/2.7/generated/torch.nn.functional.scaled_dot_product_attention.html): backend selection alone is not evidence of fixing object retention.

After authorized deployment, collect synchronized allocated/reserved memory
before and after each arm/call and inspect cache lengths. If cleanup does not
return to baseline, capture memory_snapshot at the first retained increment.
Do not call GC-based cleanup a proven GPU fix until the repeated16K/32K run passes.
