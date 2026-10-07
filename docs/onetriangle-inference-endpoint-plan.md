# OneTriangle inference endpoint implementation plan

Date: 2026-10-07

Status: First endpoint implemented, deployed, and GPU-validated (phases A–D,
with the boundary adjustment below). Phase E remains separate. The original proposal below
is retained as the planning record. GPU validation required one material change:
**serve the trained context/query boundary**, not the proposed N−1 complete-chat
boundary. N−1 had correct cache mechanics but 0/16 task answers; the original
context/query interface had 16/16. A development-only comparison likewise found
0/16 for mapping the completed user message and 16/16 for context-only mapping.
The new endpoint therefore accepts `context` plus one user question in mapped
mode; native mode with context uses identical V4-serialized token IDs. Full
results and deployment status: [implementation record](../results/onetriangle-inference-endpoint-20261007/STATUS.md).

For the implemented boundary, replace N−1 in cache success criteria with P,
the encoded context length. The first target forward consumes the N−P query and
assistant-suffix tokens; all later forwards consume one token. No target model
forward is permitted during source prefill/mapping, and the target never
recomputes the P-token context in mapped mode.

Recommendation: extend the existing Hugging Face OneTriangle runtime around the **Qwen3-8B → Qwen3-32B V4 mapper**. First prove a token-level handoff that maps the first **N−1 prompt tokens**, then runs the target on the **final prompt token** to obtain first-token logits. Add the OpenAI-compatible endpoint after that passes validation.

The repo already generates from mapped caches. The main work is adapting its context-plus-question interface to complete chat requests, making cache positions explicit, and separating correctness, quality, and latency measurements.

The investigation was read-only. No dependencies were installed and no model inference was run. Experimental results below come from saved repository evidence. This Markdown document is the subsequently requested saved plan.

## 1. Repo map

The relevant implementation is concentrated in these locations:

- [engine.py](../demos/onetriangle-transfer/engine.py): model registry/loading, source prefill, mapper invocation, cache sessions, target decoding, sampling, memory limits, and forward-call auditing. Main engine begins at line 110.
- [learned_mapper.py](../demos/onetriangle-transfer/learned_mapper.py): loads the trained translator, validates model identities and geometry, folds it to BF16, and converts source caches into target caches. Loader begins at line 53.
- [server.py](../demos/onetriangle-transfer/server.py) and [onetriangle.py](../demos/onetriangle-transfer/onetriangle.py): existing HTTP service and client. Current routes are /api/prefill, /api/transfer, /api/decode, /api/delete, and /api/health.
- [cross_family_prefill.py](../research/router/research/real_kv_transfer/cross_family_prefill.py): defines CacheTranslator, the architecture reused by the Qwen demo, at line 193.
- [cross_family_optimized.py](../research/router/research/real_kv_transfer/cross_family_optimized.py) and [cross_family_multigpu.py](../research/router/research/real_kv_transfer/cross_family_multigpu.py): normalization folding, batched mapping, RoPE conversion, and target-layer device placement.
- [train_mapper.py](../demos/onetriangle-transfer/train_mapper.py): training, checkpoint serialization, and provenance. Its trained artifact can be reused unchanged.
- [benchmark.py](../demos/onetriangle-transfer/benchmark.py), [verify_results.py](../demos/onetriangle-transfer/verify_results.py), and [test_engine.py](../demos/onetriangle-transfer/tests/test_engine.py): existing quality/latency evaluation and tests proving mapped transfer does not execute target-prefix forwards.
- [cache_adapter.py](../research/router/research/real_kv_transfer/cache_adapter.py), [pipeline.py](../research/router/research/real_kv_transfer/pipeline.py), and [evaluate.py](../research/router/research/real_kv_transfer/evaluate.py): reusable cache conversion, explicit boundary-token inference, and logit/agreement metrics. Relevant entry points are cache_adapter.py:71, pipeline.py:1143, and evaluate.py:605.
- [V4 results and artifacts](../results/onetriangle-qwen-studio-20261003/RESULTS.md): checkpoint manifest, frozen datasets, raw benchmark records, independent verification, and runtime provenance.

## 2. Current system

The best first integration candidate is:

- **Source:** Qwen/Qwen3-8B, revision b968826d9c46dd6066d109eabc6255188de91218.
- **Target:** Qwen/Qwen3-32B, revision 9216db5781bf21249d130ec9da846c4624c16137.
- **Mapper:** V4 CacheTranslator, selected at step 512.
- **Local checkpoint:** [training-v4/best.pt](../results/onetriangle-qwen-studio-20261003/training-v4/best.pt).
- **Size:** 2,251,823,395 bytes, confirmed by filesystem inspection.
- **Recorded SHA-256:** f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c.

The [checkpoint manifest](../results/onetriangle-qwen-studio-20261003/training-v4/best.manifest.json) records those identities, geometry, rank, training objective, and prompt format. The investigation inspected that manifest and file size; it did not freshly hash or deserialize the 2.25 GB payload.

TransferEngine._mapper() obtains the configured checkpoint through ONETRIANGLE_MAPPER_PATHS, constructs LoadedMapper, and caches the loaded mapper. The loader uses torch.load(..., weights_only=True), strict state-dictionary loading, identity/geometry validation, and BF16 folding. See engine.py:639 and learned_mapper.py:53.

The serving path uses **PyTorch + Hugging Face Transformers + a custom autoregressive loop**. The demo pins Transformers **4.57.1**; the broader research environment pins **4.57.3**. The recorded demo uses BF16 SDPA, source on GPU 0, and target layers split across GPUs 1 and 2. See [dependencies](../demos/onetriangle-transfer/requirements.txt), [research environment](../research/kv-transfer/pyproject.toml), and engine.py:120.

The models currently load lazily; the mapper loads on the first mapped transfer. Even eager=True loads models without necessarily loading the mapper. Startup readiness needs strengthening for the requested endpoint.

**What successfully trained means here:** V4 recorded **498/512** correct synthetic operational-document answers versus **495/512** for native 32B, with zero target-prefix forwards. It also recorded **11/64** on unseen cross-record questions versus native **20/64**. On the separate QASPER diagnostic, mapped Answer F1 was **23.6**, versus native 32B **42.6**. This establishes a functioning, task-specific mapper, with a substantial generalization limitation. Sources: [V4 results](../results/onetriangle-qwen-studio-20261003/RESULTS.md), [QASPER results](../results/onetriangle-qwen-generalization-20261004/QASPER-RESULTS.md).

Other trained model families exist:

- **Llama 3.1 8B → Qwen2.5 72B:** the current saved report records a step-512 mapper passing its synthetic recall gates, with 249/256 mapped versus 256/256 native. This is a separate cross-tokenizer pipeline and four-H100 deployment. [Current results](../results/cross-family-scale72-20261003/RESULTS.md).
- **TinyLlama 1.1B → Qwen3-4B** and **Llama 3.1 8B → Qwen3-14B/32B:** trained cross-family experiments with varying quality results.
- Earlier **Qwen instruct/thinking sibling**, **Llama/Minitron**, and **Ultravox audio** mapper experiments also exist. Their checkpoints and metrics belong to different contracts; they should not be substituted for V4 interchangeably. [Earlier experiment survey](../results/onetriangle-qwen-studio-20261003/PRIOR_RESULTS.md). This historical survey predates the completed 72B result; use the current 72B report for that campaign.

Qwen V4 is recommended first because it combines a local checkpoint, pinned models, an existing service, and recorded mapped-cache generation.

## 3. KV cache details

For the selected Qwen pair, let S be the cached prefix length.

    Source:
      36 layer entries
      Each layer:
        K: [1, 8, S, 128]
        V: [1, 8, S, 128]

    Target:
      64 layer entries
      Each layer:
        K: [1, 8, S, 128]
        V: [1, 8, S, 128]

    Tensor order:
      [batch, KV heads, sequence, head dimension]

The layer dimension is represented by a tuple/list of layer entries, rather than an additional dimension inside each HF cache tensor. Saved compatibility evidence includes actual capture shapes [1,8,128,128], where the third dimension was a 128-token capture. Sources: [compatibility manifest](../results/qwen3-8b-to-32b-20260819T030800Z/ridge/compatibility_manifest.json), [model geometry](../configs/kv-transfer/qwen3-8b-to-32b-protocol.json).

Both models use **GQA**:

- Source: 32 query heads, 8 KV heads.
- Target: 64 query heads, 8 KV heads.
- Explicit head dimension: 128.

Cache heads must remain **8**. Do not expand them to query-head count or derive head dimension from hidden size divided by query heads.

The mapper's internal representations are:

    Source content:   [36, S, 2048]
    Mapper features:  [64, S, 4096]
    Target content:   [64, S, 2048]

    2048 = 1024 key features + 1024 value features
    1024 = 8 KV heads × 128 dimensions

For each target layer i, the mapper selects source layer round(i × 35 / 63) and concatenates its content with source layer 0's content. It applies a normalized affine transform plus a **rank-64 SiLU residual**, then reverses output normalization. The transform jointly mixes K/V and head features; it is not merely an independent per-head copy. See cross_family_prefill.py:193.

Position handling is already substantial:

- Source cache keys are post-RoPE.
- The mapper removes source RoPE using the source model's rotary embedding.
- Values are not rotary-transformed.
- Target key/value features are reconstructed separately.
- Target RoPE is applied to mapped keys at the corresponding positions.
- The V4 manifest sets normalize_keys=false; adding another key normalization would change its serving behavior.

See cross_family_multigpu.py:121 for source content extraction and line 169 for target reconstruction.

The checkpoint is FP32; serving folds coefficients to BF16. Cache tensors follow target BF16 and each target layer's device. Source feature extraction and rotary calculations use FP32 intermediates.

Current constraints are **batch size one**, contiguous positions beginning at zero, and supported full-attention Qwen layouts. Arbitrary position offsets, padding, hybrid attention, and sliding-window caches are not established by this mapper interface.

## 4. Existing mapped-cache generation

**Yes—the repo already implements it.**

The current flow is:

1. prefill(source, context) tokenizes an open user turn and captures source KV for every context token.
2. transfer(..., mode="mapped", refresh_tokens=0) maps that KV into target-layer tensors.
3. decode(cache, query) clones the mapped cache and constructs a DynamicCache.
4. The target receives only a suffix containing the question, turn-ending tokens, assistant prefix, and thinking-mode prefix.
5. Its last suffix-token logits select the first generated token.
6. Later target forwards consume one generated token each.

The target therefore skips the cached context but still processes the question suffix. See engine.py:374 for transfer, line 467 for decode, and line 915 for prompt serialization.

Ordinary decode currently omits explicit positions and masks, relying on Qwen's cache-length inference for this unpadded case. _extend_cache() explicitly supplies cache_position. Separate research code already implements a final-token forward with both cache_position and position_ids at pipeline.py:1143.

The missing piece is a **complete-chat, token-level interface** that defines the cache boundary without inventing a separate context/query split.

## 5. Proposed request flow

For a formatted chat prompt containing N tokens:

    HTTP request
    → validate model, messages, mode, sampling and token budget
    → target chat template
    → tokenize once into canonical prompt tokens
    → reserve the final prompt token
    → source prefill of tokens 0 … N−2
    → source KV
    → existing V4 mapper
    → target-format KV for positions 0 … N−2
    → populate target DynamicCache
    → target forward on final prompt token at position N−1
    → first generated token
    → ordinary target autoregressive decode
    → detokenize generated tokens
    → OpenAI-compatible response
    → release request-owned cache state

For mode="normal":

    same formatted prompt and token IDs
    → target full-prompt prefill
    → first generated token from that forward's logits
    → same target decoding/sampling policy
    → same response format

The normal path should perform no source-model or mapper work.

Use the target tokenizer's chat template once, including its generation prefix. Preserve BOS/EOS and other special-token IDs; avoid rendering a template and then adding special tokens again. Hugging Face documents this through [apply_chat_template](https://huggingface.co/docs/transformers/v4.57.3/en/main_classes/tokenizer).

For initial validation, use explicit non-thinking mode, batch size one, and no padding. Treat changing from V4's handwritten prompt format to the canonical chat template as a separately measured change.

## 6. Cache injection strategy

The recommended boundary is **a mapped prefix plus one uncached final prompt token**.

### Why the final prompt token matters

A KV cache stores attention state. It does not store the final target hidden state or next-token logits. After mapping all N prompt tokens, there is no next-token distribution to sample unless some additional mechanism provides it.

Holding back the final prompt token solves this with one target forward. It builds that token's target hidden state using the mapped prefix, produces first-token logits, and appends its target K/V.

Passing the final token after retaining its already-mapped cache entry would duplicate it at the wrong position. If a source path initially captures all N tokens, crop every mapped layer to N−1 before replaying that token. Prefer directly prefilling N−1.

### Cache construction

Reuse the existing cache adapter at cache_adapter.py:289:

- Populate DynamicCache through from_legacy_cache() or per-layer update(), supported by the pinned Transformers version.
- Keep each layer's tensors on its actual target attention-layer device.
- Assert that every layer has the same prefix length and that get_seq_length() returns N−1.
- Give each request ownership of its mutable cache. Clone only when branching from an immutable reusable session.

The demo currently assigns DynamicLayer internals directly. A narrow adapter using the pinned public conversion/update API is easier to verify and maintain. See engine.py:972 and [HF cache documentation](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation).

### First target forward

For a single unpadded request, its inputs must be:

- input_ids: the final prompt token, shape [1,1].
- past_key_values: injected target cache of length N−1.
- cache_position: [N−1].
- position_ids: [[N−1]].
- attention_mask: ones with shape [1,N], covering cached and current tokens.
- use_cache=True.
- logits_to_keep=1.

These are supported by the [Qwen3 forward API](https://huggingface.co/docs/transformers/v4.57.1/model_doc/qwen3). Qwen otherwise derives positions from cache length, as shown in its [pinned implementation](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3/modeling_qwen3.py#L371-L383).

After this forward, the cache contains N entries. Feed the sampled output token at position N, then increment positions and extend the mask on subsequent steps.

For N=1, there is no prefix to map: the single boundary-token forward handles the request.

### How the target knows prefill is complete

HF does not need a scheduler flag. We supply an already-populated cache and only the uncached input token. Cache length, positions, and attention mask describe the existing prefix. The model never receives the earlier prompt tokens in that target forward.

For these standard full-attention Qwen models, no additional per-request recurrent state is required beyond KV, token/position/mask bookkeeping, and sampling state. The target's weights and rotary configuration remain loaded. Correct bookkeeping makes the mapped state executable; it does not make approximate mapped KV identical to native target KV.

### StaticCache

Use DynamicCache first. A StaticCache implementation would additionally need capacity allocation, indexed prefix writes, correct valid-length tracking, and masking of unused slots. It offers no necessary benefit for the first proof.

### vLLM/SGLang follow-up

The selected mapper path is HF-based. Other repository vLLM experiments do not provide a reusable arbitrary mapped-KV endpoint.

vLLM does expose an experimental KVConnectorBase_V1 interface. A later adapter would need to:

- Report externally available prefix tokens through scheduler matching.
- Let the engine allocate target blocks.
- Copy/convert mapped tensors into those blocks.
- Coordinate load completion before scheduling target computation.
- Respect num_computed_tokens, partial-block handling, and the final-token/logit boundary.

Its physical KV cache is paged and attention-backend-dependent, unlike dense HF [batch, heads, sequence, dimension] tensors. Raw dense tensor copying is insufficient. [Connector lifecycle](https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/distributed/kv_transfer/kv_connector/v1/base.py#L486-L532).

NIXL's documented compatibility requirements include matching architecture, layer/head geometry, dtype, and attention backend. Existing disaggregated prefill therefore does not establish direct 8B-producer/32B-consumer compatibility. A custom adapter must present correctly transformed **target-format** cache state. [NIXL compatibility](https://docs.vllm.ai/en/v0.31.0/features/nixl_connector_compatibility/).

SGLang documents Mooncake/NIXL prefill/decode transfer, but not a public arbitrary mapped-cache request API. Its integration would likewise need an engine-specific investigation. [SGLang disaggregation](https://docs.sglang.io/docs/advanced_features/pd_disaggregation).

## 7. Implementation phases

### Phase A — Reproduce the existing handoff

- **Goal:** establish that the selected checkpoint and recorded serving environment still work.
- **Files:** no implementation changes; use the existing engine, client, and benchmark.
- **Work:** verify checkpoint hash, load pinned models, run a frozen context/query example through mapped and native modes.
- **Verification:** correct cache geometry; zero target forwards during mapping; target receives only the suffix; generation terminates correctly.

### Phase B — Prove the one-token boundary

- **Goal:** produce target tokens from a mapped N−1 prefix.
- **Files:** introduce the token-level transfer/decoder modules and targeted tests; make only necessary engine integrations.
- **Work:** explicit positions, masks, cache construction, and native reinjection control.
- **Verification:** the mapped target-forward trace is [1,1,…]; no full prompt enters the target; cache lengths increase correctly; native reinjection passes its equivalence checks.

### Phase C — Validate complete chat prompts and measurements

- **Goal:** distinguish integration correctness from mapper quality.
- **Files:** chat formatting module, deterministic benchmark, related tests.
- **Work:** canonical message formatting; normal/mapped modes; logits, top-k, agreement, output, and stage timing.
- **Verification:** identical token IDs across arms; repeated deterministic outputs; archived raw metrics; explicit measurement of any regression from V4's original formatting/boundary.

### Phase D — Add the endpoint

- **Goal:** serve the verified path through GET /health and POST /v1/chat/completions.
- **Files:** existing server and engine startup, chat adapter, API tests, README.
- **Work:** startup loading, model/mapper readiness, request validation, response conversion, bounded request execution, and cleanup.
- **Verification:** successful requests for both modes; startup failure for invalid artifacts; standard response fields and token usage; no cache leaks or silent fallback.

### Phase E — Production engine integration

- **Goal:** retain the validated cache contract under vLLM or SGLang.
- **Files:** a separate engine adapter selected after a bounded feasibility review.
- **Work:** block layout conversion, scheduler integration, transfer synchronization, concurrency, and production benchmarks.
- **Verification:** native-cache round-trip first, mapped-cache quality second, then throughput/latency under matched hardware and workload.

Phase E is separate from the first working endpoint.

## 8. Files to change

All new implementation filenames below are proposed; none were created by saving this plan.

- **Existing demos/onetriangle-transfer/engine.py:** add explicit startup preparation and a complete-request entry point; reuse model registry, placement, memory limits, and forward auditing. Preserve the existing session API through regression tests.
- **New demos/onetriangle-transfer/kv_transfer.py:** source token prefill plus existing mapper invocation. Return target layer pairs, prefix length, positions, model/checkpoint identities, and stage timings.
- **New demos/onetriangle-transfer/decode.py:** cache injection and token-level target generation with explicit positions/masks. Share the existing sampling behavior through a small, tested extraction.
- **New demos/onetriangle-transfer/chat.py:** message validation, template/tokenization, mode selection, response fields, usage accounting, and finish-reason conversion.
- **Existing demos/onetriangle-transfer/server.py:** add /health and /v1/chat/completions; invoke startup preparation and the chat adapter.
- **New demos/onetriangle-transfer/benchmark_chat.py:** smoke mode and deterministic native/reinjected/mapped comparison, reusing existing evaluation utilities.
- **Existing demos/onetriangle-transfer/tests/test_engine.py and test_server.py, plus new cache/chat tests:** protect current behavior and validate the new boundary/API contract.
- **Existing demos/onetriangle-transfer/README.md:** document model pins, mapper configuration, supported request fields, modes, measurements, and reproduction.

The existing standard-library HTTP server is sufficient for this first endpoint; adding FastAPI is not necessary. The trained checkpoint, mapper architecture, and training pipeline can remain as they are.

## 9. Risks / blockers

- **HIGH — General chat quality.** V4's successful task distribution is narrow, and broader-task degradation is already recorded. Mitigation: explicit mapped mode, separate quality validation, and no claim of native-target equivalence.
- **HIGH — Changed prompt/cache boundary.** Training mapped context while the target processed the question suffix. Mapping almost the entire chat prompt also maps question and assistant-prefix state. Mitigation: preserve the original path as a control and measure this change independently.
- **HIGH — Production-engine integration.** vLLM/SGLang need scheduler and physical-cache coordination. Mitigation: HF first, then a version-pinned engine adapter.
- **MEDIUM — Off-by-one cache positions.** Retaining the final mapped entry and replaying its token duplicates state. Mitigation: assert prefix lengths and positions at every boundary.
- **MEDIUM — RoPE/key normalization.** Double rotation, shifted positions, or extra normalization changes mapper semantics. Mitigation: reuse existing conversion code and test known-position round trips.
- **MEDIUM — Tokenization.** Vocabulary equality alone does not verify all special-token and formatting behavior. Mitigation: canonical tokenization, pinned templates, and exact token-ID comparisons.
- **MEDIUM — Device placement and memory.** Target layers span GPUs; cache clones and FP32 mapping intermediates add memory and transfer cost. Mitigation: retain layer-local placement, bounded admission, and explicit ownership/release.
- **MEDIUM — Dependency drift.** The demo and research environments have different pins; private cache fields are particularly fragile. Mitigation: reproduce the demo pin first and isolate cache conversion behind tests.
- **MEDIUM — Startup readiness.** Current readiness can succeed before a mapper is loaded. Mitigation: load and validate models plus mapper before reporting readiness.
- **LOW — Basic HTTP adaptation.** The service already exists. Most API work is schema validation and response translation.

No concrete cache-injection blocker requires retraining. A failed general-chat quality gate would be reported separately before proposing mapper changes.

## 10. Recommended first prototype

A **single local CLI smoke run**, before HTTP work:

1. Load the exact Qwen pair and V4 checkpoint once.
2. Select one frozen prompt from the existing task dataset.
3. Run native target inference.
4. Run native-prefix reinjection as an integration control.
5. Run source prefill → V4 mapping → injected target cache → final-prompt-token forward → 32 output tokens.
6. Record actual target forward lengths, cache positions, first-token logits/top-k, generated IDs/text, and synchronized timings.

The decisive evidence is a nonempty mapped target cache followed by target input lengths **[1,1,…]**, with no target full-prompt forward in that request.

Then repeat on a small varied prompt set before adding the endpoint.

## 11. Success criteria

### Cache mechanics

- Every injected target layer has K/V shape [1,8,N−1,128], correct BF16 dtype, and correct layer device.
- Cache length is N−1 before the boundary forward, N afterward, and increases by one per subsequent forward.
- Actual target hooks show zero forwards during source-prefill/mapping and one input token per target generation call.
- Wrong model identities, missing checkpoints, invalid geometry, and inconsistent sequence lengths fail explicitly.

### Positive controls and determinism

- Small FP32 model tests compare full-prompt inference with native-prefix reinjection using declared numerical tolerances.
- Real-model native reinjection matches the equivalent split-native continuation's first token and generated IDs on the frozen control set.
- Full-prefill versus split-prefill numerical differences are measured separately, so kernel differences are not attributed to mapping.
- Greedy reruns are identical; seeded sampling is request-local and repeatable.
- One-token prompts, EOS on the first output, token-budget limits, and repeated cache use are covered.

### Mapper quality

For identical prompts, record:

- Next-token logit error and KL.
- Top-5/10/50 overlap.
- First-token agreement.
- Generated IDs/text, positional token agreement, and common-prefix length.
- Teacher-forced agreement separately from free-running generation.
- Existing task accuracy and changed-fact controls.

Mapped/native equality is a measurement, not an assumed passing condition. Reproduce the original V4 acceptance checks separately from evaluating the new chat contract.

### Timing

Record non-overlapping stages:

- Tokenization.
- Source prefill.
- Mapper computation.
- Cache construction/device transfer.
- Target boundary forward.
- Remaining target decode.
- Native target prefill.
- Internal TTFT.
- Complete request latency.
- Input/output counts and peak memory.

Synchronize all participating GPUs for benchmark timings, exclude startup/warmup from steady-state results, and counterbalance arm order. Include mapper transfers and cache preparation in mapped TTFT.

With stream=false, TTFT is an **internal first-token measurement**; the client receives the answer after generation completes. Measure client total latency separately.

### HTTP behavior

- Startup loads source, target, and mapper once.
- /health reports ready only after their validation succeeds.
- Both modes return id, object, created, model, choices, finish_reason, and usage.
- The example's temperature, max_tokens, and stream=false work.
- Unsupported features, initially including streaming/tools/multimodal input, receive explicit errors.
- Failed mapped requests never silently execute normal target prefill.
- Request completion and errors release owned cache state.

## 12. Questions / assumptions

The plan assumes:

- Qwen3-8B → Qwen3-32B V4 is the first supported pair.
- Initial requests are text-only, batch size one, non-streaming, with explicit non-thinking behavior.
- The first deployment uses the recorded BF16 placement or a separately validated equivalent.
- mode="normal" and mode="onetriangle" are explicit endpoint options.
- Mapper quality may differ from native target quality; preserving exact target outputs is not an established property.
- General chat readiness requires evidence beyond the existing synthetic benchmark.

Still unverified from the read-only inspection: current GPU availability, availability of the pinned base-model snapshots on the eventual host, fresh checkpoint-hash verification, and V4 quality under the proposed complete-chat N−1 boundary.

Ready to implement this plan once you approve it.
