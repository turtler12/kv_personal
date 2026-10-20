# Qwen3.5-9B to Qwen3.8-27B cache/state transfer campaign

**Status:** execution in progress. The 24-hour preliminary campaign started on 2026-10-19 around 14:26 PDT. The 4-hour checkpoint verified pinned real-weight loading, integrated the typed hybrid cache and structured mapper artifact, and launched fitting/runtime work plus parallel benchmark-host preparation.

**Date:** 2026-10-19

## 1. Objective

Build one generic, text-only transfer mapper from **Qwen3.5-9B** to **Qwen3.8-27B** that lets the 9B model prefill a prompt and the 27B model continue from a mapped receiver-native state.

The campaign succeeds only if the final mapped arm:

1. maps the receiver's **entire working state**, not just the full-attention K/V tensors;
2. beats the 9B native arm on aggregate quality;
3. recovers a meaningful part of the 9B to 27B quality gap across the full frozen benchmark suite;
4. preserves a useful measured TTFT advantage after mapper and optional native-tail costs;
5. uses one generic map for every benchmark, with no task-specific maps;
6. records exact model revisions, tokenizer hashes, run config, mapper digest, git SHA, and per-item mapper digest.

The initial campaign is text-only. Vision and video state transfer are explicitly out of scope.

## 2. Why this pair is viable and why it is not a normal Qwen3 K/V map

Both checkpoints use the same `qwen3_5_text` hybrid backbone, the same 3 linear-attention to 1 full-attention pattern, the same 248,320-token vocabulary, the same raw BPE vocabulary and merges, the same 262,144 maximum context, and the same full-attention KV geometry. The target is deeper and wider, but it is not a different model family.

| property | Qwen3.5-9B source | Qwen3.8-27B receiver |
|---|---:|---:|
| text layers | 32 | 64 |
| hybrid pattern | 3 Gated DeltaNet + 1 full attention | same |
| linear-attention layers | 24 | 48 |
| full-attention layers | 8 | 16 |
| hidden size | 4,096 | 5,120 |
| full-attention query heads | 16 | 24 |
| full-attention KV heads | 4 | 4 |
| full-attention head dim | 256 | 256 |
| rotary fraction | first 64 of 256 dims | same |
| DeltaNet key heads and dim | 16 x 128 | 16 x 128 |
| DeltaNet value heads and dim | 32 x 128 | 48 x 128 |
| DeltaNet conv kernel | 4 | 4 |
| context | 262,144 | 262,144 |
| vocabulary | 248,320 | 248,320 |

The old `kvt` Qwen path assumes every layer has token-indexed K/V. That assumption is false here:

- Full-attention layers cache token-indexed K and V.
- Gated DeltaNet layers cache a four-position depthwise-convolution history and a fixed-size recurrent matrix.
- Source recurrent state per linear layer is `[batch, 32, 128, 128]`.
- Receiver recurrent state per linear layer is `[batch, 48, 128, 128]`.
- Source convolution channels are `2 * (16 * 128) + 32 * 128 = 8,192`.
- Receiver convolution channels are `2 * (16 * 128) + 48 * 128 = 10,240`.

This means the deliverable is a **typed hybrid-state bridge**, analogous in software shape to Lily's GLM `RowCache` path, but with Qwen3.5-specific slots and mapping rules.

## 3. Repository synthesis: what to take from each branch

### 3.1 Keep from Lily's GLM work

Use the architectural pattern implemented in `kvt/glm5.py` and `kvt/glm5_map.py`:

- a custom typed cache that never passes through the legacy `(K, V)` conversion;
- explicit per-slot mapping and artifact metadata;
- chunked prefill and receiver-native cache reconstruction;
- stage-1 streamed sufficient statistics rather than materializing the complete capture;
- uncentered ridge with `lambda = 0.01` and relative-depth source bands;
- stage-2 rank-16 zero-initialized corrections over the frozen stage-1 map;
- receiver self-distillation with full-vocabulary forward KL;
- receiver frozen during stage 2;
- receiver-native tokenizer and chat formatting for mapped and receiver arms;
- exact cache round-trip and native-path smokes before fitting;
- environment isolation for the required Transformers version and kernels.

The repository contains the GLM implementation and campaign plan, but no committed GLM5.3 benchmark result artifact was found during this audit. Treat the implementation as the reference pattern and Lily's reported success as external campaign evidence, not as a locally reproduced acceptance result.

### 3.2 Keep from the user's Qwen mapper work

Use the empirically strongest Qwen findings from `results/manifold-20261015/` and the later canonical generic-map work:

- proportional relative-depth alignment is load-bearing;
- shallow sources favor a small local source band, with `nu = 4` the primary choice here;
- learned depth warps, CKA-selected layers, and band-center warps are not promoted just because their proxy scores improve;
- use the generic-mix stage-1 corpus and receiver-policy generic-selfstudy stage-2 corpus;
- use target-policy traces, rank-16 residuals, full-vocabulary KL, cap 1,024, heldout 100, early stopping, and seed 0;
- use one knob per ablation and reproduce the parent arm before measuring the child;
- mapper digest must be attached to every eval row to prevent stale-config scoring;
- receiver-native tail recomputation at `m = 1024` is a pre-registered deployment arm;
- proxy KL and NRMSE rank checkpoints within a configuration, but do not select configurations across the whole search.

Do **not** carry forward the known negative ideas as primary arms: global moment penalties, Recolor initialization, Muon, on-policy rollout distillation, free learned layer warps, indiscriminate sink splicing, or longer training without an early-stop signal.

## 4. Proposed software architecture

### 4.1 Model registration and environment

Add pinned registry names:

- `qwen35-9B`
- `qwen38-27B`

Load the text backbone only. Use a dedicated Transformers 5.8-or-newer environment with the matching Qwen3.5 implementation and fast Gated DeltaNet kernels where supported. Pin all Python and CUDA package versions in the run manifest.

Always use the **Qwen3.8 receiver tokenizer and chat template** for mapped and receiver arms. Before any GPU fit, assert token-ID equality for:

- raw calibration text;
- every generic-selfstudy prompt;
- every benchmark prompt and tail;
- thinking-on and thinking-off chat wrappers;
- all stop and special token IDs.

Raw BPE equality is necessary but not sufficient because tokenizer JSON and chat metadata can differ.

### 4.2 `Qwen35RowCache`

Create `kvt/qwen35.py` with a typed cache containing, per layer:

- full-attention layer: token-indexed `key`, `value`;
- linear-attention layer: `conv_state`, `recurrent_state`;
- layer type and sequence length metadata.

Required operations:

- `from_dynamic()` and `to_dynamic(model)` without legacy conversion;
- immutable clone and detach;
- batch slicing and rebuilding for continuous generation;
- exact source/receiver device placement;
- save/load with a typed safetensors schema;
- prefix capture at an arbitrary boundary `L - m` for native-tail recomputation;
- no use of generic cache crop for recurrent rollback.

The bridge must reconstruct the receiver's native DynamicCache layer classes. It must not put dummy K/V into linear-attention layers.

### 4.3 Mapper artifact

Create `kvt/qwen35_map.py` with a versioned artifact such as `qwen35-hybrid-v1`. It stores independent mappings for three slot families:

1. `attn_key` and `attn_value`
2. `linear_conv_q`, `linear_conv_k`, and `linear_conv_v`
3. `linear_recurrent`

Each target layer reads only source layers of the same token-mixer type. Linear layers additionally preserve their phase inside each three-layer DeltaNet group.

Every artifact includes:

- source and target model revisions;
- tokenizer hashes;
- exact layer bands;
- slot shapes and dtype;
- stage-1 corpus manifest hash;
- stage-2 policy manifest hash;
- run config hash;
- mapper digest;
- git SHA and environment lock hash;
- early-stop curve and selected step.

### 4.4 Full-attention K/V map

Use the existing content-space K/V recipe, adapted for Qwen3.5's partial multimodal RoPE:

1. strip only the rotary 64 dimensions using the source model's own position embeddings;
2. leave the remaining 192 dimensions unchanged;
3. map K and V separately;
4. apply the receiver's own rotary embedding at the receiver positions;
5. validate against Transformers' Qwen3.5 `apply_rotary_pos_emb` on text-only position IDs.

Primary layer band: `nu = 4`, proportional relative depth over the 8 source full-attention layers. Pre-registered secondary ablation: `nu = 8`.

### 4.5 DeltaNet convolution-state map

Do not fit one unconstrained 8,192 to 10,240 dense matrix. Split the convolution channels by semantics:

- Q channels: 16 heads x 128, same source and receiver geometry;
- K channels: 16 heads x 128, same geometry;
- V channels: 32 x 128 to 48 x 128;
- lag axis: preserve all four positions.

For each target linear layer, fit source-layer and head mixing shared across the 128 feature dimension and four lag positions. Use same-phase proportional bands. Q and K have identity-compatible geometry. V needs a learned 32 to 48 head expansion.

### 4.6 DeltaNet recurrent-state map

The recurrent matrices have equal 128 x 128 cell geometry but different value-head counts. The primary stage-1 model is deliberately structured:

- select `nu = 4` same-phase source linear layers by proportional depth;
- concatenate their source value heads;
- fit a head-and-layer mixer from `nu * 32` source heads to 48 target heads;
- share that mixer over all 128 x 128 matrix cells.

This is linear, streamable, and far smaller than a dense flattened-state map. It also preserves the state matrix's key/value axes.

Stage-2 can add zero-initialized low-rank corrections in the layer/head mixing dimensions. A separable 128-axis adapter is only promoted if the primary model fails the boundary-logit gate, because it adds a large search surface and weakens interpretability.

### 4.7 Native tail recomputation

Pre-register two final mapped configurations:

- `m = 0`: pure mapped state;
- `m = 1024`: map the source state at prefix boundary `L - 1024`, then let the receiver natively process the final 1,024 context tokens.

This is the hybrid-model equivalent of the proven Qwen2.5 anchor-tail method. The recurrent state must be captured and mapped at `L - m`, not at `L`, so the receiver updates it exactly once with the native tail.

Do not include a native sink splice in the first campaign. A recurrent state is not token-separable, and the old sink splice cannot be copied safely without a new causal construction.

## 5. Training plan

### Phase 0: pins, tokenizer, and native exactness

No mapper fitting until all gates pass:

1. pinned source and receiver load as text models;
2. source and receiver prompts have identical token IDs under the receiver tokenizer;
3. native full forward equals native chunked prefill plus cached continuation within declared BF16 tolerance;
4. cache serialize, rebuild, and continue matches the untouched native cache;
5. full-attention RoPE strip/apply round-trip passes on real weights;
6. each linear layer exposes the expected conv and recurrent shapes;
7. same-model identity bridge reproduces continuation logits and greedy tokens;
8. long-prefix cache reuse does not mutate the stored parent cache;
9. no code path relies on recurrent-state rollback through `Cache.crop`.

### Phase 1: stage-1 state fit

Use the canonical `domain:generic-mix` corpus:

- 200 training documents plus 32 selection/diagnostic documents;
- five domains: code, meetings, web, puzzles, chat;
- maximum text length 32,768 for the initial campaign;
- disjoint manifests and pinned corpus revision;
- no public benchmark documents.

Capture and fit by slot:

**Full-attention K/V**

- content-space token rows;
- stride 16;
- FP64 streamed moments;
- uncentered ridge, `lambda = 0.01`;
- primary `nu = 4`, secondary `nu = 8`.

**DeltaNet conv and recurrent state**

- update the source and target caches incrementally through each document;
- take state snapshots every 512 committed tokens, including the final boundary;
- update moments online and discard each snapshot;
- weight documents equally, then checkpoints equally within a document;
- fit conv Q/K/V and recurrent head-layer mixers independently;
- compute heldout normalized Frobenius error, cosine, and receiver boundary-logit KL as diagnostics.

The state fit may use checkpoint snapshots, but the public behavior gate is receiver continuation, not state reconstruction alone.

### Phase 2: stage-2 receiver self-distillation

Use the receiver's own answers on the canonical generic-selfstudy corpus:

- 1,380 prompts total;
- first 100 held out, next 1,280 training;
- natural receiver policy continuation;
- continuation cap 1,024;
- rank 16;
- effective batch 8;
- AdamW, learning rate `3e-4`, weight decay 0;
- 5 percent warmup, then constant learning rate;
- gradient clip 1.0;
- heldout evaluation every 5 steps;
- patience 4;
- hard cap 640 optimizer steps;
- step 0 stage-1 map is always an eligible checkpoint;
- source and receiver weights frozen;
- full-vocabulary forward KL on the receiver policy turn;
- seed 0.

Train corrections for full-attention K/V and DeltaNet conv/recurrent slots. Start with slot-normalized gradient scales so the much larger recurrent tensors do not dominate solely by element count.

Run stage 2 in two controlled steps:

1. train each slot family independently against the same frozen base and heldout set;
2. initialize the joint arm from the promoted slot-family checkpoints and train jointly.

This makes failures attributable rather than hiding them in one large joint fit.

### Phase 3: pre-registered ablations

Run only after the parent configuration reproduces its gate:

| order | one changed factor | values | reason |
|---:|---|---|---|
| 1 | mapped slots | attention only; +conv; +recurrent; all | prove which hybrid state is load-bearing |
| 2 | source band | `nu=4` vs `nu=8` | shallow-source local band versus all source attention layers |
| 3 | stage 2 | stage 1 only vs rank-16 KL | quantify receiver self-distillation |
| 4 | deployment | `m=0` vs native tail `m=1024` | quality/speed frontier |
| 5 | recurrent correction | head/layer only vs separable axis rank 8 or 16 | only if boundary KL remains the limiting error |

Do not tune on the public benchmark suite. Select configurations using heldout generic-policy behavior, exactness gates, stability, and pre-registered engineering diagnostics. Use the public suite once for the promoted candidate and declared ablations.

## 6. Acceptance gates

### Gate A: implementation exactness

- native chunked versus one-shot prefill continuation agrees within tolerance;
- same-model identity bridge has no accuracy regression on a small private smoke set;
- cache save/load and batch rebuild preserve logits;
- mapper digest in the loaded artifact matches every emitted eval row;
- repeated run with the same seed and batch size reproduces per-item outputs.

### Gate B: mapped-state causality and behavior

On heldout generic documents at 1k, 8k, and 32k prefixes:

- direct cache injection runs without shape, device, or cache-class fallback;
- mapped state beats an attention-only and zero-state control on continuation KL;
- adding conv and recurrent mappings gives monotonic behavioral improvement before stage 2, or the non-improving slot is diagnosed and excluded;
- receiver greedy continuations do not loop or collapse;
- `m=1024` recomputation processes every tail token exactly once.

### Gate C: stage-2 promotion

- selected checkpoint improves heldout KL over step 0;
- generic drift and next-token entropy remain within a declared tolerance of receiver-native behavior;
- no slot has exploding norm, NaN, or systematic head collapse;
- at least two independent heldout prompt families improve, so one domain cannot dominate selection.

### Gate D: final outcome

Report the full suite even if the result is negative. The campaign is considered successful if:

- mapped aggregate quality is above 9B native with a paired 95 percent interval excluding zero on the pre-registered aggregate;
- positive receiver-gap recovery appears in at least three of the five regime groups;
- no catastrophic regression larger than 10 accuracy points appears on a benchmark without an explained protocol failure;
- mapped TTFT including map and native tail remains at least 1.5x faster than 27B native at 32k context;
- the pure map and `m=1024` arms define a useful quality/speed frontier.

These are campaign targets, not claims about expected results.

## 7. Frozen benchmark campaign

### 7.1 Arms

Every final benchmark uses paired rows and these arms:

- A: Qwen3.5-9B native;
- S1: 9B to 27B stage-1 map, diagnostic only;
- M0: selected stage-2 map, no native tail;
- M1024: selected stage-2 map plus 1,024 receiver-native tail tokens;
- B: Qwen3.8-27B native.

The publication chart can show A, the selected mapped arm, and B. Keep S1 and the second mapped arm in the result tables and raw artifacts.

### 7.2 Exact x-axis suite

**Short context, reasoning off**

- HellaSwag: 500
- PIQA: 500
- ARC-Challenge: 500

Use option-text mean-NLL scoring, no generation, no chat template.

**Short context, reasoning on**

- ZebraLogic: 200

Use one question per puzzle, thinking-on receiver chat format, temperature 0.6, top-p 0.95, top-k 20, seed 0, and the repository's retry/merge rule.

**Long context, reasoning off**

- `quality_d50q10`: 500
- `contractnli_d50q10`: 500
- `bamboo_paperqa_16k`: 84
- `longhealth_test`: 200
- `longbench2_28k`: 97

Use letter scoring and `--transfer-split ctx`. Prefill the document once and reuse it for every question from that document.

**Long context, reasoning on**

- `quality_d50q10_think`: 500
- `contractnli_d50q10_think`: 500
- `bamboo_paperqa_16k_think`: 84
- `longhealth_test_think`: 200
- `longbench2_28k_think`: 97

Use the receiver's Qwen3.8 chat template for mapped and receiver arms. Run the first 100 in document-round-robin order, then extend to all rows with the same batch size. First-pass budget is 4,096 new tokens. Retry only out-of-budget rows at `min(8192, 32768 - prompt_tokens)` and merge by item ID. Report correct, wrong, unparseable, looped, and out-of-budget counts.

**Generation, reasoning off**

- DevEval: 500 scorable items from 76 repositories, pass@1
- QMSum: 274 items from 34 meetings, key-fact recall
- MATH-500: 500 problems, `math_verify` accuracy
- BigCodeBench: 500 scorable items from 96 library groups, pass@1

Use context-only transfer and the receiver's thinking-off chat format. Run repository and library-group scorers in isolated workers. Freeze scorer versions and container hashes before generation.

### 7.3 Evaluation order

1. Infrastructure smoke: two items per benchmark and arm, not used for selection or reported as quality.
2. Native baselines A and B.
3. Full reasoning-off suite for M0 and M1024.
4. First-100 reasoning-on screen for execution health only, not config selection.
5. Full reasoning-on extension.
6. Generation suite.
7. TTFT and memory measurements at 1k, 8k, 16k, and 32k context.
8. Plot the same regime groupings and background colors as the supplied chart.

### 7.4 Statistics and reporting

- Paired bootstrap by question for short QA and math.
- Clustered bootstrap by document, puzzle, repository, meeting, or library group where applicable.
- Report A, mapped, B, mapped minus A, B minus A, and recovered gap `(mapped - A) / (B - A)` only where `B != A`.
- Pre-register one macro aggregate over the five regime groups so large 500-row datasets do not dominate by row count.
- Report output-failure classes separately from wrong parsed answers.
- Include median and p90 TTFT, map time, native-tail time, peak GPU memory, and effective speedup.

## 8. GPU plan

### 8.1 Recommended use of the current fleet

| host | GPUs | planned role |
|---|---:|---|
| `deepseek_host` | 8 x H100 SXM5 | primary implementation smokes, stage-1 capture/statistics, stage-2 training, joint fit |
| `hannah` | 4 x H100 SXM5 | receiver-native and mapped long reasoning evaluation |
| `nipun` | 4 x H100 SXM5 | second long/generation shard and independent reproduction |
| `megha` | 2 x H100 SXM5 | tokenizer/cache smokes, short QA, timing harness |
| `lily` | 2 x H100 SXM5 | reference-environment reproduction and stage-1 ablation |
| `david` | 2 x H100 SXM5 | long reasoning-off and M0/M1024 paired shard |
| `nithya` | 1 x GH200 | memory-heavy capture debugging and host-memory diagnostics |
| `yash` | 8 x A100 | 9B-native generation shards, QMSum/MATH generation, and scorer support |

Do not start by scattering one training artifact across hosts. Use `deepseek_host` as the sole authority for the promoted mapper, then copy an immutable artifact by digest to eval hosts.

### 8.2 Primary training placement

On `deepseek_host`:

- GPU 0: Qwen3.5-9B source and source prefill;
- GPUs 1 to 3: Qwen3.8-27B receiver or tensor/device-map shards;
- GPUs 4 to 7: streamed FP64 moments, mapper parameters, stage-2 optimizer state, or data-parallel heldout evaluation.

Exact placement is finalized after the real-weight memory smoke. The 27B BF16 weights are about 54 GB before runtime state, so they fit on one 80 GB H100 for inference, but stage-2 backpropagation through receiver activations should use multiple H100s.

Approximate 32k state sizes are manageable on the present fleet:

- receiver full-attention K/V: about 2 GiB;
- source full-attention K/V: about 1 GiB;
- receiver recurrent matrices: about 144 MiB in FP32 across 48 linear layers;
- source recurrent matrices: about 48 MiB in FP32 across 24 linear layers.

The principal memory risk is stage-2 receiver activation and optimizer residency, not the cache itself.

### 8.3 B200/B300 decision

**No B200 or B300 is required for the initial 32k proof and full benchmark campaign.** The current 8xH100 plus two 4xH100 hosts are the preferred setup.

Reserve or acquire **4 x B200/B300 only if** one of these follow-ups is approved:

- stage-2 continuation or context is extended well beyond 32k;
- full 128k or 262k training/evaluation is required;
- multimodal transfer is added;
- H100 stage-2 throughput is too low after kernel and device-map optimization;
- a larger recurrent-state mapper needs materially more activation memory.

If capacity is free at no operational cost, a 4xB200/B300 box can shorten the campaign, but it should not be a dependency for correctness.

## 9. Parallel schedule and ownership

### Wave 1: implementation and exactness

- `deepseek_host`: typed cache, mapper skeleton, real-weight cache and boundary smokes.
- `megha`: tokenizer/chat/position tests and native timing baseline.
- `lily`: independent native-cache and identity-bridge reproduction in the reference environment.

Stop the campaign if the native cache cannot be captured, rebuilt, and continued exactly enough to make mapper results interpretable.

### Wave 2: capture and stage 1

- `deepseek_host`: canonical capture and primary `nu=4` fit.
- `lily`: `nu=8` fit from the same immutable capture manifest.
- `nithya`: memory diagnostics and one independent state snapshot validation.

### Wave 3: stage 2

- `deepseek_host`: primary rank-16 receiver-policy distillation.
- `hannah`: heldout forward-only evaluator from immutable checkpoints.
- `nipun`: independent reproduction of the selected checkpoint and artifact digest.

### Wave 4: benchmarks

Shard by benchmark, not by partial item ranges when document cache reuse matters. Every host receives the same model pins, artifact digest, environment lock, batch size, and seed.

## 10. Planned command shapes

These commands are templates only. They are not valid until the new registry, cache, and mapper code exists.

```bash
# Native and hybrid-state smoke
python -m tools.qwen35_smoke --source qwen35-9B --target qwen38-27B --context 2048

# One generic map
KVT_RECEIVER_GPUS=1,2,3 \
python -m kvt learn \
  --prefill qwen35-9B \
  --decode qwen38-27B \
  --run-config sweeps/1019_qwen35_9b_qwen38_27b_sup1k.json \
  --device cuda:0

# Long QA, reasoning off
python -m kvt evaluate-benchmark \
  --benchmark quality_d50q10 \
  --prefill qwen35-9B --decode qwen38-27B \
  --cfg rc-<hash> --option-format letters --transfer-split ctx

# Long QA, reasoning on
python -m kvt.reason \
  --bench quality_d50q10_think \
  --prefill qwen35-9B --decode qwen38-27B \
  --cfg rc-<hash> --examples 100 --max-new 4096 --seed 0 --batch <pinned>
```

## 11. Risks and explicit blockers

1. **Current repository has no Qwen3.5 support.** Registry, loader, cache adapter, mapper, decode, reason, timing, and artifact paths all need typed hybrid-state support.
2. **Transformers version split.** The current standard environment is older than the Qwen3.8 checkpoint requirement. A pinned 5.x environment is mandatory.
3. **Hybrid state is lossy if only K/V is mapped.** Attention-only is a negative-control arm, not a plausible final system.
4. **Recurrent state cannot be rolled back by ordinary cache crop.** Do not use speculative or retry logic that mutates then crops a shared parent state.
5. **Tokenizer metadata differs even with identical BPE.** Receiver-tokenizer ID equality must be demonstrated on every data path.
6. **Partial multimodal RoPE must be implemented exactly.** Text-only position IDs still need the receiver's native Qwen3.5 rotary code.
7. **Native tail recomputation changes state causally.** It must begin from the mapped state at `L-m`, not from a state already containing the tail.
8. **KL and state reconstruction are not sufficient configuration selectors.** They are gates and checkpoint selectors. Final claims come from the frozen benchmark suite.
9. **GLM result provenance.** Lily's code and plan are present, but this checkout does not contain the claimed GLM5.3 benchmark result bundle. Obtain its mapper digest and raw evals before citing it in a paper or external report.
10. **Long-context extension is separate.** The first campaign deliberately caps training and benchmark context near 32k. A 128k or 262k claim needs a new protocol and likely B200/B300 capacity.

## 12. Go/no-go summary

Proceed with the current H100 fleet. The first engineering milestone is not mapper training. It is a receiver-native `Qwen35RowCache` that can capture, serialize, reconstruct, and continue all four state components exactly: full-attention K, full-attention V, DeltaNet convolution history, and DeltaNet recurrent matrices.

Once that passes, fit a structured `nu=4` stage-1 map, add the canonical rank-16 receiver-policy stage 2, and evaluate both pure mapping and a 1,024-token receiver-native tail. Do not request B200/B300 capacity unless the campaign expands beyond the initial 32k text-only objective or the real-weight stage-2 smoke proves H100 memory insufficient.

## 13. Execution checkpoints

### 4-hour checkpoint, 2026-10-19 18:36 PDT

- Integrated commits: `06990865` loader/registry, `129b3763` structured mapper, `65d8093e` typed hybrid cache.
- Remote focused validation: 17 tests and 2 subtests passed under Transformers 5.17.
- Pinned snapshots present on `deepseek_host`: Qwen3.5-9B `c202236...` and Qwen3.8-27B `1d4bf0f...`.
- Real H100 native generation passed for both models using the receiver tokenizer.
- Real-weight typed-cache checks passed for 103-token prefixes on both models: correct layer/state shapes, immutable cache reuse produced exactly identical logits, and one-shot versus 7-token chunking preserved the greedy argmax. BF16 maximum absolute logit differences were 0.1875 for 9B and 0.375 for 27B.
- Primary stage-1 fitter, mapped-continuation runtime, and benchmark integration are being implemented in parallel.
- Pinned model downloads were launched on `hannah` and `nipun` for parallel evaluation.
- Throughput blocker: the first optimized-kernel build failed because PyTorch CUDA 13.0 did not match system CUDA 12.8. An isolated CUDA 12.8 environment is being built from the existing Torch 2.9.1 installation. The correct PyTorch fallbacks work but are too slow for the final long-context campaign.
