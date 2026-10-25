# 1018 GLM pair plan: GLM-4-9B-0414 → GLM-4.7 (one generic map, G2n8-sup1k recipe, entire cache mapped)

## Why not DeepSeek-V4-Flash → V4-Pro (checked on the Hub 2026-10-18)
- **Memory.** V4-Pro is 1.599T params: 1.57T of them are I8-packed FP4 experts, ≈1.6 TB on disk. That is more than
  either offer (4×B300 = 1.15 TB; 8×H200 = 1.13 TB) before any activations or the 291 GB Flash source. Stage 2
  backprops through the receiver, and our stack has no FP4/FP8 backward, so it would need a bf16 Pro (~3.2 TB).
- **Cache.** V4's state is not per-token K/V. It is one latent KV head × 512, a sliding window of 128, the sparse
  indexer's keys, and CSA/HCA compressed attention (see DEEPSEEK_V4_FULL_KV_TRANSFER_CAMPAIGN.md). "Map the entire
  cache" means mapping several different caches, and none of it is in transformers 4.57.
- **GLM-5.x** (glm_moe_dsa, 753B; MLA + DSA indexer; vocab 154,880; needs transformers 5.x) has the same problems
  at 1.5 TB bf16. Its only small same-vocabulary sibling, GLM-4.7-Flash, uses a different architecture (MLA).

## Pair (verified)
| | GLM-4-9B-0414 (source) | GLM-4.7 (receiver) |
|---|---|---|
| rev | 645b8482494e31b6b752272bf7f7f273ef0f3caf | 602d01efcdd332c5238ca4bcede555defbe83eb7 |
| arch (4.57) | `glm4` dense, 9.4B | `glm4_moe`, 358B total, 32B active (160 experts top-8, 3 dense layers) |
| layers × KV heads × head_dim | 40 × 2 × 128 | 92 × 8 × 128 (+1 MTP layer, unused) |
| RoPE | partial 0.5 (dims 0–63), **interleaved**, θ 1e4 | partial 0.5 (dims 0–63), **half-split**, θ 1e6 |
| k_norm | none | yes (QK-norm) |
| max pos | 32,768 | 202,752 |
| tokenizer | base vocab + merges identical (vocab sha b822edda833e, merges 437c9a7b92fb); the 4.7 adds 22 specials (`<think>` 151350, `</think>` 151351, `/nothink` 151360, tool tokens) that are untrained rows in the 9B's 151,552 embedding | |

- Sequence start: both templates open with `[gMASK]<sop>` (151331, 151333). The tokenizer adds no specials.
- Prefill FLOPs: 9.4B vs 32B active, plus 40×32 vs 92×96 attention heads, so map + 9B ≈ 0.2–0.3 of the receiver.

## Code edits (CPU tests + one GPU smoke each)
1. **registry** (`kvt/registry.py`): `glm4-9B`, `glm4.7-355B` pins with the expected
   layers / KV heads / head_dim / θ.
2. **Generic multi-GPU receiver loader**: move the layer-balanced device_map out of `kvt/mistral3.py` into the
   registry loader for AutoModel receivers (`KVT_RECEIVER_GPUS`). The MoE layer-size estimate uses glm4_moe fields
   (n_routed_experts, moe_intermediate_size, n_shared_experts). Ignore the MTP layer-92 weights.
3. **Partial RoPE** (`kvt/arch.py`, `QwenRotaryAdapter` in `kvt/modeling.py:92-160`):
   - `rotary_dim` = the rotary module's cos width (64);
   - strip/apply rotate only `[..., :rotary_dim]` and pass the rest through;
   - conventions: `glm4` → interleaved-partial, `glm4_moe` → half-split-partial.
   - Audit every direct `_cos_sin` / `require_half_split` user (map_fused, ...) so it raises or handles partial.
     It must not silently rotate 128 dims.
   - Test: exact equality vs transformers' own `glm4` / `glm4_moe` `apply_rotary_pos_emb` (tiny random configs),
     plus a capture → strip → apply round trip on tiny random models.
4. **Chat format GLM** (`kvt/chat.py`):
   - Use the RECEIVER's (4.7) template for every arm: `[gMASK]<sop><|user|>\n` … `<|assistant|>`, then `<think>`
     (thinking on) or `</think>` (thinking off).
   - Stop ids: `<|user|>`, `<|observation|>`, `<|endoftext|>`.
   - Verify byte-equality against `apply_chat_template` for both flags.
   - `requires_bos` generalised to a prefix tuple `[gMASK]<sop>`; `check_bos` checks it exactly once.
   - `family_of_model_id`: `zai-org/GLM-4` → glm4.
   - The small-native arm uses the 9B's own template tail (it has no thinking mode, and `<think>` is untrained for
     it). The mapped and big arms use the 4.7 tail. Declared.
5. **Position 0 never raw**: prepend `[gMASK]<sop>` to every stage-1 generic-mix doc / calibration sample and every
   raw-letters eval prompt (`--bos` path, extended to multi-token prefixes). Trim stage-1 docs to 32,766 content
   tokens (9B max pos 32,768). Declared as the only recipe deviation.
6. **MoE fast path** for `glm4_moe`: the 4.57 `moe()` loops over all 160 experts with a `torch.where` sync each,
   about 14k syncs per decode step. Replace it with one bincount per layer + a loop over active experts (or
   `torch._grouped_mm` if the pod torch has it). It must stay autograd-transparent for stage 2. GPU closeness smoke
   vs the stock module.
7. **Policy answers**: `tools/gen_policy_answers.py` for glm4.7-355B (1,380 prompts, cap 1024, per-row thinking flags
   and seeds). Throughput smoke first. If HF is under ~200 tok/s aggregate, a vLLM side-venv generator writes the
   same manifest (token ids only).

## Pod order (4×B300 preferred: fewer pipeline hops, ~100 GB/GPU headroom; 8×H200 also fits)
0. Weights to local disk (717 GB + 19 GB; ≥1.2 TB local disk). Load checks; a GPU RoPE round-trip on real weights.
1. Generate the receiver's answers to the 1,380 generic prompts (cached under `policy_answers/glm4.7-355B/cap1024`).
2. Fit ONE map: `kvt learn --prefill glm4-9B --decode glm4.7-355B --run-config sweeps/1018_glm_sup1k.json` (the
   sup1k recipe; ν 8; K/V 2,048 → 1,024 per target layer, ~0.39B params). Stage-1 capture ≈ 154 GB receiver + 17 GB
   source (in RAM). Monitor the early-stop KL.
3. Natives: 9B / 4.7 on ZebraLogic (reasoning on, 200, `--max-new 8192 --retry-oob-from 4096`), QuALITY (500,
   letters + prefix), DevEval (500).
4. Mapped arm on the same three benches; plot like 1013_p1 (small, map, big) + gap recovered + measured prefill
   speedup.

---
## 2026-10-18 update: pair switched to GLM-4.7-Flash -> GLM-5.3 (the GLM-4.7 plan above is superseded)
Pushed on lily (each with CPU tests on tiny random models; GLM-5 code runs on transformers 5.20.1 only, imported lazily):
- 21a26bb9 partial RoPE (glm4 / glm4_moe) + GLM4 chat formats (kept, generic).
- e421b66a GLM5 chat format (GLM-5.3 template, Reasoning Effort High by default, KVT_GLM5_EFFORT), glm4_flash native
  format, registry pins glm4.7-flash @7dd20894 / glm5.3 @ba32f8c1.
- df25b767 kvt/glm5.py: FP8 receiver over KVT_RECEIVER_GPUS, RowCache (latent 512 + rope key 64 + indexer 128),
  chunked prefill (KVT_PREFILL_CHUNK), left-padded continuous-batching decode; kvt.arm/decode/reason dispatch.
- e7f7e086 / 9040fa31 tools/glm5_smoke.py native.
- sweeps/1018_glm5_sup1k.json = 1017 sup1k with base.context_len 31488 (tokenizer-forced: GLM tokens ~0.98x Qwen3; only 186 of the 240 generic-mix docs reach 32,768 GLM tokens, all reach 31,491) -> rc-0d2800dd76de; the same 232 docs, stride 16.
- 7b5bdb90 kvt/glm5_map.py (stage 1 moments ridge, stage 2 rank-16 KL with FP8 input grads, indexer map stage 1
  only), kvt/fp8_grad.py, stage-1 [gMASK]<sop>, sweeps/1018_glm5_sup1k.json, glm5_smoke.py map.
Fit: KVT_RECEIVER_GPUS=1,...,7 KVT_GLM5_POLICY=<turns.json> python -m kvt learn --prefill glm4.7-flash
  --decode glm5.3 --run-config sweeps/1018_glm5_sup1k.json --device cuda:0   (rc-0d2800dd76de)
Mapped arm: python -m kvt.reason --bench {zebralogic,quality_d50q10_think,deveval_think} --prefill glm4.7-flash
  --decode glm5.3 --cfg rc-<hash> --examples N --batch <explicit>
Declared deviations: indexer map not trained in stage 2; GLM-5.3 thinking-off = "<think></think>"; stage-2 turns from
OpenRouter (all thinking on); stage-1 docs = [gMASK]<sop> + 32,766 content tokens.
