# 1018: the generic KV map on a non-Qwen family (ERNIE-4.5 0.3B → 21B-A3B MoE), G2n8-sup1k recipe

*2026-10-18, in progress.* Live state / resume commands: `scratchpads/1018_nonqwen_state.md`.

**Re-plan (user, 2026-10-18 ~06:20 UTC: "no niche models").**
- **Primary:** `mistralai/Ministral-3-3B-Instruct-2512-BF16` → `mistralai/Mistral-Medium-3.5-128B` (dense, 8 KV × 128 both,
  full attention, shared tokenizer; YaRN differs: source factor 16 / orig 16,384 + llama-4 query scaling β .1, receiver
  factor 64 / orig 4,096, attention factor 1.416; receiver FP8 checkpoint dequantised to bf16 ≈ 250 GB on 3 H200s).
  Cost ≈ 0.04–0.05× of a receiver prefill.
- **ERNIE (below): minimal proof of concept only** (answers → stage 1 + 2 → QuALITY-off natives + map, one GPU, background).
- **Secondary** (if time, or if the Mistral path fails): DeepSeek-R1-Distill-Llama-8B → -70B. **Dropped:** Ling (Track B).
- **Future work:** Gemma 4 (irregular attention: K = V global layers, per-layer-type head dims, shared-KV source).

**Question.** Does the canonical generic recipe (G2n8-sup1k, `rc-8660e1807241`, reports 1016 / 1017) work outside Qwen3, for a
small → large pair with a real cost saving, where the receiver is a MoE?

## 0. Protocol
- **Pair (Track A):** source `baidu/ERNIE-4.5-0.3B-PT` (rev b565cf6; dense, 18 layers, 2 KV heads × 128) → receiver
  `baidu/ERNIE-4.5-21B-A3B-PT` (rev 87db954; MoE, 28 layers, 4 KV heads × 128, 64 experts top-6 + 2 shared, ~3B
  active). Both: rope θ 5e5 (no scaling, interleaved-pair RoPE), full attention, vocab 103,424, identical tokenizer and
  chat-template files (sha-checked). bf16 receiver (FP8 receivers have no backward in transformers 4.57).
- **Recipe = `sweeps/1017_receiver_sup1k.json`, unchanged.** Only the pair changes. Couplings forced by the pair
  (declared):
  - map output space = 28 layers × 4 KV heads × 128; source features = 8 source layers × 2 KV heads × 128 = 2,048 per
    token (Qwen 1.7B → 8B: 8,192 → 1,024);
  - relative-depth bands c(t) = t·17/27, 8 source layers each;
  - tokenizer = ERNIE's.
- **Stage-1 data:** the same 240 generic-mix pool texts. All 240 reach 32,768 ERNIE tokens (median ERNIE / Qwen token
  ratio 1.06), so the base doc set (200 train + 32 selection, key order) is unchanged; each doc is the first 32,768
  ERNIE tokens of the same text.
- **Stage-2 data:** the same 1,380 `generic-selfstudy-v1` prompts (sha256 41ee9cde…), re-wrapped in ERNIE's chat
  template (`<|begin_of_sentence|>User: … \nAssistant: `). ERNIE-4.5-PT has no thinking toggle, so every row is served
  as the plain turn (the no-think equivalent) with the non-thinking sampling (T .7, top-p .8, top-k 20); per-row
  streams `item_seed(0, str(i))` unchanged. Answers = the receiver's own turns, cap 1,024.
- **Evals:** natives (source, receiver) and the map, paired, document-clustered 95% CIs; reasoning off.
