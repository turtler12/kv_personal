# ROUND 4 — W-INT / W-FIT-7B: q25-7B → q25-72B G2n8 (2026-10-16)

Owner: W-INT (integrator → 7B fit). Branch: round4-g2n8 @ 61b49436. Fit host: deepseek (8×H100).

## Phase 1 — integration (DONE, T+~60min)

- Merged lily a10b9456 (G2n8 machinery) into manifold-1015 → `round4-g2n8`.
  UNION resolution: our anchor_tokens / moment_weight / optimizer(muon) / layer_override /
  packed bridge / KVT_MAP_FP32 streaming kept AND lily's adapter="full", generic_data /
  gold_traces, chat-corpus stage-2 plumbing (prefix_mix, continuation_source/mode, chat_layout,
  min_response, divergence, trace_target/loss, pair_shuffle), batched `loss_many` (falls back to
  per-doc for the manifold arms), fused map (KVT_MAP_FUSED opt-in; packed stays the default and
  now refuses mlp artifacts), speed knobs (KVT_TEACHER_MEMO_GPU_GB / KVT_HELDOUT_SRC_CACHE_GB /
  KVT_DISTILL_RECOMPUTE), early-stop infra shared.
- basecache PINNED re-pinned `d016abd779107a9a` without a SCHEME bump: the merged
  stage-1 path carries the union of default-off knobs; every knob enters the base-cache key only
  when set, so existing cached bases keep their keys (rationale in tests/kvt/test_basecache.py).
- Qwen2.5 port:
  * `generic-selfstudy-q25` (kvt/reasoning_corpus.py CORPORA, format "localtext" → stage-2 uses
    chat_layout=prompt, continuation_mode=natural, continuation_source=next, min_response 0;
    rev pinned by W-DATA after generation).
  * ALL 1,380 rows non-thinking (PLAN decision 2: Qwen2.5 has no thinking mode; the puzzle/chat
    families' "reasoning on" flag becomes plain non-thinking generation — documented port
    semantics change). Response = TAIL + 72B text + <|im_end|>, NO think block, cap 2,048.
  * v1 row ids / ORDER / held-out split (first 100 = 20 per family) preserved → held-out KLs
    comparable across the 3B/7B/14B lines.
  * `python -m kvt.generic_data selfstudy-q25-prompts`: generation prompts + the TOKENIZER GATE
    (every v1 prefix re-counted with the pinned q25-72B tokenizer must equal the stored Qwen3
    count; Qwen2.5/Qwen3 BPE byte-identical on plain text, tools/tok_gate.py precedent).
  * `selfstudy-q25 --responses F`: merge + response-level 13-gram decontamination against the
    DECONTAM eval set — zebralogic + quality_d50q10 / contractnli_d50q10 / longhealth_test /
    bamboo_paperqa_16k / longbench2_28k (the *_think benches are the same docs/rows as our
    letters benches, so all four round-4 evals are covered) — then prints the sha256 to pin.
- Tests: Linux (deepseek + nipun independently) 577 passed / 5 skipped; the only failures are
  2 test-ordering pollutions that pass in isolation (pre-existing on both parents). macOS arm64
  has a pre-existing suffstats tolerance failure on both parents (2.5e-4 vs 2e-4; not merge-caused).
  New: tests/kvt/test_selfstudy_q25.py (4), test_distill_anchor spy updated to the merged
  source_layers(prefix, di) signature, test_qmsum_gen skips kvlingo-only 1013 benches (bcb /
  math500 — the ridge/heterofold triple never existed on lily either).

## Phase 2 — 7B→72B G2n8 fit (PENDING W-DATA corpus manifest)

Config: sweeps/1018_g2n8_7b.json via tools/make_g2n8_7b_sweep.py (regenerate after the pool lands;
draft slug verified on deepseek: `kvlingo · domain:generic-mix n200+32 L32768 s16 scan240 · base
nu8 uncentered · distill n1280+100 L12288 steps640 rank16 cont2048:natural
data:generic-selfstudy-q25 loss:kl1 lr:constant docs:overlap-base · stop:early(p4,every5) · seed0`).
store_tag family g2n8-7b-*.

- Stage 1: ν8 uncentered ridge base on domain:generic-mix (200+32 × 32k, stride 16), relative-depth
  band 28 → 80. fp64 suffstats: hog's feasibility verdict (nu-INDEPENDENT; full source-layer Gram)
  — 7B has 28 layers < 14B's 48 (104.4 GB), so well under deepseek's 1.77 TB RAM; CPU fit fallback
  not needed. Shared q25-72B B-side captures from W-DATA land in /dev/shm/kvt-cap (340G free —
  watch: 72B capture ~150-200 GB; set KVT_CAPTURE_STORE to disk if tight).
- Stage 2: rank-16 distill on reasoning:generic-selfstudy-q25 (eff_batch 8, lr 3e-4 constant,
  warmup 5%, early stop p4/every5 cap 640, ctx 12,288). Memory watch: 72B student at 12k ctx —
  reduce to ≤8,192 and document if OOM.
- EVAL (letters n=150 ctx seed 0): m=0, anchor m=1024, anchor m=1024+sink1 on quality_d50q10 +
  contractnli_d50q10 + longhealth_test + bamboo_paperqa_16k (LongHealth recovery = primary
  outcome). n=300 extension on quality/CNLI if pooled beats .740.
- Dominance verdict vs 14B native (tools/dominance_stats.py, committed native rows).
- TTFT: ν8 doubles map FLOPs vs ν4 (8 vs 4 source layers) → re-measure with tools/ttft_bench.py,
  10 reps, vs the inherited 7B pipeline numbers (1706/2720 ms).

## Results

(to be filled)

| arm | quality_d50q10 | contractnli_d50q10 | longhealth_test | bamboo | pooled |
|-----|----------------|--------------------|-----------------|--------|--------|
| g2n8-7b m0 | | | | | |
| g2n8-7b anchor m1024 | | | | | |
| g2n8-7b anchor m1024+sink1 | | | | | |
| 14B native (committed) | | | | | |
