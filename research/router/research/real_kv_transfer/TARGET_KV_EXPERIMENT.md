# Target-KV-conditioned speculative proposer

## Purpose

This experiment tests whether a frozen Qwen3-32B verifier's exact prompt/decode KV state can improve a frozen Qwen3-8B draft model without ever making approximate state authoritative. It follows the target-feature drafting pattern used by EAGLE-, KVSpec-, Hydra-, and HASS-style work, but conditions on selected inverse-RoPE KV tensors rather than a copied target hidden state.

The 32B verifier remains authoritative. The adapter can only change proposed tokens, which are still accepted or corrected by the 32B model. Strict equality to a separate native tokenwise run is measured independently because BF16 block verification can diverge at near-tied logits.

## Current architecture

- Frozen draft: pinned `Qwen/Qwen3-8B` revision `b968826d...` on one H100.
- Frozen verifier: pinned `Qwen/Qwen3-32B` revision `9216db...` on the other H100.
- Target signal: layers 20, 42, and 63, keys converted back to inverse-RoPE space plus values.
- Adapter: zero-gated cross-attention/residual projection into the 8B hidden width.
- Causality: training position `i` can see target KV only through position `i`. Online drafting sees only committed verifier state.
- Fast online variant: transfer only the newest target-KV position, fuse the single-key attention path, and rerank the native draft's top 32 candidates.
- Rollback: the 8B and 32B caches remain independent. Only target-verifier tokens are committed.

Raw 32B→8B cache injection and ridge-mapped draft-cache initialization are separate controls. They performed worse than an independently prefetched 8B draft and are not used as authoritative state.

## Immutable bundle workflow

`target_kv_bundle.py` creates one artifact per example plus train and held-out manifests. It supports either existing campaign captures or on-policy 32B greedy trajectories. Each bundle records:

- frozen 8B final hidden states,
- selected inverse-RoPE 32B K/V tensors,
- frozen 32B teacher logits,
- valid causal output positions,
- sample identity and checksums.

For instruction-domain training, the source manifest is a pinned Alpaca snapshot encoded with the pinned Qwen3 tokenizer. The 32B model generates 64 greedy continuation tokens from 64-token prompts. The larger run uses 224 train and 32 held-out trajectories and stores only positions 63 through 127.

## Reproduction

Run from `/home/ubuntu/kv_cache` with the isolated project environment:

```bash
export PYTHONPATH=$PWD/research/router:$PWD/research
PY=research/kv-transfer/.venv/bin/python

$PY -m router.research.real_kv_transfer.target_kv_bundle \
  --sample-ids artifacts/target-kv-proposer-8b-instruction-256-v1/sample_ids.json \
  --source-train-kv artifacts/qwen3-32b-to-8b-20260825T212500Z-amended001/captures/source/train \
  --output-dir artifacts/target-kv-proposer-8b-instruction-256-v1/bundles \
  --draft-size 8b --draft-device cuda:0 --teacher-device cuda:1 \
  --selected-layers 20,42,63 --capture-stride 1 --capture-offset 63 \
  --heldout-count 32 --on-policy-prompt-tokens 64 --on-policy-new-tokens 64 \
  --dtype bfloat16 --local-files-only

$PY -m router.research.real_kv_transfer.target_kv_proposer train \
  --bundle artifacts/target-kv-proposer-8b-instruction-256-v1/bundles \
  --checkpoint artifacts/target-kv-proposer-8b-instruction-256-v1/adapter.pt \
  --capture-manifest artifacts/target-kv-proposer-8b-instruction-256-v1/bundles/manifest.json \
  --data-manifest artifacts/target-kv-proposer-8b-instruction-256-v1/sample_ids.json \
  --assistant-model Qwen/Qwen3-8B --assistant-revision b968826d9c46dd6066d109eabc6255188de91218 \
  --target-model Qwen/Qwen3-32B --target-revision 9216db5781bf21249d130ec9da846c4624c16137 \
  --selected-layers 20,42,63 --attention-size 512 --attention-heads 4 \
  --kv-window 1 --inference-candidate-topk 32 \
  --device cuda:0 --batch-size 4 --steps 512 --lr 1e-4 --seed 0
```

The end-to-end gate is `qwen3_target_cache_mapped_draft_benchmark.py` with `--proposer-checkpoint`. It reports native target, ordinary independent-cache speculation, raw mapped-cache speculation, and learned target-KV-conditioned speculation under the same prompts and generation length.

## Promotion contract

A checkpoint is not promoted from offline metrics alone. It must satisfy all of the following:

1. Improve held-out 32B top-1 agreement and teacher KL over frozen 8B.
2. Increase real proposal acceptance on prompts excluded from training.
3. Preserve exact verifier output under the runtime's strict comparison.
4. Beat ordinary 8B→32B speculation in warmed end-to-end latency, including KV copy, adapter, synchronization, rollback, and verification.
5. Be evaluated separately from the production vLLM baseline, because the custom Transformers loop is not a serving-throughput claim.

The 64-example instruction run passed gates 1 through 3 but not gate 4. Its best global-fusion top-32 arm improved acceptance from 75.54% to 76.26% and strict equality from 3/4 to 4/4, while remaining 0.9% slower at the paired median. `PROGRESS.md` and `OUTPUTS.md` contain the complete chronology and verdict.
