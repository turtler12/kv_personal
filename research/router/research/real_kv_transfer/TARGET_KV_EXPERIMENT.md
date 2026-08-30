# Target-KV proposer real-data experiment

The builder consumes the campaign's committed `sample_ids.json` selection token IDs and
the matching remote `source/selection` Qwen3-32B cache shards. It loads immutable Qwen3-32B
and Qwen3-0.6B revisions on separate devices, selects layers 20, 42, and 63,
removes RoPE from keys at positions `offset + n * stride`, and writes one `.pt`
per example plus combined, train, and held-out manifests. Per-example files let
training stream only `--batch-size` examples through CPU and GPU memory.

From `research/kv-transfer`, on the two-H100 campaign host:

```bash
uv run python -m router.research.real_kv_transfer.target_kv_bundle \
  --sample-ids artifacts/qwen3-32b-to-8b-20260825T212500Z-amended001/sample_ids.json \
  --source-train-kv artifacts/qwen3-32b-to-8b-20260825T212500Z-amended001/captures/source/selection \
  --output-dir artifacts/target-kv-proposer/bundles --teacher-device cuda:0 \
  --draft-device cuda:1 --capture-stride 4 --heldout-count 4 --local-files-only

uv run python -m router.research.real_kv_transfer.target_kv_proposer train \
  --bundle artifacts/target-kv-proposer/bundles \
  --checkpoint artifacts/target-kv-proposer/adapter.pt \
  --capture-manifest artifacts/target-kv-proposer/bundles/manifest.json \
  --data-manifest ../../results/qwen3-8b-to-32b-20260819T030800Z/ridge/sample_ids.json \
  --assistant-revision c1899de289a04d12100db370d81485cdf75e47ca \
  --target-revision 9216db5781bf21249d130ec9da846c4624c16137 \
  --device cuda:1 --batch-size 1 --steps 8

uv run python -m router.research.real_kv_transfer.target_kv_proposer eval \
  --bundle artifacts/target-kv-proposer/bundles \
  --checkpoint artifacts/target-kv-proposer/adapter.pt \
  --capture-manifest artifacts/target-kv-proposer/bundles/manifest.json \
  --data-manifest ../../results/qwen3-8b-to-32b-20260819T030800Z/ridge/sample_ids.json \
  --device cuda:1 --batch-size 1
```

The eval output reports held-out baseline and adapted teacher KL and top-1
agreement. No GPU command is run by CPU tests.

## Serving boundary

The checkpoint and `GatedTargetKVCrossAttention.forward` are directly usable in
an autoregressive draft loop: capture the frozen 0.6B final hidden for each
draft token, pass it with inverse-RoPE target KV, then apply the frozen tied LM
head. The remaining integration gap is wiring this call into a production
speculative-decoding scheduler and incrementally appending target KV. This
repository currently provides no serving scheduler hook, so the experiment does
not claim end-to-end autoregressive latency until that wiring is implemented.
