# DeepSeek V4 full-prompt state surrogate

This directory reproduces the **research-only** cold-prefill candidate from
`DEEPSEEK_V4_FULL_KV_TRANSFER_CAMPAIGN.md`.

The hook keeps the full prompt. It runs DeepSeek V4's native attention and
writes native target-shaped MLA, CSA/HCA, and indexer cache state. During
prefill only, it replaces the last selected routed-FFN contributions with zero.
Decode and DSpark width 7 still run through the complete target.

This is approximate prompt state, not exact KV transfer. The promoted exact
path is same-target LMCache transfer for an already-computed prefix. That path
is documented separately in `DEEPSEEK_V4_KV_TRANSFER_CAMPAIGN.md`.

## Build

```bash
docker build -t vllm-fullkv-hook:20260906-v2 \
  research/kv-transfer/deepseek_v4_fullkv
```

Copy `v4_surrogate_hook.py` to the remote hook directory as `sitecustomize.py`.
Then run `start_candidate.sh 41 v4_moe_only 8 1` for the isolated TP8 research
arm.

`v4_moe_only_global` synchronizes the branch across DP ranks and exists only to
measure isolated serial DP4 requests. It is unsafe for concurrent mixed prefill
and decode. Neither mode should replace production without a larger quality
and load-validation campaign.

## Validated boundary

- Full prompts are sent unchanged.
- Real OpenAI-compatible streaming endpoint is exercised.
- LongBench v2 candidate quality was 33/60 versus 31/60 native in one frozen
  comparison, with 49/60 answer agreement.
- On a matched 16-case serial set, candidate accuracy was 9/16 versus 8/16 and
  answer agreement was 13/16. Median-of-paired TTFT speedup was 1.156x, while
  the ratio of aggregate medians was only 1.048x.
- C8 throughput latency regressed under TP8, so this candidate was not promoted.
- The original DP4 x TP2 production service was restored after the experiment.
