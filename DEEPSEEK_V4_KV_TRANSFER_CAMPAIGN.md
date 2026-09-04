# DeepSeek V4 Flash KV-Transfer Campaign

Date: 2026-09-04

## Goal

Reduce time to first token for `deepseek-ai/DeepSeek-V4-Flash-0731` by transferring or offloading the target model's own KV cache. Preserve target-authoritative output. Combine the winning cache path with the existing DSpark speculative decoder where useful.

## Promotion criteria

A candidate is promoted only if all of these hold on held-out prompts:

1. The target model, tokenizer, rope settings, quantization, cache dtype, and cache salt identity match.
2. Greedy response and reasoning hashes match the exact control for deterministic validation prompts.
3. Median TTFT improves by at least 15% for a reused 13K-token prefix.
4. P95 TTFT does not regress by more than 10%.
5. The live engine, gateway, and public readiness paths recover after every restart.
6. A rollback to the original service remains available.

## Starting runtime

- Hardware: 8 × NVIDIA H100 80GB HBM3.
- Model: DeepSeek V4 Flash, 284B total / 13B active MoE.
- vLLM: 0.25.0 container.
- Parallelism: DP4 × TP2 with expert parallelism.
- KV: FP8, block size 256, GPU utilization 0.81.
- Decode: DSpark greedy speculative decoding, width 7.
- Maximum context: 131,072 tokens.
- Maximum batched tokens: 16,384.
- GPU headroom at idle: roughly 1.0–1.2 GiB per GPU.
- Host headroom: about 1.5 TiB free RAM and 25 TiB free storage.

The exact pre-campaign systemd service was backed up as `/etc/systemd/system/deepseek-v4.service.bak-kvtransfer-20260904` and its effective unit was captured at `/home/ubuntu/deepseek-v4.service.pre-kvtransfer.txt`.

## Candidate rationale

### A. LMCache multiprocess shared L1

The installed image already contains LMCache 0.5.1, NIXL 1.3.0, and vLLM's `LMCacheMPConnector`. The connector explicitly understands MLA and removes the duplicate TP dimension for MLA cache identity. A single host-level LMCache MP server can hold target KV in CPU memory and make one DP rank's computed prefix available to the other ranks. This directly addresses the measured failure mode where ordinary warmup only fills one of four independent DP caches.

### B. LMCache local disk or GDS

The host has abundant storage. Disk-backed KV could preserve prefixes beyond process restarts, but it adds serialization and storage latency. It is a second-stage durability experiment, not the first latency candidate.

### C. SimpleCPUOffloadConnector

Built into vLLM and low dependency risk. It extends each worker's cache capacity but does not obviously share KV across DP engines. Useful as an eviction-resilience control, not the primary cross-rank transfer candidate.

### D. NIXL prefill/decode disaggregation

Exact same-model KV transfer is possible, but a useful split needs separate prefill and decode GPU pools. The current model already nearly fills all eight GPUs. Reducing either pool would change the DP4 × TP2 serving topology and has a high restart and throughput cost. Test only after shared-host LMCache.

### E. DFlash or cross-model bridge

No DeepSeek-compatible DFlash checkpoint exists. Qwen DFlash cannot safely supply DeepSeek tokens or KV. Learned cross-model KV bridges remain approximate and previously failed rollout-quality gates. Neither is on the exact promotion path.

## Experiment log

### K00: live audit and rollback snapshot

**Status:** complete.

- All model, gateway, and Cloudflare services were active.
- Four consecutive availability samples showed zero running and waiting requests and 0% GPU utilization.
- The live container already includes all software needed for an LMCache experiment.
- LMCache source contains explicit DeepSeek V4 mixed-cache and MLA handling.

**Next:** establish a clean cross-rank baseline. Prime one DP rank, then request the identical salted prefix on the other ranks. This isolates the exact gap that shared KV transfer should close.

### K01: cross-rank control without external KV transfer

**Status:** complete.

For three fresh cache salts, the same 13,338-token prompt was sent to ranks `0,1,2,3,0`. The first visit to each rank measured independent cold prefill. The final rank-0 visit measured a local GPU-cache hit.

Observed across 15 successful requests:

- All 15 responses were exactly `amber` with response SHA-256 `b1601f69…91c7`.
- Median TTFT for the nine first visits to ranks 1–3 was **713.55 ms**.
- Median TTFT for the three final rank-0 local hits was **174.82 ms**.
- The cross-rank opportunity is therefore **4.08×**. A transferred hit can spend up to about 539 ms and still break even with recomputation, although the promotion gate requires at least a 15% improvement.
- First visits across all ranks had a **740.90 ms** median TTFT.

Raw requests and computed summary are in `results/deepseek-v4-kv-transfer-20260904/e00-cross-rank-baseline/`.

**Interpretation:** normal vLLM prefix caching is exact and fast after a local hit, but it does not share the computed prefix across the four DP engines. This directly validates the target for an external same-model KV cache.

### K02: LMCache MP startup canary

**Status:** running.

A separate bounded LMCache 0.5.1 multiprocess server was started from the exact immutable vLLM image. Configuration: 64 GiB lazy CPU L1, 4 GiB initial allocation, 256-token chunks, eight GPU and eight CPU worker slots, LRU eviction, and host IPC/networking. It became ready on `tcp://127.0.0.1:5555` while the baseline model remained healthy. Startup added one 522 MiB CUDA process and left roughly 1 GiB of HBM headroom.

The installed external `LMCacheMPConnector` is selected by vLLM and subclasses `SupportsHMA`. Its source explicitly validates mixed KV-cache groups and implements MLA-aware TP identity. This corrects the generic warning about the older built-in connector, but it does not prove DeepSeek correctness. Earlier Qwen LMCache runs diverged, so exact output replay is a hard gate.

The model is now restarting with only this additional setting:

```json
{
  "kv_connector": "LMCacheMPConnector",
  "kv_role": "kv_both",
  "kv_load_failure_policy": "fail",
  "kv_connector_extra_config": {
    "lmcache.mp.host": "tcp://127.0.0.1",
    "lmcache.mp.port": 5555,
    "lmcache.mp.mq_timeout": 30,
    "lmcache.mp.heartbeat_interval": 10
  }
}
```

A watchdog restores the frozen baseline service if the connector fails startup or readiness. If it starts, first run an exact rank-0-store/rank-1-to-3-load replay before any performance claim.
