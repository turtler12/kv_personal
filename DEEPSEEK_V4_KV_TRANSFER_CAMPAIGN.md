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

**Status:** complete.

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

A watchdog restores the frozen baseline service if the connector fails startup or readiness. The first attempt exposed invalid systemd JSON quoting before model load. The frozen baseline was restored and returned healthy. The corrected escaped JSON then started successfully in 360.8 seconds and registered all DeepSeek mixed-cache groups with LMCache.

### K03: exact cross-rank target-KV transfer

**Status:** complete and successful.

With fresh cache salts, rank 0 computed each 13,338-token prefix once. Ranks 1–3 then loaded the exact target KV from the shared CPU cache.

Held-out results across five fresh prefixes:

- Candidate cold rank-0 TTFT: **755.08 ms median**, 788.20 ms P95, `n=5`.
- Shared-KV ranks 1–3 TTFT: **252.24 ms median**, 285.73 ms P95, `n=15`.
- Speedup: **2.99×** relative to the same candidate's cold computation.
- Median TTFT reduction: **66.6%**.
- Relative to the frozen no-transfer other-rank baseline of 713.55 ms, transfer is **2.83× faster** and 64.7% lower.
- Every one-token validation returned exactly `amber` with the same response and reasoning hashes.

The candidate's fresh-prefix latency is close to the frozen baseline's 740.90 ms median, so the connector does not materially improve cache misses. Its gain comes from moving already-computed, same-model target KV across DP ranks.

### K04: continuation exactness with DSpark still enabled

**Status:** complete and successful.

The benchmark was extended with a 13K-prefix fixed-decode profile so a one-token match could not hide corrupted cache state. Rank 0 computed a fresh prefix, then ranks 1–3 loaded it and generated a 65-token deterministic continuation while DSpark width 7 remained active.

- 12/12 rank-pinned long continuations matched exactly.
- Each produced 65 completion tokens.
- Response and reasoning hashes formed one group within the profile.
- Transferred TTFT remained about 236–282 ms instead of 739–794 ms cold.

A separate held-out concurrency-8 test generated 48 transferred 65-token responses. All 48 matched their rank-0 primes exactly. Client TTFT was **444.08 ms median** and **555.50 ms P95**.

This shows the useful interaction: LMCache transfers authoritative DeepSeek target KV to reduce prefill latency, while DSpark continues accelerating output-token verification. DFlash was not used because no DeepSeek-compatible DFlash head exists.

### K05: concurrency and first-fill behavior

**Status:** complete and successful for warmed prefixes.

Across three fresh cache salts at concurrency 8:

- The first cold wave had **1672.48 ms median** and 1804.48 ms P95 TTFT (`n=24`).
- Once the shared KV existed, repeated requests had **471.74 ms median** and 779.92 ms P95 (`n=48`).
- This is a **3.55×** median speedup and **71.8%** lower median TTFT.

The external cache removes the need to prewarm all four DP ranks independently. It does not eliminate the first request that creates a new prefix. A single-flight request coordinator would still help prevent simultaneous first-fill work.

### K06: failure-safe candidate and restart persistence

**Status:** partially successful; recovery orchestration remains the blocker.

The proven connector initially used `kv_load_failure_policy=fail`. It was then changed to `recompute` and tested across model and cache-server failures.

- A known cached prefix survived a full model-process restart while the LMCache server remained alive. Rank 3 returned the exact `amber` result in **558.53 ms**.
- With the LMCache server stopped, `/health` remained HTTP 200 and a fresh 13K-token request completed exactly via target recomputation. However, TTFT rose to **42.05 s**, dominated by the 30-second message-queue timeout and degraded transition.
- Restarting only the LMCache server recovered just **5 of 8** worker registrations. Fresh cache-miss requests still completed exactly on every DP rank, but shared-prefix loads on ranks 1 and 2 hung for 90–180 seconds. Rank 3 still transferred in **219.51 ms**.
- This is not a steady-state correctness failure. It is a cache-server restart recovery bug and a production blocker because `/health` and short requests cannot detect it.

The first low-timeout restart was not a valid timeout result. The new process began before the previous model workers released HBM, so workers saw only 47.85 GiB free instead of the required 64.13 GiB and aborted before model load. A later clean stop revealed why: after the model exits, the LMCache server retains CUDA IPC mappings and about 29 GiB on one GPU. The cache server must stop before model restart or be recreated before model startup.

A clean stack restart with 3-second message-queue timeout released HBM to 659 MiB, then reached KV registration. It still failed because one of the eight workers needed longer than 3 seconds for the server to wrap and register 170 mixed-cache tensors. The exact causal error was `LMCache server did not respond to register_kv_caches within 3.0s`. Thus 3 seconds is below the valid initialization floor. A 10-second arm is now being tested as the next compromise.

The arm must repeat exact all-rank transfers, then intentionally stop and restart the cache server again. If independent recovery remains incomplete, the safe operational contract is a coordinated stack restart: stop the model, restart the cache service to release retained CUDA IPC mappings, then start the model after the cache is ready. Otherwise the frozen no-transfer service will be restored.

### K07: valid timeout floor and coordinated recovery

**Status:** successful with a coordinated-stack operational requirement.

A 10-second message-queue timeout and 2-second heartbeat initialized all eight workers successfully. Three fresh long-continuation prefixes were evaluated on all four DP ranks:

- 12/12 requests completed with one exact response/reasoning hash group.
- All responses contained 65 completion tokens.
- Cold rank-0 median TTFT was **767.18 ms** after the one-time post-start compilation request.
- Cross-rank transfer median TTFT was **286.45 ms** across nine rank-1/2/3 loads.
- The held-out speedup was **2.68×** relative to candidate cold prefill.

With the cache server deliberately stopped, the model stayed healthy and returned the exact one-token result through target recomputation in **10.73 s**. This is still a degraded path, but it is **3.92× faster** than the 42.05-second fallback observed with a 30-second connector timeout.

Independent cache-server restart is not safe in LMCache 0.5.1 because not every TP worker reliably re-registers. Also, stopping the model first can leave roughly 29 GiB of CUDA IPC mappings retained by the cache server. The validated recovery order is therefore: stop model, stop or recreate cache server, verify HBM release and cache readiness, then start model.

The final coordinated restart completed in 348.7 seconds and registered exactly eight KV workers. The real OpenAI-compatible SSE interface then passed:

- `/health` returned HTTP 200 and `/v1/models` returned `deepseek-v4-flash-0731`.
- Rank-pinned cold prime plus ranks 1–3 produced 4/4 exact 65-token outputs.
- Final cross-rank TTFTs were 378.87, 209.92, and 215.40 ms, for a **215.40 ms median**.
- A concurrency-8, two-repeat run produced 16/16 exact outputs with **591.27 ms median TTFT**.
- Across the whole frozen analysis set, **127/127 checked responses matched within their deterministic profile**.
- The model, LMCache server, and gateway containers were all running after validation.

## Result

The successful method is same-model DeepSeek target-KV sharing across the four DP replicas with LMCache MP, while retaining DSpark width-7 speculative decoding. It lowers held-out serial TTFT from a 713.55 ms no-transfer cross-rank baseline to 252.24 ms at the strongest repeated setting, a **2.83× speedup** and **64.7% reduction**. Under concurrency 8, warmed shared KV lowers median TTFT from 1672.48 to 471.74 ms, a **3.55× speedup** and **71.8% reduction**. The hardened 10-second timeout preserves exact output and improves cache-outage fallback from 42.05 to 10.73 seconds, but coordinated cache/model restart is mandatory with LMCache 0.5.1.

Reproducible raw JSON, `summary.json`, `analyze.py`, and four research figures are under `results/deepseek-v4-kv-transfer-20260904/`.

### Final host state

The LMCache candidate is a validated research result, not a production promotion. LMCache 0.5.1 did not pass independent cache-server recovery, so the host was safely rolled back after evidence capture. The original no-transfer DeepSeek service is active, `/health` returns HTTP 200, `/v1/models` returns `deepseek-v4-flash-0731`, the gateway is active, the model command contains no KV-transfer configuration, and no LMCache container remains running.
