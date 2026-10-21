# vLLM probe (agent VLLM, 2026-10-21)

## Verdict: mapped-arm KV injection into vLLM is HARD, not EASY. Do not adopt vLLM.

The question was whether model B in vLLM can decode from an externally supplied (mapped) KV cache *easily*. It can be
done, but not easily:

- **GQA (Qwen3, Mistral): HARD, about 5-8 days, medium risk.**
- **MLA/DSA (GLM): HARD, about 8-15 days, high risk.** GLM-4.7-Flash alone (plain MLA, no indexer) is about 4-6 days.
- **Native generation alone: 2-4 days.** This is not a reason to adopt vLLM, since natives already run via OpenRouter.

The measurements below also show no speed reason to switch: on the same items kvt's engine is level with vLLM.

## Why GQA is HARD and not EASY

The hook exists. vLLM 0.32.0 has a custom KV connector API (`KVConnectorBase_V1`):

- It is loaded from outside vLLM via `kv_transfer_config.kv_connector_module_path` (`config/kv_transfer.py:81`, `factory.py:103`).
- It works with the offline `LLM` class on one GPU.
- `get_num_new_matched_tokens` (`v1/base.py:501`) can claim exactly L prefix tokens. `start_load_kv` then scatters K/V into the paged blocks.
- The layout is compatible:
  - vLLM stores keys after k_norm and after RoPE (`models/qwen3.py:161-171`). The FlashAttention cache is `[blocks, kv_heads, block, 2*hd]` in bf16.
  - That is exactly what kvt's `mapped_prefix` already returns: a receiver `NativeCache` with RoPE'd K/V (`kvt/maps/bridge.py:94-103`).
- A prototype connector, adapted from the bundled ExampleConnector, is about 1-2 days.

What makes it HARD is everything around the connector:

1. **Two venvs, two processes.** vLLM pins `torch==2.13` and `transformers<5.20`; kvt pins torch 2.9.1 and transformers 5.20.1. vLLM can never be imported in kvt's venv.
   - So A and the map run in kvt, and B runs in vLLM.
   - The mapped KV must cross processes through /dev/shm or CUDA IPC: about 3.4 GB per 24k-token document for Qwen3-8B, and about 12 GB per 32k document for Mistral-128B.
   - Both processes hold GPU memory at once.
   - vLLM prefills that same document natively in 0.83 s, so the transfer is the same order of cost as the prefill it replaces.
2. **Prefix-cache contamination.** Loaded blocks enter vLLM's prefix cache. Without a per-arm `cache_salt`, a mapped prefix silently serves native-arm hits. That is a correctness trap.
3. **Rule 6 (timing).** Timing must measure the evaluated path, so timing arms would mix two engines.
4. **Numerics.** Arms could not be mixed across engines without a logit-parity test (see the parity section).
5. **Multi-GPU.** The 128B model needs the connector to shard by heads across GPUs.

## Why MLA/DSA is harder

vLLM's MLA cache is one 576-wide vector per token: the 512 latent plus the 64-dim RoPE'd k_pe, in the interleaved basis. kvt stores the rope key de-interleaved, so the connector must permute it. GLM-5.3's DSA indexer cache is a separate cache group:

- It holds fp8 values with ue8m0 scales, 132 B per token, and some readers expect a shuffled layout (`deepseek_v2.py:638-734`).
- The connector must quantize kvt's bf16 indexer keys exactly as vLLM's kernel does, and it must implement `SupportsHMA`.
- vLLM's fp8 indexer picks different top-k tokens than kvt's bf16 DSA by design. So GLM results would differ between engines more than GQA results do.

**Model support** (all present in 0.32.0's registry):

| Model | vLLM architecture |
|---|---|
| Qwen3 | `Qwen3ForCausalLM` |
| Ministral-3B, Mistral-Medium-3.5-128B | `Mistral3ForConditionalGeneration` |
| GLM-4.7-Flash | `Glm4MoeLiteForCausalLM` |
| GLM-5.3 | `GlmMoeDsaForCausalLM`, via `deepseek_v32` |
| ERNIE-4.5 | `Ernie4_5ForCausalLM`, `Ernie4_5_MoeForCausalLM` |

## Measured on the same items (Qwen3-8B bf16, greedy, stop ids off, H200)

**Setup**

- Install: vLLM 0.32.0 in `/root/vllm-venv` with torch 2.13.0+cu130. It took about 3 minutes in total: 198 wheels, 3.7 GB, fetched in 31 s with 16-way ranged curl, then `uv --no-index`. This was done before the priority change.
- Same KV budget for both engines: 60 GiB. That is 436,896 tokens in vLLM and 436,864 in kvt (kvt capped through `kv_budget_bytes`).
- Model load: kvt 11.6 s. vLLM 92 s the first time (torch.compile and graph capture), 24-30 s once its cache is warm.
- The clean pair below is the first run of each engine; both started on an empty GPU.
- Noise: later repeats overlapped other agents' GPU jobs and ran 15-35% slower. kvt with a co-tenant: t32 35.6 s and 40.9 s, t128 76.5 s and 84.5 s. Four more vLLM repeats failed to start because co-tenants took the memory.

| Items | vLLM wall | kvt wall | vLLM / kvt e2e tok/s | vLLM / kvt decode tok/s | vLLM / kvt prefill s |
|---|---|---|---|---|---|
| t8: 8 rows, 500-8k prompt, 4096 new | 32.4 s | 33.6 s | 1013 / 976 | 1040 / 1041 | 0.87 / 2.08 |
| t32: 32 rows, 500-8k prompt, 2048 new | 28.1 s | 30.8 s | 2335 / 2131 | 2675 / 2627 | 3.56 / 5.81 |
| t128: 128 rows, 500-8k prompt, 1024 new | 50.5 s | 62.1 s | 2595 / 2111 | 3597 / 3055 | 14.1 / 19.2 |
| Shared prefix: one 24,018-token doc, 20 questions, 1024 new | 23.5-26.5 s with the prefix pre-warmed, 25-33 s cold | 16.3-19.4 s | 773-873 / 1054-1260 | n/a | n/a |

"Decode tok/s" is tokens / (wall − prefill-only wall); "e2e" is tokens / wall.

**What the table says**

- **Decode is level** at t8 and t32. vLLM is 1.18x faster only at 128 wide rows.
- **vLLM prefills 1.4-2.4x faster.** kvt's `fill` gathers the prefix pages and then runs SDPA, while vLLM runs varlen flash attention directly on the paged cache.
- **kvt is 1.3-1.6x faster on the shared-prefix shape**, which is the eval shape (many questions per document). kvt has cascade (shared-prefix) decode kernels; vLLM 0.32 *removed* cascade attention (`--disable-cascade-attn` now has no effect).

**Greedy parity** (20 natural prompts, half thinking, 512 new, stop on `<|im_end|>`)

| Pair | Exact | Median first divergence (tokens) | Mean common-prefix fraction |
|---|---|---|---|
| vLLM vs kvt | 6/20 | 80 | 0.46 |
| vLLM vs HF `generate` | 7/20 | 202 | 0.59 |
| kvt vs HF | 5/20 | 105 | 0.44 |
| vLLM batch vs vLLM one-by-one | 5/20 | 161 | 0.51 |

Cross-engine divergence is at the level of each engine's own batch-composition noise: bf16 near-ties, with outputs diverging after about 100-250 tokens. Engines therefore cannot be mixed token for token. Any mixing would have to be justified statistically, by paired scores, never by identical outputs.

## What kvt could take from vLLM/FlashInfer instead, inside its own engine

kvt already has paged KV, Triton paged decode, cascade shared-prefix decode and CUDA graphs. That is why it matches vLLM on decode. The useful pieces are:

1. **Paged prefill/fill.** FlashInfer `BatchPrefillWithPagedKVCacheWrapper` (or flash-attn varlen with a block table) would attend over the shared prefix pages without the gather plus SDPA. Expected gain: the 1.4-2.4x prefill gap. On t128 that is about 5 s of 62 s (about 8% end to end); it matters more for prefill-heavy choice evals and long-document refills.
2. **Paged MLA decode for GLM.** FlashInfer `BatchMLAPagedAttentionWrapper` (`flashinfer/mla/_batch_mla`). kvt's MLA currently uses fixed-capacity per-slot states with length buckets and copies the prefix into each slot. Paged MLA would bring the GQA benefits to GLM: no buckets, a shared prefix stored once, more rows per GPU. This is likely the biggest win for GLM evals, but it is unmeasured.
3. **FlashInfer `MultiLevelCascadeAttentionWrapper`.** It is an alternative to kvt's own Triton cascade. Only worth it if profiling shows kvt's cascade kernel is the bottleneck, which it currently is not (kvt is the faster engine on that shape).

Install note: `flashinfer-python` 0.7.0 does not pin torch (it is built on tvm-ffi and JIT-compiles, needing ninja and nvcc on PATH). So it can probably go into kvt's own venv, but that is unverified.

## Artifacts on the pod (`/root/vllm-probe/`)

- `items.json`: the shared token ids.
- `vllm_bench.py`, `kvt_bench.py`: the two benchmark drivers.
- `parity.py` → `parity_result.json`.
- `out_*.json`, `log_*.txt`: raw results and logs.
- `gate.sh`: waits until no `kvt perf` run is active and enough GPU memory is free.
- vLLM venv: `/root/vllm-venv` (can be deleted).

No repo files were touched.
