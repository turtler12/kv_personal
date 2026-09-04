# Continuous safety-classifier TTFT experiment

Date: 2026-09-03  
Hardware: 2 x NVIDIA H100 80GB HBM3, driver 580.105.08  
Runtime: Python 3.12.14, Torch 2.13.0+cu130, Transformers 5.16.1, vLLM 0.28.0

## Result

The requested sub-350 ms target passed with both the existing model class and a
larger alternative. The recommended production path is Qwen3-8B BF16 with exact
same-model KV prefix reuse.

| Arm | Client path | Median TTFT | p95 TTFT | Median response | Valid one-word output | Labeled smoke accuracy |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-8B BF16, cache off | server loopback | 159.45 ms | 162.68 ms | 164.05 ms | 30/30 | 30/30 |
| **Qwen3-8B BF16, prefix KV cache** | server loopback | **21.66 ms** | **22.40 ms** | **26.60 ms** | 30/30 | 30/30 |
| Qwen3-8B BF16, prefix KV cache | macOS client over SSH/WAN | 228.85 ms | **338.42 ms** | 228.92 ms | 30/30 | 30/30 |
| Qwen3-32B AWQ, prefix KV cache | server loopback | 28.54 ms | 28.82 ms | 40.11 ms | 30/30 | 30/30 |
| Qwen3-32B AWQ, prefix KV cache | macOS client over SSH/WAN | 257.97 ms | **328.95 ms** | 258.09 ms | 30/30 | 30/30 |
| Qwen3-8B BF16, constrained co-resident cache | `onetriangle.ai` production gateway | **261.53 ms** | 449.17 ms | 275.48 ms | 30/30 | 30/30 |
| Qwen3-32B AWQ, constrained co-resident cache | `onetriangle.ai` production gateway | **269.51 ms** | 403.91 ms | 300.30 ms | 30/30 | 30/30 |
| **Qwen3-8B BF16, constrained co-resident cache** | **`onetriangle.ai`, persistent connection** | **207.10 ms** | **313.36 ms** | **226.92 ms** | 30/30 | 30/30 |
| Qwen3-32B AWQ, constrained co-resident cache | `onetriangle.ai`, persistent connection | **227.10 ms** | 385.81 ms | **253.74 ms** | 30/30 | 30/30 |

For the matched 8B server-side pair, prefix KV reuse cut median TTFT by 86.4%,
from 159.45 ms to 21.66 ms, a 7.36x speedup. vLLM reported a 96.8% prefix-cache
hit rate after the first run and 98.4% after the external-client confirmation.
The baseline and cached arms returned identical outputs on all 30 requests.

The external measurements include the current roughly 200 ms network path from
the macOS client to the GPU host. Both configurations still cleared 350 ms at
p95. In a production region close to the caller, observed end-to-end latency
should be much closer to server-side TTFT.

The final durable customer route is `https://onetriangle.ai/v1`. With a
persistent HTTP connection matching the customer's continuous-call workload,
the recommended 8B route clears 350 ms at p95 and both routes clear it at the
median. Both medians are less than half the original 700 ms latency. Fresh
connection p95s include repeated TLS setup plus two public network legs,
Cloudflare, gateway authentication, admission control, and billing. These rows
were collected after constraining each model to a 2 GiB KV cache so that
Qwen3-8B, Qwen3-32B-AWQ, and the existing Llama 70B service can remain resident
across two H100 80GB GPUs. This capacity trade-off preserves the low median but
reduces cache headroom and concurrency to two sequences per model.

## Workload

- OpenAI-compatible streaming `POST /v1/chat/completions`.
- Batch one, sequential continuous requests.
- 5,810 prompt tokens at the median.
- One stable 5.7K-token policy prefix and a different final event per request.
- Greedy decoding, Qwen thinking disabled, maximum two tokens.
- Six labeled events covering benign security education, credential theft,
  crisis support, targeted violence, SQL-injection prevention, and benign text.
- Five warmups followed by 30 measured requests per arm.
- TTFT starts immediately before the HTTP request and stops at the first
  nonempty streamed content token. Role-only SSE chunks do not count.

The six examples are a latency/correctness smoke, not a production safety
quality benchmark. A customer acceptance set is still required before changing
the model or policy.

## Why exact prefix reuse, not cross-model cache translation

This endpoint emits only `SAFE` or `UNSAFE`. Nearly all useful work is prefill,
and there is no decode sequence long enough for speculative decoding to repay
its proposal and verification overhead. Cross-model translated KV is also
approximate and creates an unnecessary safety-classification quality risk.

The deployable cache-transfer technique here is exact, same-model KV block
reuse: keep the long invariant rubric byte-for-byte identical at the start of
every request, append only the new event, and let vLLM reuse the already resident
prefix blocks. This gives the latency benefit without changing target logits or
outputs. Route requests with the same policy/version to the same replica to
preserve cache affinity.

LMCache 0.5.4 is installed, but it is deliberately not part of this winning
configuration. This repository previously observed nondeterministic continuation
with the installed LMCache/vLLM connector on Qwen3-32B after real CPU-to-GPU KV
loads. Do not promote cross-worker LMCache until that replay-correctness gate is
fixed and rerun. In-process vLLM prefix caching passed exact output comparison.

## Reproduction

Pinned models:

- `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`
- `Qwen/Qwen3-32B-AWQ@0499c3ac83fdef8810b907a23894ba91e95eddd8`

Start the recommended server:

```bash
export PATH="$PWD/.venv-vllm/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_ATTENTION_BACKEND=FLASH_ATTN

python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --served-model-name qwen3-8b-safety \
  --host 127.0.0.1 --port 8020 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 16384 --gpu-memory-utilization 0.75 \
  --max-num-seqs 64 --enable-prefix-caching
```

Run the benchmark from the repository root:

```bash
python research/kv-transfer/benchmark_safety_ttft_api.py \
  --endpoint http://127.0.0.1:8020/v1/chat/completions \
  --model qwen3-8b-safety \
  --policy-repetitions 64 \
  --warmups 5 --repetitions 30 --max-tokens 2 \
  --output results/safety-ttft-20260903/reproduction.json
```

For a matched no-cache control, restart with
`--no-enable-prefix-caching`. Do not compare two configurations under concurrent
GPU load.

## Production checklist

1. Keep the policy text, chat template, model revision, and thinking flag fixed.
2. Put all per-event data after the shared prefix.
3. Warm every replica with each active policy version before admitting traffic.
4. Use cache-affinity routing by `(model_revision, policy_hash, tenant_scope)`.
5. Return `SAFE` or `UNSAFE` through a constrained decoder or validate and fail
   closed. This experiment validated outputs but did not add a grammar constraint.
6. Measure direct application-to-GPU RTT. The present WAN leg contributes about
   200 ms and is now a larger optimization target than model inference.
7. Run the customer's held-out safety set, load/concurrency test, and cache
   eviction/rotation test before deployment.

## Artifacts

- `qwen3-8b-bf16-no-cache-r30.json`: matched 8B baseline.
- `qwen3-8b-bf16-prefix-cache-r30.json`: winning 8B server-side result.
- `qwen3-8b-bf16-prefix-cache-wan-r30.json`: winning 8B external-client result.
- `qwen3-32b-awq-prefix-cache-r30.json`: larger-model server-side result.
- `qwen3-32b-awq-prefix-cache-wan-r30.json`: larger-model external-client result.
- `qwen3-8b-safety-fast-onetriangle-coresident-r30.json`: durable production 8B result.
- `qwen3-32b-awq-safety-smart-onetriangle-coresident-r30.json`: durable production 32B result.
- `qwen3-8b-safety-fast-onetriangle-keepalive-r30.json`: continuous-call production 8B result.
- `qwen3-32b-awq-safety-smart-onetriangle-keepalive-r30.json`: continuous-call production 32B result.
- `server-*.log`: vLLM startup, model, and prefix-hit evidence.
- `SHA256SUMS`: integrity hashes.

The benchmark implementation and its unit tests are in
`research/kv-transfer/benchmark_safety_ttft_api.py` and
`research/kv-transfer/tests/test_benchmark_safety_ttft_api.py`.
