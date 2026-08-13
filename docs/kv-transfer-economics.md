# KV-transfer economics calculator

This calculator reproduces the marginal cost comparison for switching an existing
Qwen3-14B session to Qwen3-32B. It treats the source prefill as sunk, assumes both
models are already loaded, and excludes output decoding.

Run the 100K planning estimate from the repository root:

```bash
export PYTHONPATH="$PWD/research${PYTHONPATH:+:$PYTHONPATH}"
uv run --project research/kv-transfer --locked \
  python -m router.research.kv_transfer_economics \
  --tokens 100000 \
  --gpu-count 8 \
  --gpu-hourly-usd 4
```

Use `--json` for the complete machine-readable report, including cache sizes,
cold mapper loading, one-time fitting, amortization, break-even, and cross-host
network sensitivity.

## Evidence boundary

The latency anchors are Table 5 of Heo et al., [*Cross-Model KV Cache Transfer in
LLM Families*](https://arxiv.org/html/2608.03893):

| Tokens | Mapper | Target re-prefill |
|---:|---:|---:|
| 64 | 14.0 ms | 61.7 ms |
| 8,192 | 67.8 ms | 1,154.8 ms |
| 32,768 | 277.6 ms | 6,975.3 ms |

At a measured token count, the calculator reports the exact paper anchor with
`status=measured_latency_anchor`. Counts between anchors are labeled
`status=planning_interpolation`, while counts outside the measured range are labeled
`status=planning_extrapolation`. For 100K, conventional prefill is bounded by a
power-law projection from the 8K and 32K anchors and a quadratic projection through
all three anchors. Mapping is bounded by a least-squares linear projection and
proportional scaling from 32K.

These bounds are planning tools, not substitute benchmarks. Vanilla Qwen3-14B and
Qwen3-32B advertise 40,960 native positions, so a real 100K test requires an
extended-context deployment. The retained TrustRouter H100 result for the smaller
Qwen3-0.6B to 1.7B pair also failed the project quality gate at 61% next-token
agreement versus the required 80%. Do not label the 100K estimate as measured until
the intended model pair passes the real quality and latency workflow.

## Dollar interpretation

The cost equation is:

```text
cost_usd = seconds * gpu_count * gpu_hourly_usd / 3600
```

This is marginal GPU-time economics. If an already-reserved node would otherwise
sit idle, the immediate cloud invoice may not change. If the target model must be
loaded, add that common cost to both paths. If source and target caches reside on
different hosts, use `--network-gbps` and `--network-usd-per-gb` to include transfer
latency, GPU waiting, and network charges.
