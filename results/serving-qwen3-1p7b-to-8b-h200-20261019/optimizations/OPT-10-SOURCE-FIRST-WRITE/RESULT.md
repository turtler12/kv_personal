# OPT-10 result: reject source-first-write integration

## Decision

**Reject for integration.** Keep the candidate probe-only and default-off.

All adoption and exactness gates passed at both 32 and 13,350 source tokens, but
the acceptance workload's 13,350-token end-to-end wall-clock p50 regressed from
**1299.223 ms** to **1303.556 ms**. That is a **0.99668x speedup** (about a
**0.33% regression**), so the optimization does not satisfy the integration
criterion.

The isolated long source-prefill measurement did improve from **180.588 ms** to
**177.436 ms**, a **1.01777x speedup** (about **1.78%**). At 32 tokens, the
end-to-end p50 improved only from **939.581 ms** to **937.083 ms**, a
**1.00267x speedup** (about **0.27%**). These gains are too small to outweigh the
measured long-context end-to-end regression.

## Exactness and safety

For both tested source lengths, every recorded gate is true:

- each of the 28 source cache layers adopted its first K/V write exactly once;
- adopted cache pointers remained the original pointers;
- source K/V caches and last logits were bitwise equal;
- source top-1 tokens matched;
- all 36 mapped target-cache layers were bitwise equal;
- target-boundary K/V caches and logits were bitwise equal;
- target-boundary top-1 tokens matched;
- the next 32 greedy target tokens matched exactly.

The probe guard was corrected for the actual Qwen cache layout. It accepts HND
views when the last, head-dimension stride is one instead of requiring the whole
tensor to be contiguous. Other safety checks remain fail-closed, and no runtime
service files were changed.

## Timing summary

All values below are direct synchronized wall-clock p50 measurements on the
frozen NVIDIA H200 environment.

| Source tokens | Measurement | Baseline (ms) | Candidate (ms) | Speedup | Outcome |
|---:|---|---:|---:|---:|---|
| 32 | source prefill | 19.319 | 18.471 | 1.04591x | improved |
| 32 | end to end | 939.581 | 937.083 | 1.00267x | ~0.27% improved |
| 13,350 | source prefill | 180.588 | 177.436 | 1.01777x | 1.78% improved |
| 13,350 | end to end | 1299.223 | 1303.556 | 0.99668x | regressed, reject |

Long-context results contain three timed repetitions. Short-context results
contain ten timed repetitions. Each timing group used one warmup.

## Environment and evidence

- Device: NVIDIA H200, compute capability 9.0
- PyTorch: 2.8.0+cu128
- CUDA: 12.8
- Transformers: 4.57.3
- Mapper: `/opt/kvt-artifacts/G2n8sup1k.safetensors`
- Mapper digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Raw result: `raw/opt10-source-first-write.json`
- Reproduction probe: `raw/opt10_source_first_write_probe.py`
