# Llama 3.1 8B → Qwen2.5 72B: results so far

The latest independently validated development run improves 8K recall to
**92.2% (59/64)** but still misses the quality and counterfactual-control targets.
The final test remains unused.

- Sparse accuracy at 1K/2K/4K/8K: **63/63/61/59 of 64**; native: **63/63/64/64**.
- At 8K: **517.72 ms** versus native **2180.17 ms**, or **76.25% paired time saved**.
- Dense and sparse generated answers agree throughout; four of 79 gates still fail.

![Quality versus context length](development-length-adaptation-v1-quality.png)

![Time versus context length](development-length-adaptation-v1-latency.png)

[Detailed results and raw evidence](DEVELOPMENT-length-adaptation-v1-RESULTS.md),
[quality PDF](development-length-adaptation-v1-quality.pdf),
[latency PDF](development-length-adaptation-v1-latency.pdf), and
[previous V13 results](DEVELOPMENT-v13-RESULTS.md).

These are synthetic recall development results, not general-language results.
Timing includes fresh source prefill and cold metadata and ends at the first
answer logit; it excludes full decoding. Native uses three H100s and transfer
uses four. Quality and timing use the same selected checkpoint, adaptation update 64.
The detailed report discloses shared facts, adaptive evaluation, shared-host timing,
the EOS-recording limitation and the preserved audit repair.

The lower-learning-rate experiment has completed training. Its evaluation is
running after a metadata-check repair; the training schedule and scientific
evaluation remain unchanged. See [the plan](dev-next-iteration-analysis-v8.md)
and [live continuation record](CONTINUATION.md) for launch status.
