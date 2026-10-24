# Qwen2.5 3B to 72B transfer-page performance campaign

This harness records one durable JSONL row per repetition and produces a paper-ready summary for:

* native Qwen2.5 3B
* native Qwen2.5 7B
* mapped Qwen2.5 3B to 72B transfer
* native Qwen2.5 72B

The default sweep is 2K, 8K, 16K, 32K, 64K, and 128K tokens. A backend may mark a model/context pair infeasible, for example because of checkpoint context limits or available GPU memory. Such decisions are preserved as explicit skip rows rather than silently omitted.

## Measurements

Every repetition stores synchronized, non-overlapping phase values supplied by the backend:

* source prefill, for transfer
* mapping plus device transfer
* target boundary/first-token
* total latency through the requested decode
* decode token count and decode time, converted to tokens/second
* peak allocated GPU memory after resetting peak statistics with resident weights loaded

The summary reports p50, p95, p99, mean, minimum, and maximum. `cold_e2e_ttft_ms` includes source prefill, mapping, and target boundary. `sunk_source_ttft_ms` excludes source prefill. Native arms use their native first-token latency for both definitions.

## Backend contract

The default adapter deliberately reuses the resource-factory loader in `campaign/q25-full-benchmark/kvt_factory.py`. Set `--resource-factory module:function`. The function receives `arms`, `sweep_path`, and `provenance`, as in the full benchmark, and returns its usual resources plus a `performance_backend` object:

```python
class PerformanceBackend:
    def metadata(self) -> dict: ...
    def feasibility(self, arm, context_length, config) -> tuple[bool, str | None]: ...
    def prepare(self, arm, context_length, config) -> None: ...
    def measure(self, arm, context_length, config) -> dict: ...
    def close(self) -> None: ...
```

`measure` must synchronize relevant CUDA devices around phases and return `total_latency_ms`, `target_first_token_ms`, `decode_tokens`, `decode_ms`, and `peak_gpu_memory_bytes`. Transfer additionally returns `source_prefill_ms` and `mapping_ms`. Model loading, mapper loading, real-token construction, cache mapping, and CUDA synchronization remain in the deployment resource module where the exact hardware topology is known.

## Usage

```bash
python campaign/q25-transfer-page/cli.py run \
  --resource-factory my_q25_resources:create \
  --sweep sweeps/1018_g2n8_3b.json \
  --output results/q25-transfer-page.jsonl \
  --repetitions 30 --warmups 5 --decode-tokens 32
```

Rerun the identical command to resume. Changing the backend metadata, selected arms, contexts, or run configuration requires new output/manifest paths. Summarize an existing JSONL independently with:

```bash
python campaign/q25-transfer-page/cli.py summarize \
  --input results/q25-transfer-page.jsonl \
  --output results/q25-transfer-page.summary.json
```

Do a small validation before an expensive campaign by using a fake backend or selecting one short context and the desired arms. This repository's unit tests never load models or touch CUDA.
