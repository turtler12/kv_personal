# Tokenization and alignment preparation timing

Measured on the existing benchmark host, Intel Xeon Platinum 8480+, with the
patched alignment code and pinned Llama 3.1 8B / Qwen 2.5 72B tokenizers.
All 90 public benchmark prefixes were measured three times in shuffled order:
270 fresh preparations plus 270 immediate metadata-cache hits. Tokenizers were
already loaded, and three warmup cases preceded measurement. No language-model
weights were loaded and no GPU inference was run.

## Fresh preparation

Times below are medians of per-case medians, using three repeats per case.
Lengths refer to Qwen document-prefix tokens, including the rendered prompt.

- **2K–4K:** 30.44 ms total, 21 cases, actual lengths 2,080–4,024.
  Source tokenization 6.21 ms; target tokenization 7.03 ms; alignment 14.90 ms.
- **4K–8K:** 53.62 ms total, 36 cases, actual lengths 4,371–8,043.
  Source tokenization 12.00 ms; target tokenization 13.67 ms; alignment 27.48 ms.
- **8K–16K:** 135.33 ms total, seven cases, actual lengths 10,012–15,781.
  Source tokenization 26.54 ms; target tokenization 28.80 ms; alignment 65.99 ms.
- **16K–32K:** 281.93 ms total, 25 cases, actual lengths 16,747–30,390.
  Source tokenization 45.22 ms; target tokenization 49.52 ms; alignment 183.89 ms.
- One additional 1,880-token case took 16.98 ms median; insufficient coverage
  for a general up-to-2K estimate.

Component medians need not sum to the total median. Each individual observation
reconciles components plus remaining bookkeeping exactly. Total preparation
includes prefix hashing, source/target token IDs and offsets, Python offset
packing, sparse-plan construction/validation, worker scheduling and cache copies.
Alignment time includes sparse tensors and degree-bucket metadata construction;
it excludes applying the plan to GPU KV vectors.

Across per-case medians, p95 totals were 98.34, 130.06, 204.19 and 336.31 ms for
the four respective length groups. These are percentiles across these documents,
not production request-tail latency estimates.

## Cached metadata

Reusing the exact same prefix took median 0.58, 0.83, 1.15 and 1.89 ms in the
four respective length groups. This still hashes the prefix and copies cached
metadata. It does not measure reuse of neural-model KV caches or GPU computation.

## Timing interpretation

The real `PrefixPreprocessor.prefill(overlap=True)` ran with a no-op source
callback. Source tokenization therefore precedes the target-tokenization and
alignment worker, with no source GPU work to hide preparation time.
In real inference, target tokenization and alignment can overlap Llama prefill,
so the total CPU preparation time is **not** necessarily added in full to TTFT.
This experiment did not measure the exposed delay under concurrent GPU inference.

No thread settings were changed: PyTorch reported 52 intra-op and 52 inter-op
threads; CPU affinity allowed 104 logical CPUs. Host load was low. Hardware,
corpus, token lengths and thread settings affect these measurements.

Raw observations: `observations.jsonl`. Summary: `report.json`. Provenance and
settings: `run.json`. `audit.json` verifies exact case/repeat coverage, source
hashes, nonnegative finite timings, component reconciliation, and independently
recomputed medians and p95. All 90 cases completed without alignment errors.
The original GPU benchmark and its frozen runtime remain unchanged.
