# Separate memory-total observation contracts

The fixed source-capture run is still in progress. Its runtime controls report
101,468,602,368 bytes from PyTorch's device property, while the source-model-loaded
resource row reports 102,625,181,696 bytes from nvidia-smi. The original collector
incorrectly requires these distinct observations to be equal. No cause for the
difference is inferred. The raw metadata evidence is preserved in
device-total-mismatch-evidence-v1.json.

The original collector82b6f464 has not run and remains immutable. An additive
collector may verify the same original run once after successful exit, complete
source-only receipts and strict cleanup. It must preserve the original exact
installation, provenance, schema, lifecycle, tensor, resource and publication
checks except for this one observation contract:

- The frozen PyTorch device-total observation must be a positive integer greater
  than the unchanged44GiB allocator limit. It remains the denominator used when
  installing the allocator fraction.
- The nvidia-smi total must be a positive integer, identical in admission and
  every one of the1,026 resource rows. Each free-memory reading must be between
  zero and that instrument's total. No equality with the PyTorch total is required.

Keep the43GiB owned-process cap,44GiB allocator/peak caps,50GiB admission,
64GiB host/RSS bounds, storage reserve, owner isolation, timeout, strict cleanup,
and all five false qualification flags. Do not change the running source code,
configuration, cases, capture order, outputs or thresholds. Do not repeat capture.

The additive collector must bind its own source hash, the original collector
hash, this amendment and the observed mismatch. It must validate all metadata
before hashing the1,024 newly produced tensors once, hash zero historical
tensors, and transport metadata only. Independent code review precedes its use.
