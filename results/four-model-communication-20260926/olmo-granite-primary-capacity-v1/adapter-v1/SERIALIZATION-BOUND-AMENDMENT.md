# Prospective primary-capacity endpoint serialization bound

This additive proof completes the serialization review deferred by the primary-capacity proposal. It changes no scientific choice, resource ceiling, cohort, seed, optimizer, endpoint count, or quality gate. It permits no tensor read, model construction, allocation, trial serialization, endpoint write, or GPU execution. The four disposable feasibility probes write no endpoints. Any later endpoint writer must enforce the conditional contract below before this bound applies.

## Source and metadata evidence

- Primary-capacity `PROPOSAL.md`: 18,700 bytes, SHA-256 `eb3b9cd85842b8c4334ac2163952356b661fac5049d9dac0d407787e7d8a798c`.
- Accepted primary initialization metadata `olmo-granite-selected-layer-comparison-v1/initialization-trace-retry-v1/retrieved-initialization-v1/run-v1/initialization/adapter-initialized-primary-monotone.json`: 5,510 bytes, SHA-256 `30ef2c29b00ebebb0f57f5d26f8b011ea7c87643fb6d1eb73e6fe8de8e39bec6`. Its floating manifest supplies thirteen FP32 names, shapes, counts, and dtypes. Its checkpoint binding is metadata only; the checkpoint was not opened or hashed for this proof.
- Accepted paired-training source `olmo-granite-two-source-gate-v1/paired-training-v1/training_phase.py`: 76,518 bytes, SHA-256 `e830c74c811d2f6bca47c46929385396eb49a3122b6ffa5454d9635526f5ac4c`. Its `save_endpoint` payload has fourteen top-level keys including the five false qualification flags. The future capacity writer retains this finite payload structure, uses the capacity-study schema, and enforces the additional validation below.
- H100 host `192.222.52.111` runtime inspection on 2026-10-05 read only installed Python/C++ source, without importing torch. PyTorch is `2.7.0` and the installed source hashes exactly match the already reviewed GH serialization sources:
  - `/usr/lib/python3/dist-packages/torch/serialization.py`, 84,598 bytes, `8263ad671446bb287b1d343309dfa7dcd4aa12ec37e89498b2522bf840e905e0`;
  - `/usr/lib/python3/dist-packages/torch/_tensor.py`, 72,403 bytes, `e4ee029526fbfe0b91d814722e572d1c8a4d181d4a3643dafaf4f7bf266324b0`;
  - `/usr/lib/python3/dist-packages/torch/utils/serialization/config.py`, 658 bytes, `62aaaf398db79fc47f52a1da340035c712a775e87814b7fb0deaa95b5913d0ed`;
  - `/usr/lib/python3/dist-packages/torch/include/caffe2/serialize/inline_container.h`, 10,350 bytes, `98bc69fea832dc5718ba77e1fd6200adc0e8eabdf0587c538b9ccd6aad356a87`;
  - `/usr/lib/python3/dist-packages/torch/version.py`, 235 bytes, `c9da9c759e1555338715803312c3d5275763fe07c2f6b61eb717208fbe8a61fd`.
- The corresponding previously reviewed source-only proof is `qwen-granite-latent-capacity-v1/adapter-v1/SERIALIZATION-BOUND-AMENDMENT.md`, 10,691 bytes, SHA-256 `93f4baac85f28af06ed57f75ebf5e0c0855a52fa0041d3aac89319846fb810ea`, with independent review `da8641e89da23906f9d2120174410b396171c48add64e1cbc5ae16026dfe9bd5`. The H proof below repeats the necessary bounds for its own inventory; it does not infer tensor contents from the GH study.

## Conditional writer contract

1. Use a plain dictionary with exactly fourteen keys: `schema`, `label`, `arm`, `step`, `dimensions`, `mapping`, `seed`, `objective`, `state_dict`, `quality_certified`, `qualification_allowed`, `route_qualified`, `promotion_allowed`, and `winner_selected`. Freeze all primitive values prospectively: capacity-study schema, arm `control` or `treatment`, label matching that arm and step 2048, step 2048, seed 2026100222, mapping `primary_monotone`, objective `pure_kl`, and all five flags false.
2. `dimensions` is a plain dictionary with exactly the six accepted keys and values: source_layers 32, source_width 8192, target_layers 40, target_width 2048, rank 256, residual_rank 64.
3. `state_dict` is a plain insertion-ordered dictionary. Control has the thirteen accepted named FP32 tensors and `selected[40]` int64, for fourteen independent storages. Treatment adds only `capacity_encoder[40,16384,64]` FP32 and `capacity_decoder[40,64,2048]` FP32, for sixteen independent storages. Freeze and verify the state key order in the writer review.
4. Each value has exact type `torch.Tensor`, resides on CPU, is dense-strided contiguous with offset zero, has the exact shape, stride, dtype and `requires_grad=False`, and has no Python attributes, hooks, subclass state/reducer, sparse or quantized representation, view, alias, shared storage, or metadata extension. Every storage identity must be distinct.
5. All primitive strings are predeclared and at most 4,096 encoded bytes. Integers fit signed 64-bit. There are no arbitrary objects, callables, bytes objects, additional containers, or additional fields. Enforce the primitive and graph-size limits used in the proof below.
6. Pin the inspected PyTorch 2.7.0 new ZIP writer, pickle protocol 2, byte-order record enabled, unchanged CRC configuration, alignment 64, uncompressed records, no skip_data, no custom pickle module, and no modified serialization configuration. Revalidate the installed source identities before endpoint writing.
7. Recompute raw bytes from the validated inventory; check disk admission against the remaining fixed endpoint maxima plus the 30 GiB reserve. Write exclusively, complete all bytes, fsync, verify the exact allowed archive members and limits, and reject publication unless the result is within its arm-specific raw-plus-32-MiB maximum and 1 GiB. Preserve failed evidence without accepting an oversized or nonconforming endpoint.

The existing predecessor writer does not itself establish these stronger checks. Future implementation and independent review are required before any endpoint-writing phase.

## Raw bytes

The accepted thirteen FP32 tensors have 196,382,720 values: 785,530,880 bytes. `selected[40]` int64 adds 320 bytes. Control is therefore **785,531,200 bytes** across fourteen storages.

The encoder adds 41,943,040 FP32 values, or 167,772,160 bytes. The decoder adds 5,242,880 FP32 values, or 20,971,520 bytes. Treatment is therefore **974,274,880 bytes** across sixteen storages. These calculations use shapes and counts only.

## Pickle and archive overhead

The pinned reducer for a plain dense state-less tensor is `_rebuild_tensor_v2`, with storage, offset, shape, stride, requires_grad, and empty hooks. Its persistent storage tuple has fixed type, sequential storage key 0 through 15, fixed CPU location, and storage size. The fourteen-key payload is smaller than the previously bounded nineteen-key graph. Conservatively allow fewer than 256 strings, 256 signed-64-bit integers, 64 Boolean/null primitives, and 4,096 remaining reducer/container/memo/reference nodes. Charge 4,102 bytes per string, 16 per integer, 2 per Boolean/null, and 64 per remaining node:

`256*4102 + 256*16 + 64*2 + 4096*64 = 1,316,480 bytes`.

Reserve **8 MiB for data.pkl**. This replaces the proposal's unproved 1 MiB sub-bound for all metadata bodies; the total reserved overhead remains **32 MiB**, unchanged.

Treatment has exactly 22 records: sixteen storages plus `data.pkl`, `.format_version`, `.storage_alignment`, `byteorder`, `version`, and `.data/serialization_id`. Control has twenty. Charging each of 22 records the ZIP field maxima gives:

`30+65535+65535 + 46+65535+65535+65535 + 24 + 63 = 327,838 bytes`.

This covers local and central headers, name/extra/comment fields, ZIP64 descriptors, and alignment. The 22 records cost 7,212,436 bytes. ZIP64/classic end records plus the maximum archive comment add 65,633 bytes, giving **7,278,069 bytes** of archive administration. Reserve **1 MiB** for the five non-pickle metadata bodies.

Total overhead is at most `8,388,608 + 7,278,069 + 1,048,576 = 16,715,253 bytes`, below the unchanged 33,554,432-byte allowance. All bounds are conditional on the finite payload/reducer contract; they are not an extrapolation from the size of a historical checkpoint.

## Fixed endpoint and disk bounds

- Control: `785,531,200 + 33,554,432 = 819,085,632` bytes maximum.
- Treatment: `974,274,880 + 33,554,432 = 1,007,829,312` bytes maximum, 65,912,512 bytes below 1 GiB.
- Exactly two endpoints together: **1,826,914,944 bytes maximum**.
- Both endpoints plus the unchanged 30 GiB reserve: **34,039,169,664 bytes minimum free before writing the pair**.

No extra endpoint, larger cap, compression fallback, alternate serializer, altered scientific setting, or outcome-dependent retry is permitted. All five qualification flags remain false. This proof establishes only a conditional prospective serialization bound; it establishes no quality, feasibility, training success, speedup, promotion, or route qualification.
