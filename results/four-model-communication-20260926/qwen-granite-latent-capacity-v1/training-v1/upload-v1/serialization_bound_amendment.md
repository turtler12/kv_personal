# Prospective endpoint serialization-bound amendment

This additive amendment supplies the serialization proof deferred by `ARITHMETIC-AMENDMENT.md`. It changes no architecture, rank, initializer, mapping, cohort, case order, optimizer, objective, resource ceiling, decision gate, or claim boundary. It authorizes no endpoint write, training run, model construction, tensor allocation, checkpoint read, or trial serialization. A later endpoint-writing producer may rely on this bound only after independently reviewed code enforces every writer invariant below.

## Bound evidence

The proof binds only source and metadata:

- `ARITHMETIC-AMENDMENT.md`: 5,223 bytes, SHA-256 `d63c9b8f05073d19f0e74002ecff2b215f86f9eeff3c12e63f6335946e912150`.
- accepted matched-fresh `training_phase.py`: 57,879 bytes, SHA-256 `c17f32dd3eb413bf8df84c3f06c8a0e72bd2e55c49bd9572d4f558d024a09c98`. Its `save_endpoint` function constructs the checkpoint payload and calls default `torch.save` on an exclusively created file.
- accepted `fresh_coverage_endpoint_02496` metadata, `adapter-endpoint-02496.json`: 5,345 bytes, SHA-256 `0ffda2680101e8287bb5101194a1d0b470191a7c933def13e52766c6c8db6010`. Its floating manifest fixes the thirteen baseline FP32 tensor names, shapes, dtypes, and counts without reading tensor values. Its accepted checkpoint binding records 278,287,737 serialized bytes.
- installed GH PyTorch version `2.7.0`.
- installed `/usr/lib/python3/dist-packages/torch/serialization.py`: SHA-256 `8263ad671446bb287b1d343309dfa7dcd4aa12ec37e89498b2522bf840e905e0`. `DEFAULT_PROTOCOL = 2`; `_save` uses sequential storage keys and writes `data.pkl`, `.format_version`, `.storage_alignment`, `byteorder`, and one `data/N` record per storage.
- installed `/usr/lib/python3/dist-packages/torch/_tensor.py`: SHA-256 `e4ee029526fbfe0b91d814722e572d1c8a4d181d4a3643dafaf4f7bf266324b0`. A plain state-less dense tensor uses the fixed `_rebuild_tensor_v2` reducer with `(storage, storage_offset, size, stride, requires_grad, empty_hooks)`.
- installed `/usr/lib/python3/dist-packages/torch/utils/serialization/config.py`: SHA-256 `62aaaf398db79fc47f52a1da340035c712a775e87814b7fb0deaa95b5913d0ed`. The save storage alignment is 64 bytes.
- installed `/usr/lib/python3/dist-packages/torch/include/caffe2/serialize/inline_container.h`: SHA-256 `98bc69fea832dc5718ba77e1fd6200adc0e8eabdf0587c538b9ccd6aad356a87`. The inline container supplies the archive `version` and `.data/serialization_id` records.

No checkpoint tensor was opened, copied, hashed, loaded, allocated, or serialized to derive this proof.

## Prospective writer contract

The proof is conditional on a later writer rejecting any payload that violates these requirements before `torch.save`:

1. The payload is a plain dictionary with exactly nineteen top-level keys: `schema`, `label`, `step`, `prior_updates`, `added_updates`, `cumulative_updates`, `optimizer_steps`, `fresh_optimizer`, `optimizer_state_resumed`, `dimensions`, `mapping`, `seed`, `objective`, `state_dict`, and the five frozen false qualification flags. Every non-state value is the predeclared primitive value.
2. `dimensions` is a plain dictionary with exactly `source_layers`, `source_width`, `target_layers`, `target_width`, `rank`, and `residual_rank`, all predeclared signed-64-bit integers.
3. `state_dict` is a plain insertion-ordered dictionary. The control has exactly the accepted fourteen storages: thirteen named FP32 tensors plus `selected[40]` int64. The treatment has exactly those fourteen plus `capacity_encoder[40,4096,64]` FP32 and `capacity_decoder[40,64,2048]` FP32, for sixteen storages total.
4. Every state value has exact type `torch.Tensor`, is a state-less CPU dense-strided contiguous tensor with storage offset zero, the exact predeclared shape, stride, dtype, and `requires_grad=False`, and has no Python attributes, hooks, subclass reducer, sparse or quantized representation, view, alias, shared storage, or tensor metadata extension. All sixteen treatment storage identities are distinct.
5. All primitive strings are the exact predeclared strings and are at most 4,096 encoded bytes. All integers fit signed 64-bit. No bytes object, user object, callable, arbitrary collection, or extra primitive is permitted in the payload.
6. The writer is the pinned PyTorch 2.7.0 new ZIP writer with pickle protocol 2, byte-order record enabled, CRC behavior unchanged, storage alignment exactly 64, no compression or `skip_data`, and no custom pickle module or serialization configuration.
7. Before publication, the writer recomputes the raw byte count from the validated dtype and shape inventory, writes exclusively, fsyncs, and rejects the file unless its size is at most the arm-specific `raw + 32 MiB` bound and at most 1 GiB. A rejected file is never published.

These checks are part of the proof. The source-only arithmetic does not cover arbitrary tensor subclasses, Python tensor state, storage aliases, additional payload fields, changed pickle protocols, compression, changed alignment, custom serialization code, or another PyTorch build.

## Raw storage inventory

The accepted baseline floating manifest contains 69,570,560 FP32 values, or 278,282,240 bytes. The fixed `selected[40]` int64 storage contributes 320 bytes. The baseline raw state is therefore **278,282,560 bytes across fourteen storages**.

The treatment adds only:

- `capacity_encoder[40,4096,64]`: 10,485,760 FP32 values, 41,943,040 bytes;
- `capacity_decoder[40,64,2048]`: 5,242,880 FP32 values, 20,971,520 bytes.

The treatment raw state is therefore **341,197,120 bytes across sixteen storages**. The arithmetic contains no tensor values and requires no tensor materialization.

## Protocol-2 pickle bound

Under the writer contract, every tensor follows one fixed reducer. Each tensor contributes one rebuild global and a six-field argument tuple: one fixed five-field persistent-storage tuple, one storage offset, one shape tuple of at most three integers, one stride tuple of at most three integers, one Boolean, and one empty hooks dictionary. Storage keys are the sequential decimal strings `0` through `15`; locations are fixed to `cpu`; storage classes and rebuild globals are fixed by the two allowed dtypes.

The complete treatment pickle graph is bounded conservatively by:

- fewer than 256 encoded strings, including all nineteen payload keys, fixed string values, six dimension keys, sixteen state names, reducer globals, storage tags, sequential keys, and locations;
- fewer than 256 signed-64-bit integers, including payload integers, dimensions, storage sizes and offsets, shapes, and strides;
- fewer than 64 Boolean or null primitives;
- fewer than 4,096 remaining reducer, tuple, dictionary, memo, reference, and container nodes.

For protocol 2, charge every string the full permitted 4,096 bytes plus six opcode/length bytes, every integer sixteen bytes, every Boolean or null two bytes, and every remaining node sixty-four bytes. This deliberately overcounts memoized strings, globals, short integers, and container opcodes:

```text
256 × 4,102 + 256 × 16 + 64 × 2 + 4,096 × 64
= 1,316,480 bytes
< 2 MiB
```

Even replacing that calculated sub-2-MiB result with a fourfold safety allowance yields the declared **8 MiB maximum for `data.pkl`**. The same bound covers the smaller fourteen-storage control graph. The prospective validator must enforce the node and primitive limits above; otherwise this pickle bound does not apply.

## ZIP and ZIP64 administrative bound

The treatment archive contains exactly sixteen storage records plus six metadata records: `data.pkl`, `.format_version`, `.storage_alignment`, `byteorder`, `version`, and `.data/serialization_id`. It therefore contains exactly **22 records**. The control contains twenty records and is covered by the treatment bound.

Use ZIP field maxima rather than the much shorter actual record names. For each of 22 records, charge:

```text
local header:       30 + filename 65,535 + extra 65,535
central header:     46 + filename 65,535 + extra 65,535 + comment 65,535
ZIP64 descriptor:   24
alignment padding:  63
per-record total:   327,838 bytes
22 records:         7,212,436 bytes
```

At archive level, charge one ZIP64 end-of-central-directory record (56 bytes), one ZIP64 locator (20), one classic end-of-central-directory record (22), and the maximum archive comment (65,535), for another 65,633 bytes. The total administrative bound is therefore **7,278,069 bytes**.

Reserve an additional **1 MiB** for the five non-pickle metadata record bodies. Their pinned implementations write only fixed version, alignment, byte-order, archive-version, and serialization-identifier values, so this allowance is deliberately much larger than their permitted contents.

The complete non-storage bound is:

```text
data.pkl                         8,388,608
ZIP/ZIP64 administration         7,278,069
other metadata record bodies     1,048,576
total                           16,715,253 bytes
```

This is 16,839,179 bytes below the declared 32 MiB allowance. Thus the 32 MiB allowance is a mathematical upper bound under the prospective writer contract, rather than an extrapolation from the accepted endpoint's observed size.

## Fixed endpoint and disk bounds

Retaining the simpler 32 MiB allowance gives:

- control endpoint: `278,282,560 + 33,554,432 = 311,836,992` bytes maximum;
- treatment endpoint: `341,197,120 + 33,554,432 = 374,751,552` bytes maximum;
- both endpoints together: **686,588,544 bytes maximum**;
- both endpoints plus the unchanged 30 GiB post-write reserve: **32,898,843,264 bytes minimum free before writing the pair**.

The endpoint file count is fixed at two. The arm-specific serialized maxima above, the pair maximum, the 30 GiB reserve, and the existing independent 1 GiB per-endpoint ceiling are immutable. There is no cap increase, alternate serializer, extra endpoint, compression fallback, or retry with a changed payload.

## Scope and stop rule

This amendment supplies only a prospective serialization bound. It does not authorize implementation, payload construction, training, GPU execution, checkpoint inspection, or endpoint publication. Metadata-only feasibility remains independent of this endpoint-writing contract. Before any endpoint-writing phase is accepted, independent review must verify the exact writer invariants, installed-source identities, raw inventory, pre-write disk calculation, exclusive write, fsync, post-write size checks, and failure cleanup. Any extra storage, payload field, reducer path, archive record, serializer setting, or source mismatch stops the study; no scientific or resource gate is weakened.
