# Prospective runtime and serialization amendment

This amendment fixes implementation bounds for the single predeclared cache-supervision contrast. It changes no cohort, case order, adapter, initializer, optimizer, objective, resource ceiling, decision gate, or claim boundary. It does not authorize payload construction, training, evaluation, checkpoint access, or GPU execution. Those phases still require independently approved code, payload, readiness, and accepted prerequisites.

## Runtime evidence and fixed bounds

The closest accepted execution is the latent-capacity paired training phase, bound by final `training-independent-acceptance-v1.json` SHA-256 `b5e9076e13bca840eeb751b95628dc0845dd353da7e76008f7ec2b1d1f9713e0`: two sequential arms, 960 updates per arm, fresh AdamW per arm, and the same Qwen-to-Granite base adapter and source-only training graph. Its conditional metadata review records the lifecycle elapsed as **1,939.9333766 seconds**, while the final acceptance closes the physical, PID, lock, resource, endpoint-hash, and strict-cleanup evidence. The proposed phase also executes exactly two arms and 1,920 total updates; only the treatment loss adds the already reviewed `0.02 × normalized_prefix_cache_mse` term. The fixed training limits are therefore **3,600 seconds outer** and **3,480 seconds inner**, leaving 1,540.0666234 seconds above the observed comparable lifecycle inside the inner limit and 120 seconds between inner and outer supervision.

The accepted cache-supervision feasibility phase completed two probes, four forward/backward passes, and two disposable updates in **113.3683543 seconds**. The older latent-capacity four-probe phase completed in **218.224834 seconds**. These observations support that the new objective arithmetic does not require a broader runtime class; they are evidence, not a guarantee.

The accepted latent-capacity DEV64 evaluation produced 128 candidate rows in **287.542 seconds**. The future cache-supervision evaluation has the same fixed 64-case, two-candidate, 128-row shape. Its prospective limits are **1,800 seconds outer** and **1,680 seconds inner**. This is a fixed implementation allowance, not latency evidence and not a quality claim.

Any timeout stops the phase. There is no automatic retry, timeout increase, case reduction, or changed objective.

## Endpoint serialization bound

Both arms use the unchanged base `PositionAwareAdapter`. Each final endpoint contains the same exact fourteen-storage state inventory:

- thirteen accepted floating state tensors totaling 69,570,560 FP32 values, or 278,282,240 bytes;
- `selected[40]` int64, or 320 bytes.

The raw endpoint state is therefore **278,282,560 bytes**. The independently approved PyTorch 2.7 proof bounds protocol-2 pickle plus new-ZIP administration and metadata within a conservative 32 MiB allowance when the writer enforces the exact primitive graph, fourteen distinct plain CPU-contiguous storages, fixed serializer configuration, and reviewed source identities. The fixed maximum for each endpoint is:

`278,282,560 + 33,554,432 = 311,836,992 bytes`.

The pair maximum is **623,673,984 bytes**. With the unchanged 30 GiB reserve, free space before writing the pair must be at least **32,835,928,704 bytes**. The independent 1 GiB per-endpoint ceiling remains in force. The writer must validate the exact fourteen-storage inventory, PyTorch 2.7 source hashes, protocol 2, new ZIP format, 64-byte storage alignment, byte-order record, ordinary CRC behavior, no `skip_data`, exclusive creation, fsync, and post-write size before publication. Any extra storage, alias, tensor subclass, payload field, serializer setting, or size excess stops the phase.

The pinned serializer sources are:

- `torch/serialization.py`: `8263ad671446bb287b1d343309dfa7dcd4aa12ec37e89498b2522bf840e905e0`;
- `torch/_tensor.py`: `e4ee029526fbfe0b91d814722e572d1c8a4d181d4a3643dafaf4f7bf266324b0`;
- `torch/utils/serialization/config.py`: `62aaaf398db79fc47f52a1da340035c712a775e87814b7fb0deaa95b5913d0ed`;
- `caffe2/serialize/inline_container.h`: `98bc69fea832dc5718ba77e1fd6200adc0e8eabdf0587c538b9ccd6aad356a87`.

No tensor was read, hashed, copied, loaded, allocated, or serialized to prepare this amendment.

## Unchanged resource and scientific contract

The GH200 limits remain 50 GiB minimum free GPU memory, 44 GiB allocator limit, 43 GiB process ceiling, 64 GiB minimum host availability, 64 GiB RSS ceiling, and 30 GiB disk reserve. The phase remains one fixed pure-KL control followed by one fixed KL-plus-0.02-cache-MSE treatment, 960 updates each, identical accepted starting checkpoint, fixed TRAIN960 order, fresh optimizer per arm, strict cleanup, and exactly two final endpoints. No result is certified, selected, promoted, or qualified by this amendment.
