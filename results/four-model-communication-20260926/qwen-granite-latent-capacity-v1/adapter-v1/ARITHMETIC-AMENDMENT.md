# Latent-capacity arithmetic amendment

This additive amendment corrects parameter and checkpoint-size arithmetic in the frozen `qwen-granite-latent-capacity-v1` proposal. It changes no architecture, initializer, rank, mapping, cohort, case order, optimizer, objective, control, resource ceiling, decision gate, or claim boundary. It is based only on reviewed source and accepted endpoint metadata; no checkpoint tensor was opened, copied, hashed, or loaded.

## Bound evidence

The amendment binds these immutable inputs:

- `qwen-granite-latent-capacity-v1/PROPOSAL.md`: 15,984 bytes, SHA-256 `ae6f8369c08fc357b8ef2da19bf04709b1e6b69cef510d0efdf16633e3e72ec2`.
- accepted `mesh_rendering.py`: 34,984 bytes, SHA-256 `267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded`. It fixes `POSITION_FEATURE_WIDTH = 8`.
- accepted `mesh_adapter.py`: 13,518 bytes, SHA-256 `9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840`. It defines the two geometry-FiLM weights as `[target_layers, POSITION_FEATURE_WIDTH, rank]`, the two FiLM biases as `[target_layers, 1, rank]`, and the persistent `selected` buffer as one int64 index per target layer.
- accepted `fresh_coverage_endpoint_02496` metadata, `adapter-endpoint-02496.json`: 5,345 bytes, SHA-256 `0ffda2680101e8287bb5101194a1d0b470191a7c933def13e52766c6c8db6010`. Its floating manifest fixes the tensor names, shapes, dtypes, and counts without exposing tensor values.
- matched-fresh training independent acceptance: 965 bytes, SHA-256 `abd0128afe7da1fefb4223c5dfeba1679d6fa63045d31a91e83e428457cf162d`.

The accepted endpoint metadata records dimensions `(source_layers=36, source_width=2048, target_layers=40, target_width=2048, rank=256, residual_rank=64)` and thirteen FP32 manifest tensors. Nine are trainable parameters and four are normalization buffers.

## Corrected trainable inventory

The accepted nine trainable tensors contain:

- encoder: `40 × 4096 × 256 = 41,943,040`;
- decoder: `40 × 256 × 2048 = 20,971,520`;
- output bias: `40 × 1 × 2048 = 81,920`;
- two geometry-FiLM weights: `2 × 40 × 8 × 256 = 163,840`;
- two geometry-FiLM biases: `2 × 40 × 1 × 256 = 20,480`;
- residual down projection: `40 × 256 × 64 = 655,360`;
- residual up projection: `40 × 64 × 2048 = 5,242,880`.

The corrected accepted baseline is therefore **69,079,040 trainable parameters**, not `69,263,360`. The prior overstatement is `184,320`, exactly `2 × 40 × 9 × 256`; it corresponds to counting nine nonexistent extra geometry coordinates across the two FiLM weights.

The fixed independent rank-64 branch remains unchanged:

- capacity encoder: `40 × 4096 × 64 = 10,485,760`;
- capacity decoder: `40 × 64 × 2048 = 5,242,880`;
- total addition: **15,728,640 trainable parameters**.

The treatment therefore contains **84,807,680 trainable parameters**, an increase of **22.7690483249%** over the corrected baseline. The branch still adds exactly `62,914,560` FP32 parameter bytes (60 MiB), and parameters, gradients, and two AdamW moments still add approximately 240 MiB of persistent training storage before step scalars and transient activations.

## Corrected raw state size and deferred serialization proof

The accepted floating manifest contains `69,570,560` FP32 values: the corrected trainable inventory plus `491,520` values in `x_mean`, `x_scale`, `y_mean`, and `y_scale`. Those values occupy `278,282,240` raw bytes. The accepted source declares one persistent `selected[40]` int64 buffer, adding 320 raw bytes. The accepted full adapter state therefore occupies **278,282,560 raw bytes**.

Adding the two branch tensors produces **341,197,120 raw bytes** across the treatment state: fifteen FP32 storages plus the int64 `selected` storage. This is a raw tensor-payload calculation, not a serialized-file prediction.

The 1 GiB endpoint ceiling remains fixed and may not be increased. This amendment does not claim a 22-member archive or a 32 MiB serialization-overhead bound because the GH study has not yet bound an independently reviewed runtime-writer contract that proves archive member inventory, ordering, compression mode, headers, alignment, and metadata limits. The four-probe feasibility phase is metadata-only and writes no checkpoint, so it remains eligible without this serialization proof. Before any later endpoint-writing payload can be accepted, and at latest before training payload acceptance, a metadata-only producer review must bind the exact accepted writer and prove that the declared sixteen-storage state plus all serialization overhead fits within 1 GiB. It may use no checkpoint tensor read, allocation, model construction, or trial serialization. If that proof fails or introduces another storage/member, the study stops; there is no endpoint-cap increase or alternate serialization fallback.

## Unchanged experiment

Every other statement in the frozen proposal remains operative. In particular, this correction does not authorize implementation or GPU execution, does not alter the function-preserving branch, does not change the fresh cohort or exposure rules, and does not weaken feasibility, resource, provenance, native-parity, relative, absolute, cleanup, or no-qualification gates.
