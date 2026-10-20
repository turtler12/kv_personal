# Qwen3 30B Instruct to Coder KV-transfer test

Test date: 2026-10-20

## Pair

- Source: `Qwen/Qwen3-30B-A3B-Instruct-2507` at `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`
- Target: `Qwen/Qwen3-Coder-30B-A3B-Instruct` at `b2cff646eb4bb1d68355c01b18ae02e7cf42d120`
- Repository commit: `9990a0a2f4d5bb23d4220a2743e83ffc502ac9f9`
- Hardware: 2 NVIDIA H100 80GB GPUs
- Geometry: exact match, 48 layers, 4 KV heads, 128 head dimension, identical tested raw token IDs and RoPE configuration

## Decision

**NO-GO for routing today.** The transfer path and adapter training work mechanically, but neither the static mapper nor the small rollout-trained adapter preserves enough task information for the Coder target.

## Results

| Variant | Held-out lookup accuracy | Native agreement | Sunk-source p50 speedup | Full p50 speedup |
|---|---:|---:|---:|---:|
| Native Coder prefill | 12/12 | 12/12 | 1.00x | 1.00x |
| Direct source cache | 0/12 | 0/12 | 2.44x | 1.014x |
| Standardized same-layer ridge | 1/12 | 1/12 | 2.05x | 0.948x |
| Rank-8 rollout residual, scale 0 | 0/12 | 0/12 | 2.37x | 1.013x |
| Rank-8 rollout residual, scale 0.5 | 0/12 | 0/12 | 2.37x | 1.017x |
| Rank-8 rollout residual, scale 1.0 | 1/12 | 1/12 | 2.37x | 1.013x |

The direct-cache diagnostic also showed only 1/3 boundary top-1 agreement and a mean greedy common prefix of 2.67 tokens.

## Adapter evidence

A real repository-native rollout adapter was trained, rather than treating raw cache reuse as the final method:

- Direct-cache base
- Per-layer, per-head rank-8 linear K/V residual
- 786,432 trainable parameters
- Frozen source and target models
- Five optimizer steps on eight FineWeb samples
- Four held-out validation samples
- Eight oracle-forced rollout tokens

On its frozen validation split, the adapter reduced KL8 from `0.8349609375` to `0.73046875`, a 12.5% reduction, and improved all 4/4 samples. This confirms that the ordered-pair adapter can learn. However, on a separate 12-case lookup set it improved accuracy only from 0/12 to 1/12. The validation-objective gain therefore did not translate into usable routing quality.

## Latency interpretation

If the Instruct prefill is already sunk, transfer leaves an approximately 2.37x p50 latency opportunity on this lookup workload. If the source prefill must be charged to the request, the measured end-to-end speedup is only about 1.01x. Quality currently dominates both numbers because the transferred route fails 11 of 12 cases.

## Limitations and next test

This was intentionally a bounded adapter smoke test, not a full training campaign. The residual used only eight generic FineWeb training samples, five steps, and an eight-token rollout objective. The next credible experiment is a code and agent-handoff curriculum with at least 128 training samples, 32 validation samples, longer rollouts, checkpoint selection, and fresh coding-task acceptance sets. A serving harness should not expose this pair until it passes held-out task non-inferiority and negative controls.

## Artifacts

- `direct-smoke/`: boundary and short-rollout diagnostic
- `direct-lookup/`: raw transfer held-out task benchmark
- `ridge-lookup/`: standardized same-layer ridge benchmark
- `residual-training/`: five-step rollout-adapter training evidence
- `residual-validation/`: scale 0, 0.5, and 1 validation comparison
- `residual-lookup/`: fresh held-out task and latency benchmark
- `repro/`: pinned config and experiment drivers

Large artifacts remain on the experiment host and are identified by digest:

- Ridge mapper: `/home/ubuntu/instruct-coder-run-20261020/ridge-v1/mapper-k1.safetensors`, serialized SHA-256 `73028c4989605297b02b0f651b45b514d826a90287f1d064dd8802bc61ea56ca`
- Residual checkpoint: `/home/ubuntu/instruct-coder-run-20261020/residual-direct-r8-s5/checkpoint.pt`, SHA-256 `659f021b1649a4b43a593a29b4cd6bfa8326b3c4909f356cddabaee4ea8b97d6`
