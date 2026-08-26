# V3 KV tensor-distance diagnostic

![Qwen3-32B to Qwen3-8B KV tensor distances](v3_z_tensor_distances.png)

## Result

Eight untouched FineWeb-Edu prefixes ranging from 136 to 1,024 tokens (4,826 tokens total) were prefetched through the pinned Qwen3-32B and Qwen3-8B checkpoints on two H100s. The 1,024-token setting was a maximum length, not padding. Keys were compared in pre-RoPE content space and values in native value space.

| Comparison | Key NRMSE ↓ | Key cosine ↑ | Value NRMSE ↓ | Value cosine ↑ |
|---|---:|---:|---:|---:|
| Nearest-depth aligned 32B source → native 8B target | 1.259 ± 0.002 | 0.001 ± 0.000 | 1.455 ± 0.025 | -0.001 ± 0.001 |
| Ridge-mapped 32B → native 8B target | 0.345 ± 0.027 | 0.941 ± 0.009 | 1.050 ± 0.125 | 0.504 ± 0.081 |
| Ridge + residual NN → native 8B target | 0.345 ± 0.027 | 0.941 ± 0.009 | 1.049 ± 0.125 | 0.504 ± 0.081 |
| Nearest-depth aligned 32B source → ridge output | 1.255 ± 0.003 | 0.000 ± 0.001 | 1.388 ± 0.025 | -0.001 ± 0.001 |

Values are mean ± sample standard deviation across eight prefixes.

**Conclusion:** ridge maps keys close to the native-8B cache, reducing key NRMSE from 1.259 to 0.345 and raising cosine from approximately 0 to 0.941, but values remain substantially mismatched at 1.050 NRMSE and 0.504 cosine. The selected rank-16 residual NN leaves direct cache reconstruction effectively unchanged: key NRMSE moves from 0.344696 to 0.344656 and value NRMSE from 1.049588 to 1.049448, changes of only 0.012% and 0.013%. This is consistent with the NN being trained primarily for behavioral KL rather than final cache MSE.

The raw 64-layer source and raw 36-layer target do not have an elementwise layer correspondence. “Aligned source” is therefore an explicitly labeled no-fit proxy using nearest normalized-depth layer copying, not a claim that raw source and target tensors are directly comparable.

## Evidence

- `v3_z_tensor_distances.json`: per-sample, per-layer, and per-KV-head measurements.
- `v3_z_tensor_distance_summary.json`: aggregate means and sample standard deviations.
- `v3_generate_z_tensor_graph.py`: deterministic graph generator.
- Remote measurement SHA-256: `93b8c77904800ab8f22a371823ad0ec8efeed56b7f95480c76383f40b92c39a3`.
- Selected residual checkpoint SHA-256: `e7b4c79952b57c3e737e409a2ef73cecbf1069a3a422331418fbf21523474006`.
- Source revision: `9216db5781bf21249d130ec9da846c4624c16137`.
- Target revision: `b968826d9c46dd6066d109eabc6255188de91218`.
- Ridge mapper SHA-256: `be9a8e38244f046b334197351dbde0efe58d6baa27cfd13b2e6a9efca7564dca`.
