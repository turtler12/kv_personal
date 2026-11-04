# LSA-flat on the GLM pair (GLM-4.7-Flash -> GLM-5.3) - 2026-11-04, GLM lane

## Hardware verdict on the full pair

GLM-5.3 is **753 GB of FP8 weights** (zai-org/GLM-5.3, `GlmMoeDsaForCausalLM`, 78 layers);
the lily pair config (`kv_lily/configs/pairs/glm4.7-flash__glm5.3.toml`) states the layout
plainly: **8x H200 or 7x B200** (745 GB weights + ~60 GB source). This lane's hardware tops
out at 4x H100 (320 GB), so the receiver cannot be loaded even with TP; CPU/disk offload of
~450 GB of MoE experts would make a 15-question 16k-window eval take days. The canonical
lily map itself was checked and is loadable in principle: `map.safetensors` metadata is
`format=kvt-slotmap-v1` with per-layer `L*.{latent,rope_k,index}.W` slots - this is the
LILY runtime format and is **not compatible** with the old kvt repo's `Glm5Map`
(`kvt/glm5_map.py` requires a `glm5_map` metadata key; absent here). Running the full pair
therefore needs the lily codebase on >=8x H200 / >=7x B200 (or 8x B300, where the map was
fitted, tf 5.20.1 / torch 2.9.1).

## What ran instead: GLM-4.7-Flash self-pair with LSA-flat MLA prefill

Fallback per lane brief: GLM-4.7-Flash (31.2B MoE MLA, bf16, 62 GB, one H100) as source ==
receiver with direct cache reuse, isolating the one question this lane can answer locally:
**does an LSA-flat sparse prefill perturb an MLA latent cache in a way that breaks reuse?**
This is the GLM analogue of the Qwen probe in §3b, with one structural change forced by MLA:
all 20 heads share a single 512-dim compressed latent + 64-dim rope-k, so the LSA index is
built once per layer from head-pooled keys and the keep-set is shared across heads
(`dynamic_harness/lsa_flat_glm.py` - this mirrors GLM-5.3's own DSA design of one shared
indexer per layer). Same recipe otherwise: PCA latent (dim 64), spherical k-means buckets
(size 128), top-16 buckets + sink 128 + window 1024.

n=15 letter-scored QuALITY questions, 16k bm25 windows (mean 14.9k tokens) from a 1.2M-token
QuALITY+ContractNLI haystack (`results/lsa_flat_probe_glm47flash_selfpair_b16k.json`):

| arm | acc |
|---|---:|
| reused dense cache ("mapped_dense", identity map) | .67 |
| **reused LSA-flat sparse cache ("mapped_sparse")** | **.60** |
| native full forward | .53 |
| floor (question only) | .27 |

- Sparse arm lands at the top of the dense/native band (.53–.67 is n=15 noise; dense==native
  answers on 12/15 rows, the three flips are sdpa-vs-masked-path numerics on near-ties).
- **Prefill timing**: dense 0.67s vs sparse 293.7s mean at ~15k tokens - the known
  pure-python LSA-flat cost (per-layer PCA + k-means + gathers), not a claim about the
  kernelized method.

## The number that differs from Qwen: cache deviation

Mean rel-Frobenius deviation of the sparse vs dense cache: **30.1% on the compressed KV
latent** (11.6% on rope-k), vs **7.0%** on Qwen2.5-3B's full K (§3b), and sparse/dense
answer agreement is **9/15 (0.60)** vs Qwen's 24/25.

Reading: MLA concentrates the whole layer's KV into one 512-dim latent, so the hidden-state
drift from a sparse read is not diluted across 20 separate heads - a same-size attention
perturbation moves the *stored* cache much more. Accuracy still does not degrade (sparse .60
sits above native .53), i.e. the perturbation is mostly answer-preserving rotation, but the
30% latent deviation and 0.60 agreement mean the margin that saved the Qwen pair ("2–7%
cache noise ≪ mapper's own error") is **not** established for MLA. Before trusting
LSA-flat prefill under the trained GLM map, run the real pair: the lily `kvt-slotmap-v1` map
consumes exactly these latent/rope_k slots, so a 30% latent perturbation lands directly on
the map's input distribution. That experiment needs the 8x H200 hardware above.
