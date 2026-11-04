# GLM LSA-flat probe — draft section for LSA_NOTES.md (2026-11-04)

## 3c. GLM pair: LSA-flat on an MLA source (glm lane)

Goal was the lily pair **GLM-4.7-Flash -> GLM-5.3** through the canonical
kvt-slotmap-v1 map (R2 `maps/glm4.7-flash__glm5.3/646d01f28a2fd5a7`,
record `kvt-map-record-v1`, adapter `mla_dsa`, fitted tf 5.20.1).

**GLM-5.3 does not fit this lane's hardware.** It is 753 GB of FP8 weights
(HF safetensors sum; lily's own model config pins `weight_gb = 745.28` and
the pair config says "8x H200 or 7x B200"). The lane's maximum is 4x H100
= 320 GB, so the full pair needs a >=8x H200 (or 7x B200 / 8x B300) pod.
Also checked: the lily map is **not** loadable by the old kvt repo's
`glm5_map.py` (it requires safetensors metadata key `glm5_map`; the lily
artifact uses `format = "kvt-slotmap-v1"` with `artifact_json` metadata -
different format, different runtime).

Ran the sanctioned fallback instead: **GLM-4.7-Flash self-pair**
(source == receiver, direct MLA-cache reuse, mapper = identity), which
isolates the one quantity this lane adds: how much an LSA-flat sparse
prefill perturbs an **MLA latent** cache and whether answers survive its
reuse. New files: `dynamic_harness/lsa_flat_glm.py` (the flat D-LSA read
adapted to MLA - one shared PCA+k-means index per layer from head-pooled
keys, mirroring GLM-5.3's own single-indexer DSA design; per-head gathers
to bound memory) and `dynamic_harness/lsa_probe_glm.py` (the 4-arm
harness; HF `DynamicCache` holds the compressed latent + rope-k, so
"cache deviation" is measured on exactly what a GLM mapper consumes).

Setup: GLM-4.7-Flash bf16 (31B MoE MLA, 47 layers) on 1x H100 (nipun pod),
transformers 5.20.1 (matches the lily map's provenance), n=15 letter-scored
QuALITY questions, bm25 doc-level selection, 16k budget (mean window 14.9k
tokens) from a 1.2M-token QuALITY+ContractNLI haystack, sink128/window1024/
top-p16/bucket128/latent64 (same CFG as the Qwen run).
Raw: `results/lsa_flat_probe_glm_47flash_selfpair_b16k.json`.

| arm | acc (n=15) |
|---|---:|
| mapped_dense (dense prefill -> cache reuse) | .67 |
| **mapped_sparse (LSA-flat prefill -> cache reuse)** | **.60** |
| native (single fresh forward) | .53 |
| floor (question only) | .27 |

- **Sparse survives MLA-cache reuse**: .60 vs .67 dense on n=15 is within
  noise, and both sit far above the .27 floor. mapped_dense == native on
  12/15 (self-pair identity modulo sdpa chunking nondeterminism); the
  dense-vs-native spread is n=15 noise on near-tie logits.
- **The MLA latent moves much more than GQA K/V did**: mean latent
  rel-Frobenius deviation sparse-vs-dense **30.1%** (rope-k slot 11.6%),
  vs 7.0% K-deviation on Qwen2.5-3B with the identical LSA-flat config.
  Sparse/dense answer agreement **9/15 (.60)** vs 24/25 on Qwen. The
  compressed latent concentrates the hidden-state perturbation that GQA
  spreads over heads. Accuracy still holds, but a *trained* mapper on top
  of a 30%-perturbed latent is a real open question for the full pair -
  this is the number the 8x H200 run must check.
- Prefill timing at ~15k tokens: dense 0.67s vs LSA-flat **294s** mean
  (pure-python per-layer PCA + k-means + gathers; known and fine - the
  claim is numerics, not speed).

**What the full GLM-4.7-Flash -> GLM-5.3 run needs**: lily runtime
(ubuntu@192.222.53.65:~/kv_lily, pair config exists, R2 has venv tarballs
and the full VM copy), one pod with >=8x H200 / 7x B200 (745 GB FP8
receiver + 60 GB bf16 source), and the sparse-source arm wired in as a
source-side attention hook like `lsa_flat_glm.py` (the lily `mla_dsa`
adapter consumes the same compressed latent + rope-k slots this probe
perturbed).
