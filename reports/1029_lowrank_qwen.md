# Low-rank ("MLA-like") receiver targets: Qwen3.5-4B -> Qwen3.8-27B

**Question.** Does making the Qwen3.5-4B -> Qwen3.8-27B map predict reduced-rank receiver targets beat the canonical map
(`sup1k_s2_tok`, run key `bde6c40991a72115`, digest `fedaf565`) on the two reason4 evals where the canonical map
fell below the source (gsminf, longreason)? Framing: make the Qwen mapper *expand less*, like GLM.

**The one knob.** `stage1.target_rank` with `stage1.target_basis = "joint"`. For each receiver DeltaNet layer there is ONE
basis U_l: the top-r eigenvectors of the receiver's own joint second moment of `q_pre ‖ k_pre ‖ v_pre ‖ a ‖ b` (10,336
dims). It is estimated from the receiver's capture over the first 16 stage-1 train docs, every token. All five slots
read the same source inputs (h of the nu=2 band + token features), so the per-slot ridge solutions concatenate:
W_cat <- W_cat U_l U_l^T, split back per slot. Ridge is linear in Y, so this equals the ridge fit of the projected targets.
SlotMap shapes, stage 2 and injection are unchanged. Attention `k` / `v` stay full; the evidence is below.
Everything else is held fixed vs `sup1k_s2_tok`: preset kvlingo-32k, nu = 2, lam 0.01, uncentered, no intercept,
`embed_t_tm1` token features, stage-1 docs generic-mix-v4-qwen3.8 (200 train / 32 select, 32k, stride 16), stage 2
(rank-16 lowrank adapter, selfstudy v4 prompts, answers b35ff7c190712df5, 640 steps max, early stop patience 4,
lr 3e-4), reason4 protocol (thinking on, 16k budget, no retry, 50 per bucket).

**Effective expansion** = predicted values per token (the code r where compressed, full width elsewhere) / the
source's 214,528 mapped values per token. Canonical Qwen: 528,896 -> **2.47x**; GLM-4.7-Flash -> GLM-5.3: **1.76x**.

**Scope.** On the user's instructions: no stage 2 and no evals for the low-rank maps. The joint-rank stage-1 fits
(jd1024 / jd2048) were stopped before they ran (the user re-prioritised to swap probes). Delivered: spectra and ceiling
(1-2), canonical map rank (3), the canonical stage-1 refit as the baseline for the next experiments (4), and swap probes
on the canonical map (5).

## 1. Is the receiver cache low rank? (no map)

Receiver-only capture of Qwen3.8-27B over the first 16 stage-1 train docs (524,288 tokens, every token). Uncentered
second moments. "dims" = the fewest eigen-directions holding 90 / 95 / 99 % of the energy, mean over layers. For k,
only the 768 non-RoPE dims per layer (4 heads x 192) are counted; the 4 x 64 rotary dims stay outside any code
(MLA's decoupled RoPE key). `scripts/lowrank_ceiling.py ceiling`, output `/root/kvt/lowrank/ceiling.json` on h200p.

| basis | slot(s) | layers | width | d90 | d95 | d99 |
|---|---|---|---|---|---|---|
| slot | a | 48 | 48 | 4.7 | 10.6 | 30.4 |
| slot | b | 48 | 48 | 2.3 | 5.1 | 20.7 |
| slot | k | 16 | 768 | 236.9 | 354.2 | 587.2 |
| slot | k_pre | 48 | 2048 | 215.4 | 505.3 | 1244.7 |
| slot | q_pre | 48 | 2048 | 280.0 | 584.1 | 1296.0 |
| slot | v | 16 | 1024 | 371.8 | 517.6 | 788.7 |
| slot | v_pre | 48 | 6144 | 755.6 | 1402.8 | 2820.9 |
| joint | k+v | 16 | 1792 | 383.6 | 600.8 | 1123.0 |
| joint | q_pre+k_pre+v_pre+a+b | 48 | 10336 | 570.9 | 1271.2 | 2976.9 |

* **DeltaNet slots are a 5,120-dim object stored in 10,336 values.** Per layer, the joint q_pre/k_pre/v_pre/a/b second
  moment has exactly rank 5,120 (energy share at r = 5,120: 1.000 in every layer). All five are linear projections
  of the same normed 5,120-dim layer input. The joint d95 (1,271) is smaller than v_pre's alone (1,403).
* Attention k / v are much less compressible relative to their width: per-layer joint k+v d95 is 601 of 1,792.

## 2. The ceiling: KL(native || native slots projected to rank r)

The native receiver slots of each prefix are projected onto the top-r basis and fed back as the cache. KL is
measured on the continuation rows, the same rows stage 2 scores. Rows: the first 30 of the canonical map's 120
stage-2 held-out rows (mean prefix 3.3k tokens, max 14k). 95% cluster-bootstrap CIs. Reference: the canonical map's
stage-2 held-out KL is **0.081** (stage-1 base 0.319). `Jd=r` = one joint code per DeltaNet layer; `Ja=r` = one joint
code over an attention layer's non-RoPE k + v; `slot=r` = a per-slot basis.

| projection | predicted dims / token | expansion | KL (native, projected) | dNLL vs native |
|---|---|---|---|---|
| `full` | 528,896 | 2.47x | 0.0003 [0.0003, 0.0003] | -0.0007 [-0.0013, -0.0001] |
| `Jd=5120` | 278,528 | 1.30x | 0.0003 [0.0003, 0.0003] | -0.0005 [-0.0012, +0.0000] |
| `Jd=4096` | 229,376 | 1.07x | 0.0004 [0.0003, 0.0004] | -0.0010 [-0.0020, -0.0000] |
| `Jd=3072` | 180,224 | 0.84x | 0.0006 [0.0004, 0.0007] | -0.0006 [-0.0026, +0.0009] |
| `Jd=2048` | 131,072 | 0.61x | 0.0011 [0.0009, 0.0014] | +0.0010 [-0.0016, +0.0036] |
| `Jd=1024` | 81,920 | 0.38x | 0.0030 [0.0022, 0.0040] | +0.0039 [+0.0007, +0.0077] |
| `q_pre=512` | 455,168 | 2.12x | 0.0003 [0.0003, 0.0003] | -0.0003 [-0.0006, +0.0001] |
| `k_pre=512` | 455,168 | 2.12x | 0.0007 [0.0006, 0.0008] | +0.0008 [-0.0008, +0.0023] |
| `v_pre=2048` | 332,288 | 1.55x | 0.0006 [0.0005, 0.0008] | -0.0001 [-0.0021, +0.0014] |
| `v_pre=1024` | 283,136 | 1.32x | 0.0017 [0.0013, 0.0023] | +0.0004 [-0.0028, +0.0030] |
| `k=256` | 520,704 | 2.43x | 0.0107 [0.0079, 0.0136] | +0.0113 [+0.0084, +0.0143] |
| `k=128` | 518,656 | 2.42x | 0.2690 [0.1725, 0.3714] | +0.2973 [+0.1939, +0.4061] |
| `v=512` | 520,704 | 2.43x | 0.0052 [0.0039, 0.0065] | +0.0056 [+0.0026, +0.0096] |
| `v=256` | 516,608 | 2.41x | 0.0267 [0.0186, 0.0352] | +0.0306 [+0.0202, +0.0414] |
| `Ja=1024` | 516,608 | 2.41x | 0.0041 [0.0031, 0.0051] | +0.0059 [+0.0041, +0.0079] |
| `Ja=512` | 508,416 | 2.37x | 0.0183 [0.0136, 0.0233] | +0.0218 [+0.0145, +0.0296] |
| `Ja=1024,Jd=2048` | 118,784 | 0.55x | 0.0050 [0.0039, 0.0061] | +0.0077 [+0.0052, +0.0103] |
| `k=256,v=512,Jd=2048` | 114,688 | 0.53x | 0.0192 [0.0142, 0.0246] | +0.0225 [+0.0164, +0.0298] |
| `k=256,v=512,q_pre=1024,k_pre=1024,v_pre=2048` | 217,600 | 1.01x | 0.0185 [0.0135, 0.0242] | +0.0210 [+0.0153, +0.0276] |

* `full` (0.0003) is the bf16 round-trip floor. `Jd=5120` is lossless (0.0003, same as full) at 1.30x, already below
  GLM's 1.76x. **The canonical 2.47x is nominal; the DeltaNet part of the target expands only to 5,120 dims per layer.**
* DeltaNet compresses almost for free: Jd=2048 costs 0.0011 KL (1.4 % of 0.081) at 0.61x; Jd=1024 costs 0.0030
  (3.7 %) at 0.38x.
* Attention compression is costly at small r: k=128 costs 0.27, v=256 0.027, k=256 0.011, joint k+v 1024 0.004.
  Attention is 6 % of the receiver's values (32,768 of 528,896), so it barely moves the expansion.
* **Decision (evidence above): compress the DeltaNet slots only (joint per layer), keep attention k / v full.**
  A joint K/V latent, MLA's shared code, can't be expressed without re-routing: target k reads only source k and
  v only source v, so their ridge solutions have different inputs and can't share one folded code. Re-routing would
  change the stage-1 feature groups, a second knob.

## 3. Is the canonical map already effectively low rank?

Energy dims of the canonical map (`fedaf565`, bf16) predictions vs the receiver's native slots, on the same 16
stage-1 select docs x 2,048 tokens (mean over layers). `scripts/lowrank_ceiling.py predrank`.

| slot(s) | width | native d90 / d95 / d99 | map prediction d90 / d95 / d99 |
|---|---|---|---|
| joint q_pre+k_pre+v_pre+a+b | 10,336 | 515 / 1,111 / 2,674 | 139 / **408** / 1,541 |
| v_pre | 6,144 | 654 / 1,223 / 2,569 | 207 / 526 / 1,623 |
| q_pre | 2,048 | 270 / 552 / 1,237 | 92 / 253 / 839 |
| k_pre | 2,048 | 219 / 490 / 1,193 | 76 / 208 / 771 |
| joint k+v (all dims) | 2,048 | 321 / 533 / 1,097 | 147 / 267 / 687 |
| k (all dims) | 1,024 | 200 / 334 / 647 | 93 / 169 / 398 |
| v | 1,024 | 353 / 496 / 771 | 208 / 317 / 578 |

Singular-value energy of the map's W, d95 per (slot, layer): v_pre 1,746 (W 20,480 x 6,144), q_pre 1,038, k_pre 1,023,
k 493, v 570 (W 7,168 x 1,024).

* **Yes, and more than the receiver.** The map's predictions put 95 % of their energy in ~408 joint DeltaNet
  directions per layer; the receiver's own targets need ~1,111. Ridge also keeps W_cat inside the receiver's
  5,120-dim span automatically (Y = H A, so W = M A).
* Implication: a rank cap at r = 2,048 sits above the map's prediction d99 (1,541) and should change the map little.
  r = 1,024 sits between its d95 and d99. What a cap can still do is remove prediction energy that falls outside
  the receiver's top-r subspace (misaligned directions). Stage 1 of the jd maps would have measured that; not run.

## 4. Canonical stage 1 refit (the baseline for the next experiments)

`sup1k_s1_tok` = `sup1k_s2_tok`'s stage 1 alone (same stage-1 key). It is fitted on h200p from freshly captured
moments (stats key `c2192dbc41db1a5c`, the canonical key; 306 GB). Map run key **`8c0caac26d6ecfb6`**, digest
`238e90980ecc054f`, `/root/kvt/maps/qwen3.5-4b__qwen3.8-27b/8c0caac26d6ecfb6/` (hot only, not pushed).

| slot | k | v | q_pre | k_pre | v_pre | a | b | pooled |
|---|---|---|---|---|---|---|---|---|
| train NRMSE, refit | .4869 | .4392 | .3428 | .3137 | .3664 | .2470 | .1857 | .3559 |
| train NRMSE, canonical record | .4869 | .4392 | .3428 | .3137 | .3664 | .2470 | .1857 | .3559 |
| held-out NRMSE, refit (**1** select doc) | .4860 | .4127 | .3587 | .3306 | .3962 | .2828 | .2109 | .3758 |
| held-out NRMSE, canonical record (32 docs) | .4987 | .4495 | .3724 | .3404 | .4008 | .2711 | .2060 | .3849 |

The refit reproduces canonical stage 1: train NRMSE is equal to 4 digits. Its held-out NRMSE is from one doc only:
the held-out pass ran CPU-bound at more than 3 min per doc on this pod, so it was cut (`$KVT_HELDOUT_DOCS`; below).

**Pod constraints met on the way (all speed-only, sums unchanged):**
* The full moments need 306 GB of host RAM, above this pod's 251 GB cgroup limit. Three OOM kills.
  * Fix 1: host sums file-backed (`$KVT_MOMENTS_MMAP`, page cache instead of anonymous memory; CPU-tested bitwise
    equal).
  * Fix 2: the 27B weights moved from /dev/shm to disk (`hf_cache = "disk"`).
  * Fix 3: `moments_batch_docs = 8`. Auto picked 1-3 docs per sweep of the 306 GB file; 14 OOMs the GPU.
  * Result: capture 2 h 19 min.
* The stage-1 solve takes ~10 min. The held-out NRMSE pass streamed the 38.7 GiB fp32 map per layer (residency
  rule: <= 50 % of free); forcing residency (`$KVT_HELDOUT_RESIDENT`) still left it CPU-bound (>3 min per doc,
  one thread at 100 %, GPU ~15 %). Cause not found: ptrace is blocked and the USR1 handler can't run inside the C
  call. A follow-up should profile it before running 32-doc held-out passes on this pod.

## 5. Swap probes: is the canonical map's loss in its DeltaNet or its attention layers?

Canonical map `fedaf565` (run key `bde6c40991a72115`), bf16. For each document, a hybrid receiver cache is built
from the receiver's own slots (native) and the map's slots (mapped):
* A native.
* B mapped.
* C native DeltaNet (q_pre k_pre v_pre a b, so native conv + recurrent state) + mapped attention k / v.
* D mapped DeltaNet + native attention.
* F mapped with native DeltaNet gates a / b only.
* E no context.

All are teacher-forced. 95 % cluster-bootstrap CIs. `scripts/swap_probe.py`, output `/root/kvt/lowrank/swap.json`.
Stage-2 held-out rows: n = 120

| arm | NLL | KL(native, arm) | CBR |
|---|---|---|---|
| A native | 0.3202 [0.2896, 0.3519] | 0 | 1 |
| B mapped | 0.4106 [0.3783, 0.4453] | 0.0808 [0.0692, 0.0936] | 0.8825 [0.8630, 0.9009] |
| C native DeltaNet + mapped attention | 0.4147 [0.3835, 0.4481] | 0.0834 [0.0707, 0.0977] | 0.8772 [0.8581, 0.8942] |
| D mapped DeltaNet + native attention | 0.3318 [0.3005, 0.3636] | 0.0123 [0.0098, 0.0151] | 0.9849 [0.9800, 0.9900] |
| F mapped, native DeltaNet gates a/b | 0.4118 [0.3796, 0.4462] | 0.0817 [0.0699, 0.0945] | 0.8810 [0.8619, 0.8992] |
| E no context | 1.0903 [0.9923, 1.1971] | 0.7429 [0.6465, 0.8510] | 0.0000 [0.0000, 0.0000] |

| paired | dKL |
|---|---|
| C-D | +0.0711 [+0.0592, +0.0846] |
| B-C | -0.0025 [-0.0058, +0.0007] |
| B-D | +0.0686 [+0.0577, +0.0804] |
| B-F | -0.0008 [-0.0012, -0.0004] |

