# 1028 DeepSeek-V4-Flash -> DeepSeek-V4-Pro: plan (ON HOLD, nothing launched)

The user put the run on hold until the current goal is met. This file is the plan only. Code is on branch `dsv4-gpu`
(59b296f5; the D84-D86 rows were updated in 7a7b2112). Decision rows D84-D86 are in `docs/CANONICAL_RECIPE.md` on that branch.

## 1. Goal and status
* **Goal.** Run the canonical `sup1k_tad_tok` map (token features, type bands, nu 8, kvlingo-32k stage 2 =
  1,536 + 120 examples) for Flash -> Pro. Then run `screen9chat` at n = 100 (`configs/pipelines/dsv4-tok.toml`):
  mapped arms on vLLM, natives and answers on OpenRouter (Crusoe fp8).
* **Smoke (`dsv4-smoke`, 4x B300): passed end to end.** The chain was two-phase stats, stage 1, stage 2 (4 steps), Flash
  export, and decode on the Pro vLLM server.
  * Stage 2's first attempt died in the FP4-expert backward. Commit 59b296f5 fixed it, and the run resumed from step 0.
  * The vLLM decode injected 98.9% of prompt tokens; quality_chat scored 0/5.
* **The smoke shows that the plumbing runs. It says nothing about quality.**
  * Stage 1 had 4 docs, i.e. 8,192 rows against d_in 12,288-24,576, so every solve was underdetermined:
    * train NRMSE was 0.00-0.03;
    * held-out NRMSE was above 1 on every slot (worse than predicting zero): hca 1.40, hca_state 1.07, csa 2.66,
      swa 3.19, csa_index 16.0, idx_state 78.6, csa_state 94.5;
    * 182 of the 243 solves fell back from fp32 to fp64.
  * Stage 2 held-out KL went 15.10 -> 15.09 (GLM step 0: .461).
  * These numbers cannot tell an injection bug apart from a bad map, so check E0 below settles that first.
* **Geometry confirmed at the pinned revisions.**
  * Pro: 61 layers = 30 CSA + 31 HCA; hidden size 7,168; `index_topk` = 1,024 blocks, i.e. 4,096 tokens (not 2,048).
  * Flash: 43 layers = 2 sliding + 21 CSA + 20 HCA; hidden size 4,096; `index_topk` 512.
  * Both: rates 4 / 128, window 128, the same overlap scheme and the same compress RoPE. Source block b and target
    block b therefore pool the same tokens at the same position, the same-architecture situation that GLM is in.
  * The indexer selects every block when T <= 4,096.
* **Stage 2 today trains `swa`, `csa`, `hca`, `csa_state` and `hca_state`** (smoke log: 46,399,488 adapter params).
  Only the indexer slots (`csa_index`, `idx_state`) are frozen. The brief said the states were frozen too; they are not.

## 2. Decisions
| # | status | recommendation |
|---|---|---|
| D84 | **decided, user (2026-10-28): effort High** | done; no Max system prefix |
| D85 | OPEN, recommended | Keep every RoPE'd slot as it is now (`swa`, `csa`, `csa_index`, `hca`; block row = its first column). **Stop mapping the three compressor-state slots**: inject their tails masked instead (kv 0, gate -1e30, softmax weight 0), subject to check E0 |
| D86 | OPEN, recommended | `fp8_ds_mla` ("whichever is faster"), but only if the A/B below shows it faster and injection stays intact. Otherwise keep bf16 |

**D85 reasoning.** Three independent analyses (linear algebra, architecture, empirical cost) agree on the following.
* **Block rows are the strongest part of the design.** Source and target pool identical windows, both sides are
  RMS-normalized, and the setup is GLM-like (GLM's key-side NRMSE is .155-.175).
  * First column for CSA: its token pair (4b, 4b-1) are the two centre tokens of the 8-token window, so alternative (i)
    adds little there.
* **The states are the costliest slots and have the least effect.**
  * Cost: 71% of the fp64 moments (65.6 of 92.2 GB), about 69% of solve FLOPs, 2.22B of the 3.04B stage-1 parameters,
    and 46% of the stage-2 adapter.
  * Effect: they touch at most 2 CSA blocks and 1 HCA block per layer (the blocks still open at the boundary, which close later over native question tokens). Those
    tokens are also in the mapped 127-row window, and kv_norm bounds how large a wrong block can get.
  * Their L2 target does not match how they are used: gate logits enter a softmax, so a per-window offset is
    invisible to it.
* **Masking keeps "no receiver forward on the context" (CANONICAL_RECIPE §4).**
  * It matches HF's own fresh-cache overlap behaviour.
  * Every boundary window still has at least one native token, so no softmax is all -inf.
* **Alternatives, as options for the user:**
  * (iii) Receiver prefills the tail. Stated correctly: cut at a 128-aligned position; Pro prefills the last
    L = T mod 128 <= 127 context tokens with the question; the 4-row CSA/indexer overlap must still be mapped or
    masked. The "<= 131 tokens" version does not work.
    * Cost: a few ms.
    * It breaks §4 and makes this pair's protocol differ from the other pairs'. It is the ceiling for E4.
  * (ii) Map per-token compressor inputs: rejected as default. Map-then-pool is not pool-then-map (the gates are
    per-channel and belong to the receiver), and it feeds a per-token mapped quantity into every block (per-token
    quantities fitted worst in the smoke, though the smoke cannot rank fits).
  * (i) Window-mean token features: a later one-knob contrast, for HCA only. Today an HCA block row's token pair is
    (128b, 128b-1): only 128b is among its 128 pooled tokens (128b-1 closes the previous block). Stage 1 at stride 16
    also fits each HCA block on 8 columns (128b + 16k) with 8 different token pairs, but injection uses only k = 0.
    For CSA, stride 16 samples exactly the first column of every 4th block, so fit and injection agree there.
* **Indexer: left untrained in stage 2.** There is no gradient through top-k, and the indexer has no effect at
  T <= 4,096.
* **Code needed (not written):**
  * an adapter option that drops `csa_state` / `idx_state` / `hca_state` from `to_slots`, and writes masked tails in
    `_native_cache` and in the vLLM `fill`;
  * a new slot-scheme tag;
  * with the moments at about 27 GB, `moments_device` can move off CPU.

**D86: what the plugin (`kvt_vllm/dsv4.py`) writes in each mode.**

| rows | bf16 server (now) | `fp8_ds_mla` server |
|---|---|---|
| `swa`/`swa_main`, `csa`, `hca` | bf16, written as is. The CPU test: decode equals kvt's mapped cache bitwise | 448 nope dims as e4m3 with a ue8m0 scale per 64 dims; 64 rope dims bf16; 584 B/token (`write_ds`, the insert kernel's layout). The CPU test: decode equals kvt's cache with fake-quantized rows bitwise |
| `csa_index` | fp8 e4m3 + one power-of-two fp32 scale per 128 dims (or MXFP4: e2m1 + a ue8m0 byte per 32, if the server uses it) | same |
| state tails | fp32 `[kv \| gate + ape[pos % rate]]` | same |

* **fp8 keeps injection exact in the protocol sense.** Mapped rows land exactly as vLLM's own insert would store a
  native row; the quantization loss is the same one native fp8 serving has. (OpenRouter's Crusoe "fp8" label describes the weights; its KV-cache dtype is not known.)
* **Gaps:**
  * The byte match was tested on CPU at tiny geometry, not against the real CUDA insert kernel.
  * Stage 2 trains against a bf16 cache, so serving adds a small train/serve mismatch.
* **Code needed:**
  * `--kv-cache-dtype` is hard-coded to bfloat16 (`kvt_vllm/decode.py:17`, `kvt_vllm/serve.py:27`); it needs a
    per-server `kv_cache_dtype` in `configs/vllm.toml`;
  * a second entry, e.g. `deepseek-v4-pro-b300-fp8`, without `--attention-backend FLASHINFER_MLA_SPARSE_DSV4`
    (FlashMLA is vLLM's default for this layout).

**Still open:**
* D85, D86;
* D82 (protocol unchanged), which applies to arc_chat in screen9chat;
* whether any Hy3 / GLM weights can leave the hot disk (section 5).

## 3. Map design (D85 as recommended)
| Pro slot (layers) | what it is | injected | stage 1 | stage 2 |
|---|---|---|---|---|
| `swa` (61) | shared K=V row kv_norm(W_kv h_t), 512 = 448 + 64 RoPE, pre-RoPE | last 127 rows | yes, every position; reads Flash `swa` + `swa_main` | yes |
| `csa` (30) | RMSNorm(per-channel softmax-gated pool over 8 tokens: Ca of 4b-4..4b-1, Cb of 4b..4b+3)), RoPE at 4b | every closed block (8,192 at 32k), first column | yes; stride 16 = every 4th block | yes |
| `csa_index` (30) | the same pool at width 128; used only for scoring top-1,024 | every closed block, fp8 | yes; reads Flash `csa` + `csa_index` | no (top-k) |
| `hca` (31) | RMSNorm(softmax pool over 128 tokens), RoPE at 128b; attended densely | every closed block (256 at 32k) | yes; 51,200 distinct blocks at 200 docs vs d_in 12,288 | yes |
| `csa_state`, `idx_state` (30) | raw per-token [kv \| gate] of the open window + the overlap | masked tail (<= 7 rows) | **dropped** (was 1.70B params) | **dropped** |
| `hca_state` (31) | raw per-token [kv \| gate] of the open block | masked tail (<= 127 rows) | **dropped** (was 0.52B) | **dropped** |

## 4. Pre-run checks (ordered; about 10 GPU-h; all queue behind the Hy3 server and runner, which hold 222-243 GB per B300)
1. **E0, Flash only, 1-2 GPUs, <= 1 GPU-h.**
   * Prefill at T = 1,000 and 1,003, then decode 64 tokens three ways:
     (a) from the native cache;
     (b) from `from_slots(to_slots(native))`;
     (c) as (b) with the state tails masked.
   * (b) vs (a) should give KL ≈ 0. This exercises the buffer, overlap and `ape` path that the existing self-check
     (n = 256) never reaches.
   * (c) vs (a) bounds what mapping the states could ever gain, and so decides D85.
   * Repeat on Pro, plus a bf16 vLLM round-trip (native rows exported, injected, compared with vLLM's own prefill).
2. **KL anchors, about 1 GPU-h.** Stage-2 step-0 held-out KL on 8-16 examples for Pro's own round-tripped slots
   (should be ≈ 0) and for an empty context. Without these the smoke's 15.1 cannot be interpreted.
3. **E1, about 5 GPU-h.** 64-doc stats with a checkpoint at 32 docs; keep the receiver targets.
   * Read per-slot held-out NRMSE against GLM.
   * From the same moments, solve with token features off for `hca`, `csa`, `csa_index` (a column subset, no
     recapture).
   * Judge HCA only with token features off: with them on, n/d is 1.3 (64 docs = 16,384 blocks vs d_in 12,288).
4. **D86 A/B, about 1.5 h.** Two servers (26 min start each), the same 20-50 mapped items:
   * decode tok/s at inflight 64;
   * `external_prefix_cache_hits_total` ratio >= 0.95;
   * the fp8 native-row round-trip.
   * Adopt fp8 only on a clear speed win with intact injection.
5. **Before stage 2: measure the two-phase SlotStore bytes per item.**
   * The smoke wrote 6.6 GB for 4 items, i.e. 1.65 GB/item, which would be 2.7 TB for 1,656 items.
   * The compact bound is about 0.23 GB/item (about 380 GB).
6. **E4, only if E0 leaves the question open.** Step-0 KL with D85 states vs masked tails vs (iii).
   E2 / E3 (alternatives i / ii) do not block the run.

## 5. Full-run steps (after the user lifts the hold)
```
# code: D85 masked-state option (+ D86 fp8 server entry if the A/B passes), recorded in the D85 / D86 rows
scripts/pod.sh b300 deploy dsv4-gpu                 # checkout /root/kvc-dsv4; runs line in ~/.config/kvt/runs
python -m kvt run configs/pipelines/dsv4-tok.toml --plan   # layouts (two-phase stats/fit), paid steps, export steps
scripts/pod.sh b300 up configs/pipelines/dsv4-tok.toml
python3 scripts/board.py --watch 60                 # poll; export steps need the Pro server DOWN, decode needs it UP
scripts/pod.sh b300 plots configs/pipelines/dsv4-tok.toml
```
* **Data.** Pins `generic-mix-v4-dsv4` and `generic-selfstudy-v4-dsv4` are built on the b300's hot disk. The vLLM
  heads for Pro exist from the smoke.
* **Disk** (b300: 2.0 TB, **96 GB free today**).
  * Weights on the hot disk: Pro 865 GB (806 GiB), Flash 160 GB, Hy3 598 GB, GLM-4.7-Flash 62 GB. GLM-5.3 is no
    longer on the disk; bringing it back would cost about 750 GB more.
  * The run needs:
    * receiver-target scratch: 0.65 GB/doc x 232 ≈ 150 GB (about 0.27 GB/doc, ≈ 63 GB, once the states are dropped: computed, not measured);
    * stage-2 SlotStore: about 380 GB if compact (check 5);
    * export files: about 0.33 GB per 32k prefix, deleted once decoded.
  * Total ≈ 550-650 GB, so **Hy3 (598 GB) must leave the hot disk** (the user's call). Old maps / resume
    (176 + 85 GB) can go through `kvt gc`.
  * GLM-5.3 and Hy3 cannot sit beside Pro + Flash during this run.

## 6. ETA (4x B300; measured smoke rates scaled)
| step | estimate | basis |
|---|---|---|
| model loads | ~0.3 h | smoke |
| stats: Pro targets | 40 s/doc x 232 ≈ 2.6 h | smoke |
| stats: Flash + moments | 8.75 s/doc x 232 ≈ 0.6 h | smoke |
| stage 1: held-out pass + solves | ~0.5-1 h (smoke: 1,894 s) | 32 held-out docs x 50 s + 10-30 min of solves (less without states) |
| stage-2 Flash prefixes (two-phase) | ~1-4 h | not measured at 32k |
| stage 2 | **~5-33 h** | see below |
| exports (Flash, server down) | ~1-2 h | 6 s per 7k-token prefix; not measured at 32k |
| Pro server start + screen9chat n = 100 decode | 26 min + ~3-4 h | smoke rate 381 tok/s |
| **total** | **~15-48 h; ~22-31 h if stage 2 stops near 200 steps** | other steps 9.4-14.9 h |

**Stage-2 arithmetic.**
* The smoke log's "50.11 / 42.48 s/step" is a running mean since the resume, held-out checks and checkpoint saves
  included (`kvt/train/loop.py`). Steps 1-2 took 100 s (first-step warm-up included) and steps 3-4 took 70 s
  (4 x 42.48 - 2 x 50.11). Each 2-step interval is 4 train examples (eff_batch 2) plus one 4-example held-out check, so
  one train example + one held-out forward ≈ 17-25 s (17 s steady).
* The log does not split the two. With a held-out forward of about 6 s (assumed), a train example (forward + backward)
  is about 11-19 s.
* The recipe uses eff_batch 8 (about 1.5-2.5 min of training per step) plus a 120-example check every 5 steps (about
  12 min, i.e. +2.4 min per step): about 3.9-4.9 min per step. One epoch = 192 steps ≈ 12.5-16 h.
* Early stop lands at 80-400 steps, which gives about 5-6.5 h / 13-16 h / 26-33 h for 80 / 200 / 400 steps.
* These rest on 8 smoke examples; the length mix of the 1,536 + 120 may differ.
* The "~8 h/epoch" figure counts 1,280 examples of training only (1,536 at 11-19 s is 4.7-8.1 h).

**Speedups (options for the user; each beyond the first is a recipe or hardware choice):**
1. **Masked states (D85):** adapter 46.4M -> 25.0M params and no state activations; a modest per-step gain, not
   measured.
2. **Cheaper held-out checks:** every 10 steps with patience 2, or 60 held-out examples. Saves about half the check
   time (about 4 h at 200 steps, 6 h with both); selection gets noisier. Needs a decision row.
3. **Step cap of about 200** (≈ 1 epoch): bounds stage 2 at about 13-16 h.
4. **8x B300** (DP 2 x TP 4): about 2x on stats and stage 2, if such a pod is available.
5. **Code only:** HF V4 attention runs eager (the cuDNN SDPA plan fails on sm_103, and prefill chunks are 1,024). A
   fused sparse-attention path for the student forward is the largest pure speed lever; the effort is not known.

## 7. Risks
* **No quality signal yet.** The 0/5 and KL 15.1 cannot separate an injection bug from an underdetermined map. E0 and
  the anchors come before any spend.
* **HCA is data-starved.** 51,200 distinct blocks against d_in 12,288 (n/d 4.2). λ = 0.01 is absolute on the summed Gram, so the
  solve is effectively OLS.
* **The indexer is not trained in stage 2** (stage 1 fits it). At 32k it selects 12.5% of blocks: a flat mapped key gives a near-random
  selection, which stage 2 cannot fix. Measure top-k recall on 1-2 held-out 32k docs during E1.
* **Disk.** 96 GB free today; Hy3 must be evicted. A SlotStore larger than its bound fails late (the store refuses to
  overflow).
* **GPUs.** The Hy3 server and runner occupy all four B300s.
* **Stage 2 is long and uncertain** (5-33 h). The FP4-expert backward on sm_103 has run only 4 steps.
* **fp8_ds_mla has not been checked against the real CUDA insert kernel.** The A/B covers this.
* **Protocol.** Choosing (iii) would change §4 and cross-pair comparability. Masking (the recommendation) does not.
