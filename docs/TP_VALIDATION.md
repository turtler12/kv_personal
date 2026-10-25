# TP validation on GPU (GQA stack: Qwen3, Mistral), 2026-10-22

Pod: 4x H200 141 GB, NVLink all-to-all (213.181.111.140). Code: branch `tp` worktree at `9e9a8dcf` plus the other
agents' uncommitted edits of the night (synced per run by `podtest.sh`): a snapshot of a moving tree.
Script: `tests/tp/gpu_validate.py` (`run` / `compare` / `evalcmp` / `stage2`; usage in its docstring). Every GPU run
held `/root/gpu.lock`; private dirs only (`/root/kvt-test/tp-val`, `KVT_DURABLE` a private seeded copy; nothing written
to `/workspace`). TP1 = today's path (one device, or the byte-balanced layer split for the 128B).

## Bugs and caveats first

1. **`kvt perf` under torchrun hands stage 1 the rank-LOCAL receiver CacheSpec** (`kvt/perf.py`
   `Perf._stage1_context`, lines 204-206: `routing(..., self.tgt.cache)` and `Stage1Context(tgt_cache=self.tgt.cache)`).
   Under TP `self.tgt.cache` has the local heads only, while the stage-1 captures are gathered to whole heads
   (`kvt.stats.capture` uses `full_cache`), so `kvt perf --stage stage1|stage2` under torchrun fails (repro below).
   `kvt fit` is not affected (it builds the CacheSpecs from the config, `kvt/fit.py:275`). Fix: use
   `kvt.stats.gather.full_cache(self.tgt)` for both. All stage-2 numbers below ran with the local workaround
   `gpu_validate.py stage2 --whole-tgt-cache` (it wraps `Stage1Context` with `full_cache`; a no-op at TP1).
   Repro (4x H200 pod): `torchrun --nproc-per-node 2 tests/tp/gpu_validate.py stage2 --pair qwen3-1.7b__qwen3-32b
   --map sup1k --steps 2` (no `--whole-tgt-cache`) -> `perf.py:225 stage2 -> perf.py:139 stage1 ->
   reldepth_ridge.py:289 fit -> nrmse.py:151 heldout_pass -> nrmse.py:119 _accumulate`: `RuntimeError: shape
   '[4096, 512]' is invalid for input of size 4194304` (local K width 4 heads x 128 vs the gathered 8 x 128).
2. **The engine's KV pool can be sized larger than the free memory (Mistral-128B TP2 on H200 does not run;
   the 4-GPU layer split needs `expandable_segments`).** Memory probe, TP2 rank after loading the 128B
   (`expandable_segments:True`): allocated 119.47 GiB, free 17.16 GiB; after `fuse_qkv` (which
   `GqaDecodeState.__init__` runs AFTER `_open` has sized the pool) reserved jumps 121.1 -> 133.8 GiB and free drops
   to 4.53 GiB (the fused-weight copies leave ~12.6 GiB cached); after `empty_cache` free = 16.43 GiB, yet
   `kv_budget_bytes` for 32 rows = **16.90 GiB > free**: `room_bytes` = 0.9 x (free + reserved-but-unallocated) and
   the 10% headroom (1.9 GiB here) does not cover the reserved part that cannot be returned plus graph / workspace
   memory. Result: `TP2 run` dies in `_open` both attempts ("Tried to allocate 198.00 MiB ... 83.06 MiB free",
   787 pages; the retry re-sizes to the same pages), with and without `expandable_segments`. The TP1 layer split
   over 4 H200 died the same way with the default allocator ("Tried to allocate 3.12 GiB ... 8.63 GiB reserved but
   unallocated", 6392 pages, `kvt/models/gqa_decode.py:233`) and runs with `expandable_segments:True`. TP4 and the
   Qwen runs have tens of GiB spare, so the overshoot never shows. Fix (DECODE owner, `kvt/engine/padded.py` /
   `kvt/models/gqa_decode.py`): run `fuse_qkv` before `_pool` sizes the pool (or at adapter load), `empty_cache`
   before sizing, size from the free memory with an absolute reserve (a few GiB for graphs / NCCL / workspaces),
   and on the OOM retry shrink the pages (e.g. halve) instead of re-sizing to the same number; consider setting
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the step launcher. Matters for tomorrow: GLM-5.3 at
   TP8 on H200 / TP4 on B300 is weight-heavy per GPU, exactly this regime.
3. **A TP eval step can exit 1 AFTER writing its result: other ranks create CUDA contexts on every GPU at
   release.** `torchrun --nproc-per-node 4 -m kvt step eval-ministral-3b__mistral-128b/map:sup1k_nu16/quality@off/
   screen`: the result was written and pushed ("push: 1 files", all 100 rows; accuracy within CI of stored, section
   3), then ranks 1-3 died in `kvt/pipeline/steps.py:909 run_step -> release_arm (:426) -> kvt/stats/capture.py:301
   free_device_memory -> kvt/models/placement.py:599 sync_all -> torch.cuda.synchronize(i)` with `CUDA error: out
   of memory`: `sync_all()` without devices loops over `range(torch.cuda.device_count())`, i.e. every visible GPU,
   so each rank opens a context on the other ranks' (full) GPUs. The step reports rc 1, so the runner marks it
   failed and retries (the math500 map step and the runner's native TP4 step got through: it is racy). Fix:
   under TP `sync_all()` / `free_device_memory()` should synchronize only `tp.device()` (or only devices that
   already have a context); owners CORE (`placement.sync_all`) or TRAIN (`stats.capture.free_device_memory`).
4. **CUDA graphs under TP: no FALLBACK anywhere** (Qwen3-8B TP2/TP4, Mistral-128B TP4: `graphs: 1`, the kernel report
   has no failing check). The layer split runs eager (`graphs: 0`, by design for multi-device layer splits).
5. **bf16 KL target "< 1e-3" is at the bf16 noise floor, not above it.** Qwen3-8B TP2 vs TP1: mean 9.8e-4, max
   2.1e-3; TP4: 1.4e-3 / 3.8e-3. But TP1 bf16 itself is 4.7e-4 / 1.1e-3 from the fp32 model, and TP2 / TP4 bf16 are
   as close to fp32 as TP1 is (3.1e-4 / 7.2e-4, 5.2e-4 / 1.5e-3); in fp32 the sharded model equals TP1 to KL ~1e-8.
   So the sharding is exact; the TPN-vs-TP1 bf16 KL is two independent bf16 roundings. Not a bug.
6. Generation text differs between any two runs of a generate eval (TP1 rerun vs the stored ladder: 11-12% of
   math500 texts identical), so TP2 math500 accuracy vs stored is noise-limited; TP2 vs a same-night TP1 rerun is
   the fair test (within CI, below).

## 1. Qwen3-8B: TP1 / TP2 / TP4 (torchrun), bf16, CUDA graphs on

8 fixed prompts (`gpu_validate.PROMPTS`): last-token logits from one forward; greedy 64 tokens through
`kvt.engine.padded.PaddedEngine` (stop ids off); decode = 32 rows x 512-token random prompts x 256 new tokens, timed
after one warm-up call. Run-to-run: TP1, TP2 and TP4 each reproduce their own logits and greedy tokens bit-exactly.

| | TP1 | TP2 | TP4 |
|---|---|---|---|
| KL(TP1 ‖ TPN) last token, mean / max over 8 | 0 | 9.8e-4 / 2.1e-3 | 1.4e-3 / 3.8e-3 |
| KL(fp32 TP1 ‖ bf16 TPN), mean / max | 4.7e-4 / 1.1e-3 | 3.1e-4 / 7.2e-4 | 5.2e-4 / 1.5e-3 |
| KL(fp32 TP1 ‖ fp32 TPN), max | 0 | 3e-8 | 9e-8 |
| top-1 agreement vs TP1 (forward) | 8/8 | 8/8 | 7/8 |
| greedy agreement length (of 64) | 64 x8 | 64,64,64,64,**0**,64,64,41 | 64,64,54,64,64,64,15,64 |
| stage-1 capture (gathered K / V) rel err vs fp32 TP1, mean / max | 0.6 / 0.9 %, 1.0 / 1.3 % | 0.6 / 0.9 %, 1.0 / 1.4 % | 0.7 / 1.0 %, 1.1 / 1.5 % |
| same, fp32 TPN vs fp32 TP1 | 0 | 6.6e-5 / 1.0e-4 | 6.5e-5 / 1.1e-4 |
| weights per GPU after load (GiB) | 15.3 | 8.8 | 5.6 |
| decode tok/s, graphs (32 rows) | 3994 | 4623 | 5354 |
| decode tok/s, eager | 1133 | 740 | 789 |
| engine peak GiB / GPU (pool sized from free memory) | 127.5 | 82.1 | 42.6 |
| CUDA graph fallback | none | none | none |

The one greedy divergence at token 0 (TP2, prompt 5) is a near tie: TP1 log-probs of the top two tokens -0.884 /
-1.009 (the TP2 forward ranks them the same; the engine's prefill picked the other). Eager TP is slower than eager
TP1 (one NCCL all-reduce pair per layer per step dominates without graphs); with graphs TP2 = 1.16x, TP4 = 1.34x TP1
at 32 rows (an 8B is memory-bound on one H200; TP pays off for models that do not fit, section 3).

## 2. Qwen3-1.7B -> Qwen3-32B sup1k (map `e60bb6e4a7abb8ec`) at TP2

Evals through the real code: private pipeline (ladder-qwen1.7b reduced to the pair, arms `map:sup1k` +
`native:receiver`, `quality@off`, `arc@off`, `math500@off`, screen n = 100, `[speed] tensor_parallel = 2`). Native
arm via `kvt run --only native` (the runner launched the TP2 step itself: one process per rank, 3 evals in 276 s);
mapped arm via `torchrun --nproc-per-node 2 -m kvt step eval-...`; math500 scored by `kvt step score-...` (CPU).
Paired difference (new - ref), 95% bootstrap CI over whole documents (2000 draws).

| eval / arm | stored acc | TP2 acc | diff [95% CI] | pred agree | note |
|---|---|---|---|---|---|
| quality@off native | 0.82 | 0.82 | 0.00 [0.00, 0.00] | 1.00 | max option-mass diff 0.069 |
| quality@off map | 0.60 | 0.58 | -0.02 [-0.05, 0.00] | 0.98 | |
| arc@off native | 0.60 | 0.59 | -0.01 [-0.03, 0.00] | 0.99 | |
| arc@off map | 0.47 | 0.49 | +0.02 [0.00, +0.05] | 0.98 | |
| math500@off native | 0.86 | 0.84 | -0.02 [-0.08, +0.03] | | text identical 5% |
| math500@off map | 0.75 | 0.83 | +0.08 [+0.01, +0.16] | | text identical 4% |

math500 map is just outside the CI vs the stored result, so both math500 arms were re-run at TP1 on the same pod
(same private pipeline with `tensor_parallel = "off"`):

| math500@off | stored | TP1 rerun | TP2 | stored -> TP1 rerun | TP1 rerun -> TP2 |
|---|---|---|---|---|---|
| native | 0.86 | 0.85 | 0.84 | -0.01 [-0.08, +0.05] | -0.01 [-0.06, +0.04] |
| map | 0.75 | 0.78 | 0.83 | +0.03 [-0.02, +0.09] | +0.05 [-0.02, +0.12] |

TP2 is within the paired CI of the same-night TP1 rerun on every arm; the stored math500 map result drifts by itself
on a rerun (long greedy generations change text with batch composition / kernels). Choice evals (quality, arc) pick
the same option on 98-100% of items.

### Stage 2, 20 steps, TP2 vs TP1 (`gpu_validate.py stage2` = `kvt.perf.Perf.stage2`, workaround of bug 1)

From the stored sup1k map (`--base-map`; synthetic examples of the pair's recipe, 16 train / 8 held-out, eff batch 8;
held-out KL = the stage-2 early-stop metric):

| run | held-out KL step 0 / 10 / 20 | s/step | peak GiB/GPU |
|---|---|---|---|
| TP1, recompute off | 0.98580 / 0.07973 / 0.05876 | 5.57 | 112.6 |
| TP2, recompute off | 0.98624 / 0.07910 / 0.05859 | 3.51 | 96.0 |
| TP1, recompute on | 0.98580 / 0.07961 / 0.05885 | 6.93 | 89.8 |
| TP2, recompute on | 0.98637 / 0.07934 / 0.05860 | 5.30 | 57.1 |

TP2 tracks TP1 within 0.0007 held-out KL at every check (<= 0.8% relative; step 0, a forward only, differs by
4-6e-4 = the bf16 TP rounding of section 1; the TP1 recompute on / off pair differs by <= 1.2e-4). Train losses agree
to <= 0.0005. TP2 is 1.59x (recompute off) / 1.31x (on) faster per step and needs 15-36% less memory per GPU.

From kvt.perf's own synthetic stage 1 (2 random-token docs; a degenerate map, held-out NRMSE v ~ 126, KL ~ 6.9, so
the KL there is ill-conditioned and only the s/step is informative): TP1 5.86 s/step (recompute off, peak 112 GiB) /
7.19 (on, 90 GiB); TP2 3.37-4.09 (off, 86 GiB) / 5.59-5.70 (on, 58 GiB). A fresh TP2 stage-1 capture of those docs
gives receiver slots within 1.0% mean / 1.9% max relative error of TP1's (bf16 noise; source slots identical; TP2
reruns bit-identical), and the slot-cache keys are the same at TP1 and TP2 (a TP2 capture is reused by TP1).

## 3. Mistral-Medium-3.5-128B (bf16 dequant, 250 GB)

Decode (same protocol as section 1; reference = TP1 layer split over 4 H200, `expandable_segments:True`, bug 2):

| | layer split (4 GPUs) | TP4 | TP2 (125 GB weights / rank) |
|---|---|---|---|
| KL(layer split ‖ TPN), mean / max | 0 | 3.5e-4 / 1.4e-3 | - |
| top-1 / greedy agreement (of 64) | 8/8, 64 x8 | 8/8; 64,64,64,58,64,64,44,24 | - |
| capture K / V rel err vs layer split, mean / max | 0 | 0.8 / 1.2 %, 1.7 / 2.6 % | - |
| load s / weights GiB per GPU | 59.9 / 57.2 (GPU 0) | 45.9 / 62.8 | - |
| decode tok/s, 32 rows, graphs | 303.6 (eager: graphs off on a split) | **845.9** | OOM at the pool (bug 2) |
| decode tok/s, eager | 303.6 | 337.5 | |
| CUDA graph fallback | - | none | - |

Stage 2, 10 steps (`gpu_validate.py stage2`, kvt.perf synthetic stage 1 on 2 docs, recompute off as resolved):

| | layer split (pair layout: 3 GPUs) | TP4 (4 GPUs) |
|---|---|---|
| held-out KL step 0 / 5 / 10 | 0.9527 / 0.6704 / 0.5200 | 0.9343 / 0.6526 / 0.5123 |
| s/step | 20.30 | **9.18** |
| held-out check s per example | 0.628 | 0.208 |
| peak GiB / GPU | 105.7 | 118.6 |
| load s | 52.3 | 47.1 |

(Each run did its own stage-1 capture; NRMSE k 6.02 vs 6.07, v 0.730 vs 0.730, so the step-0 KL differs by 0.02.)

Evals at TP4 through the real code (private pipeline `[speed] tensor_parallel = 4`, pair ministral-3b ->
mistral-128b, map `sup1k_nu16` = `ac02c04b2b20a7ff`, screen n = 100). Native arm: `kvt run --only native` (the runner
launched one 4-rank TP step for both evals: 541 s from the weights check to done, load included). Mapped arm:
`torchrun --nproc-per-node 4 -m kvt step eval-...` per eval (quality: result written, then rc 1 from bug 3). Result
keys are the stored ones (TP changes no key). Reference = tonight's stored results (layer split).

| eval / arm | stored acc | TP4 acc | diff [95% CI] | pred agree | text identical |
|---|---|---|---|---|---|
| quality@off native | 0.87 | 0.87 | 0.00 [0.00, 0.00] | 1.00 | (choice) max option-mass diff 0.097 |
| quality@off map | 0.69 | 0.68 | -0.01 [-0.03, 0.00] | 0.99 | (choice) max option-mass diff 0.009 |
| math500@off native | 0.92 | 0.91 | -0.01 [-0.03, 0.00] | | 26% |
| math500@off map | 0.90 | 0.90 | 0.00 [-0.04, +0.04] | | 30% |

All four arms within the paired 95% CI of the stored layer-split results.

## 4. A real fit through the runner at TP2 (answers + stats + fit + eval)

Private pipelines `tpval-fit-tp2` / `tpval-fit-tp1`: pair `qwen3-1.7b__qwen3-8b`, map `smoke` (`kvlingo-smoke`: 4
stage-1 docs x 2k, 12 answer rows, 8 stage-2 examples, 4 steps), arm `map:smoke` on `arc@off` n = 10;
`tensor_parallel = 2` vs `"off"`, fresh private hot / durable each, both runners in parallel (meant as GPUs 0-1 /
2-3; the runner then ignored its own `CUDA_VISIBLE_DEVICES`, so both shared physical GPUs 0-1: fixed in round 1,
`runner.visible_devices`).

| step | TP2 (one torchrun step on 2 GPUs) | TP1 |
|---|---|---|
| answers (12 rows) | 57 s, rc 0 | 52 s, rc 0 |
| stats (stage-1 capture + moments) | 50 s, rc 0 | 52 s, rc 0 |
| fit (stage 1 + stage 2) | 92 s, rc 0 | 86 s, rc 0 |
| eval map:smoke arc@off n = 10 | 41 s, rc 0 | 40 s, rc 0 |
| stats key / map key | `6bd719ecefea013a` / `bc53bf903976555f` | identical |
| stage-1 held-out NRMSE k / v | 3.12 / 169.1 | 3.20 / 166.7 |
| stage-2 held-out KL step 0 / 2 / 4 | 18.614 / 18.626 / 18.616 | 17.559 / 17.727 / 17.559 |

The whole production path runs at TP2 (runner -> torchrun -> rank 0 writes; keys unchanged). Stage-1 moments: the
source's (`G`, `xs`) are bitwise equal; the receiver's differ by k `ys` 5.6e-4 / `C` 6.1e-4 / `yy_diag` 4.7e-5 and v
`ys` 0.86% / `C` 2.1% / `yy_diag` 0.53% (relative norm). The bf16 noise floor of such sums, from section 1's
captures (Qwen3-8B, 1024 tokens; sums over tokens, all layers):

| moment of the captured slots | bf16 TP1 vs fp32 TP1 | bf16 TP2 vs bf16 TP1 | bf16 TP4 vs fp32 TP1 | fp32 TP2 vs fp32 TP1 |
|---|---|---|---|---|
| k: sum y / sum y^2 / sum y y^T | 8.0e-4 / 1.6e-4 / 2.5e-4 | 7.7e-4 / 5.7e-5 / 2.1e-4 | 1.3e-3 / 2.1e-4 / 4.2e-4 | 2e-6 / 1e-6 / 2e-6 |
| v: sum y / sum y^2 / sum y y^T | 3.2e-3 / 1.7e-3 / 4.7e-3 | 3.2e-3 / 9.1e-4 / 4.9e-3 | 5.7e-3 / 1.5e-3 / 7.2e-3 | 7e-6 / 9e-6 / 2.3e-5 |

So TP moves the moments by what bf16 rounding moves them anyway (fp32 TP = fp32 TP1). The smoke maps themselves
differ by ~100% relative norm (v layers 28-34 up to 125%) and their held-out KL by 6%: the smoke recipe's solve is
degenerate (held-out NRMSE 87-169, i.e. worse than predicting zero) and amplifies any perturbation; it is a code-path
smoke, not a numerics test. The arc results differ in key (`b3db0893e0b4a3cc` vs `12ec923cb6edd1d5`) only because the
key carries the map's digest, as for any refit (GPU fits are not bitwise reproducible, CLAUDE.md section 9).

## Speed summary (4x H200)

| | today's path | TP | speedup |
|---|---|---|---|
| Qwen3-8B decode, 32 rows, graphs | 3994 tok/s (1 GPU) | 4623 (TP2) / 5354 (TP4) | 1.16x / 1.34x |
| Qwen3-32B stage 2 (from sup1k), recompute off / on | 5.57 / 6.93 s/step (1 GPU) | 3.51 / 5.30 (TP2) | 1.59x / 1.31x |
| Mistral-128B decode, 32 rows | 303.6 tok/s (layer split 4, eager) | 845.9 (TP4, graphs) | 2.79x |
| Mistral-128B stage 2 | 20.30 s/step (layer split 3) | 9.18 (TP4) | 2.21x |

## Reproduce

All on the pod under `flock /root/gpu.lock`, from a `podtest.sh` dir (`KVT_HOT` / `KVT_DURABLE` private):

```
python tests/tp/gpu_validate.py run --model qwen3-8b --out $O --eager-too            # TP1
torchrun --nproc-per-node 2 tests/tp/gpu_validate.py run --model qwen3-8b --out $O   # TP2 (4: TP4)
python tests/tp/gpu_validate.py run --model qwen3-8b --out $O --dtype float32 --logits-only   # fp32 reference
python tests/tp/gpu_validate.py compare --out $O                                       # KL / greedy / capture
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python tests/tp/gpu_validate.py run --model mistral-128b \
    --out $M --layer-split; python tests/tp/gpu_validate.py compare --out $M --ref tp1-layersplit4.pt
torchrun --nproc-per-node 2 tests/tp/gpu_validate.py stage2 --pair qwen3-1.7b__qwen3-32b --map sup1k --steps 20 \
    --whole-tgt-cache --recompute off --base-map <hot>/maps/qwen3-1.7b__qwen3-32b/e60bb6e4a7abb8ec/map.safetensors
python tests/tp/gpu_validate.py evalcmp --label x --ref <stored>.jsonl --new <new>.jsonl \
    [--ref-scores <stored>.scores/math500@v1.jsonl --new-scores <new>.scores/math500@v1.jsonl]
python -m kvt run P --only native        # evals: a private pipeline P with [speed] tensor_parallel = N
python -m torch.distributed.run --standalone --nproc-per-node N -m kvt step "eval-<pair>/map:<m>/<eval>/screen" --pipeline P
python -m kvt run P                      # section 4: the whole DAG (answers, stats, fit, eval) through the runner
```

## 5. `NCCL_GRAPH_MIXING_SUPPORT=0` in rank processes (round-1 fixer, 2026-10-22)

`kvt.dist.group` now starts every NCCL rank with `NCCL_GRAPH_MIXING_SUPPORT=0` (perf scout: the GPU sat idle ~54 us
before each attention-side all-reduce inside the decode graph) and settles an outstanding graph before the next eager
collective. Same code, A/B by the variable (`=1` = the old NCCL behaviour), `tests/tp/perf_scout.py`, 32 rows x 512
prompt x 256 greedy tokens unless noted, one load per run, `expandable_segments:True`, under the GPU lock:

| model / degree | graph replay GPU ms, median: before / after | decode tok/s (wall, host incl.): before / after | tokens |
|---|---|---|---|
| Mistral-128B TP4 | 29.34 / 24.54 (1.20x) | 707.3 / 814.2 (1.15x) | sha equal |
| Qwen3-32B TP2 | 15.77 / 13.06 (1.21x) | 1446.1 / 1674.5 (1.16x) | sha equal |
| Qwen3-32B TP2, 64 x 1024 + 512 | 18.27 / 15.57 (1.17x) | 2991.8 / 3424.7 (1.14x) | sha equal |

Graph launch (host) drops from 0.35-0.55 ms to 0.015-0.018 ms. Mid-decode refills with graphs (`tests/tp/
refill_check.py`: Qwen3-8B, 24 rows of different budgets on 8 fixed slots, so queued rows are prefilled eagerly while
graphs replay): no hang; greedy and sampled tokens bitwise equal between `=1` and `=0` at TP2 and at TP4; engine wall
2.98 -> 2.55 s (TP2) and 2.71 -> 2.32 s (TP4) for 3189 tokens.

## 6. Stage 2 without cuDNN on one-off lengths; hand-run commands under TP (round-2 fixer, 2026-10-22)

**cuDNN SDPA plan build.** cuDNN builds a new execution plan for every new sequence length (~0.5 s of host time per
forward on H200, one per forward since all layers share the shape). Stage 2's single-sequence teacher prefills
(prefix + continuation) and single-example source prefills each have a length that is seen once, so each paid the full
build (perf scout, `docs/perf_logs/tp-perf2/`). Now `kvt.models.base.sdpa_no_cudnn()` (a contextvar read by
`sdpa_first`) drops cuDNN from the priority list (flash, mem-efficient, math, in that order) around
`PairObjective._teacher_forward` and the `len(exs) == 1` path of `PairObjective.source` (`kvt/train/batching.py`).
Stage-1 capture at a fixed context and evals keep cuDNN: their shapes repeat, so the plan is cached. Only the kernel
changes: the same causal softmax with another tiling, and both backends pass `_check_sdpa`. No key changes.

`tests/tp/perf_stage2.py` (`--keep-cudnn` = BEFORE: `sdpa_no_cudnn` off) on Qwen3-1.7B -> 32B sup1k, recompute off,
n = 64 (16 held-out batches; every step computes fresh teachers, as production does). Both runs held the GPU lock in
the same session:

| TP2, 8 steps | BEFORE (cuDNN) | AFTER (flash) |
|---|---|---|
| steps without a held-out check, s | 9.37, 10.26, 9.05, 10.34, 9.74 (mean 9.75) | 6.02, 7.01, 5.77, 7.07, 6.35 (mean 6.44): **1.51x** |
| first held-out check (it computes the held-out teachers), s | 32.45 | 18.99 |
| teacher phase total, s | 82.6 over 160 calls | 42.8 over 128 calls |

| TP1, 5 steps | BEFORE (cuDNN) | AFTER (flash) |
|---|---|---|
| steps without a held-out check (1, 3), s | 17.04, 16.33 | 10.22, 9.59: **1.69x** |
| step with the first held-out teacher pass (2), s | 77.2 | 44.4 |
| source phase total (single-example prefills, 136 calls), s | 36.5 | 4.1 |
| teacher phase total, s | 83.3 | 55.4 |

Logs for both tables: `docs/perf_logs/tp-fix-r2/`. Neither table covers Mistral-128B TP4, which was not re-measured.
The AFTER run took its step-0 held-out KL from the BEFORE run's step-0 cache, so its first held-out teacher pass ran at
step 4 instead (step 4: 25.5 s). Its other checks are the same in both runs.

**Numerics.** TP1 with the real sup1k map (`--base-map` e60bb6e4a7abb8ec, 16 train / 8 held-out, recompute off, as in
section 2) AFTER: held-out KL at steps 0 / 5 / 10 was 0.98487 / 0.09846 / 0.07903 at 5.47 s/step. Section 2's cuDNN
runs gave TP1 0.98580 / - / 0.07973 at 5.57 s/step and TP2 0.98624 / - / 0.07910. The step-0 forward differs by
9e-4 (0.09 %), the same size as the TP1-vs-TP2 bf16 difference.

**Hand-run commands** (`kvt/cli.py`; CPU tests in `tests/tp/test_cli_launch.py`). The breaker (round 2) found that
`kvt fit --stage1-only` (the nu sweep) and the hand-run `kvt step` and `kvt answers|fit|eval|score P` ran a
TP-planned step on the layer split, silently. Now:
- A plain `kvt step` re-plans its node and re-launches itself under torchrun when `Resources.tp` > 1, with
  `SOURCE_TP_ENV` set from the plan and the CPU threads split, as the runner does.
- `kvt answers|fit|eval|score P` run each such node as a torchrun `kvt step` child.
- `kvt fit --stage1-only` re-launches at `kvt.perf.perf_degree`, which is the training layout the DAG plans for
  stats / fit nodes. It then runs inside the group, and rank 0 alone restores the durable stats and prints.
- `--from-runner` never re-plans.
- `kvt perf` without `--map` or `--preset` is now an argparse error, not a ValueError after start-up.

GPU check of the nu sweep fix, on 4x H200 (`nu_sweep2.log`). The command was plain
`python -m kvt fit --pair ministral-3b__mistral-128b --map smoke --stage1-only --nu 4,8`, with no torchrun.
- It printed "tensor parallel 4, re-launched under torchrun" and returned rc 0 in 138 s.
- Capture of 4 docs took 3 s and the held-out pass 4 s. The breaker's layer-split run took 7 s and 8 s.
- It wrote the table under `stats/<pair>/<stats_key>/nu-sweep-*`.
- Results: nu 4 NLL 9.475 / NRMSE 3.02; nu 8 NLL 10.103 / NRMSE 156.
- The breaker's layer-split run gave nu 4 10.617 / 3.04 and nu 8 9.230 / 144.5. Four 2k docs make an ill-conditioned
  solve (an NRMSE of about 150 at nu 8), the same as the smoke-recipe caveat of section 4. So these NLLs only show that
  the run executes. They do not test equivalence between TP and the layer split. That needs a well-conditioned recipe.

## 7. GLM-4.7-Flash expert-only TP4 vs TP1; TP_RESERVE; FP8 kernel offline (tp-glmam, 2026-10-22)

Why: on 8x H200 / 8x B200 the source GLM-4.7-Flash (60 GB, 20 heads) shares each GPU with a TP 8 shard of GLM-5.3, and
20 heads do not split 8 ways. In the expert-only split (`kvt.dist.mla.mla_mode` = `"experts"`), every rank holds the
whole attention. The 64 experts and the dense MLP widths are split, with one all-reduce per block. Here it was forced
at TP 4 (`TPGLM_MODE=experts`) so it can be compared with TP 1 on one H200. Harness: `tests/tp/test_glm.py run` /
`compare`. It records the last-token logits, 32 greedy decode steps, and the RoPE-free `latent` / `rope_k` slots of a
64-token prefix. It also records the slot gradients of the continuation's next-token cross-entropy through that frozen
prefix. In expert-only mode the gradients are not summed over ranks: each rank's copy is already whole.
`grad_rank_spread` = the largest relative distance of a rank's copy from the rank mean.

| GLM-4.7-Flash, bf16, 4x H200 | TP4 expert-only | TP4 heads | noise floor: TP1, eager vs grouped_mm experts kernel | TP1 rerun |
|---|---|---|---|---|
| KL(TP1 ‖ X) last token | 2.2e-4 | 2.7e-4 | 4.0e-4 | 0 |
| top-1 equal / greedy tokens equal | yes / 8 of 32 | yes / 8 of 32 | yes / 8 of 32 | yes / 32 of 32 |
| max decode-step KL (teacher-forced while equal) | 0.032 | 0.031 | 0.030 | 0 |
| slots rel err, max over layers: latent / rope_k | 0.060 / 0.015 | 0.075 / 0.018 | 0.058 / 0.015 | 0 |
| slot-grad rel err, max over layers: latent / rope_k | 0.73 / 2.21 (layer 31) | 0.48 / 0.63 | 0.59 / 1.70 (layer 31) | 0 |
| slot-grad rel err, typical layer | 0.1-0.5 | 0.1-0.5 | 0.1-0.5 | 0 |
| grad_rank_spread | 0.0 (identical on all 4 ranks) | n/a (summed) | | |
| weights after load / peak, GB per GPU | 17.5 / 18.8 (planned 17.5) | 16.2 / 16.6 (planned 16.1) | 60.7 / 61.2 | |
| decode ms/step (1 row, eager) | 128 | 136 | 114 | |

The expert-only split is at the bf16 noise floor on every metric. The gradient outliers (rope_k, layer 31) appear in
the TP1-vs-TP1 floor too, so they are not TP. Expert-only mode is used only for inference (a SOURCE, or an eval
receiver). A training load refuses it, because the stage-2 `GradSync` would count the whole gradient `world` times.

**Plan** (`placement.TP_RESERVE` = 0.125, new). A tensor-parallel layout now leaves 12.5 % of each GPU free. The layer
split keeps `RESERVE` = 25 %, because there GPU 0 carries the source, the map and the working set next to its layers.
`"auto"` for `configs/pipelines/archive/glm.toml` (`kvt run --plan --gpus ...`, 32768 tokens, no plan errors):

| pod | train (stats, nu sweep, fit) | infer (map evals) |
|---|---|---|
| 8x141 | TP 8, Flash expert-only; 10.4 + 98.3 + 11.1 = 119.8 of 123.4 GB | TP 8, same; 116.7 GB |
| 8x180 | TP 8, Flash expert-only; 119.8 of 157.5 GB | TP 8, same |
| 4x288 | TP 4, Flash head-sharded (5 heads/rank); 16.1 + 190.8 + 11.1 = 218.0 of 252 GB | TP 4, same |

Before this change, 8x141 used the layer split (105.8 GB usable) and 4x288 used the layer split for the fit. A real
H200 reports 150.1 GB (`Gpus.detect`), so a pod plans with 131.3 GB usable; the old 25 % would give 112.6, still
the layer split. The nu
sweep's degree (`kvt.perf.perf_degree`) and the rank processes' source sharding (`rank_source_tp`) match the fit on
all three pods: 8 / 8 / 4, sharded. Side effect: Mistral-128B on 8x B200 now plans TP 2 (156.3 of 157.5 GB) instead
of TP 4. `[speed] tensor_parallel = "off"` in the pair file returns the pipeline and the nu sweep to the layer split
(checked).

**FP8 kernel without the Hub.** A GLM-5.3 load registers the local `kernels-community/finegrained-fp8` snapshot:
`$KVT_FP8_KERNEL_DIR`, else the single snapshot in `$HF_HUB_CACHE` (`mla_dsa.fp8_kernel_dir`, new). It is called
from `MlaDsaAdapter.load`, which every GLM-5.3 load goes through: stats, fit, nu sweep, evals, `kvt perf`. Check:
the truncated GLM-5.3 (4 layers, FP8) loaded at TP 4 with `HF_HUB_OFFLINE=1` and `KVT_FP8_KERNEL_DIR` unset.
Results, all at the bf16 noise level:
- Fresh TP 1 vs TP 4: KL 5.0e-4, top-1 equal. Slots rel err 1.1 % latent / 0.4 % rope_k. Slot gradients 1.7 % / 2.2 %.
  Peak 7.2 GB per GPU vs 21.3 GB at TP 1.
- TP 1 vs TP 2: KL 5.2e-4, slots 1.1 % / 0.4 %, gradients 1.0 % / 1.6 %.
- TP 2 vs TP 4: KL 5.3e-4.
- Greedy tokens agree on only 1-7 of 32. The 4-layer cut's logits are nearly flat (entropy 10.6 nats, top-1 p =
  0.0024), so top-1 ties flip; this is not TP.
- The builder's older TP 1 file (`tp-glm/out/g1.pt`) differs by KL 0.040 from today's TP 1 of the same checkpoint. So
  the code changed in between, at TP 1 as well. Compare only runs of one code version.

**The real `kvt perf` nu-sweep path with an expert-only source.** The morning smoke command was run with three
pod-only edits: the 4-layer GLM-5.3 cut as the `glm5.3` model, `[speed] tensor_parallel = 4` in the pair, and a hook
forcing `mla_mode` to `"experts"` for `glm4_moe_lite` only. The run also set `KVT_TP_SOURCE_SHARDED=1` and
`HF_HUB_OFFLINE=1`, and left `KVT_FP8_KERNEL_DIR` unset. Command: `python -m kvt perf --pair glm4.7-flash__glm5.3
--map sup1k --stage nu --nu 4,8 --n 4`. Results:
- rc 0. It re-launched at TP 4, and the hook fired on all 4 ranks.
- Load 57 s. Capture + moments 32.0 s per 32768-token doc. The sweep (2 solves + the held-out NLL pass) took 14.2 s.
- Peak 47.1 GiB per GPU, over 24.5 GB of weights.
- The NLL / NRMSE of 4 synthetic docs are not meaningful.

## 8. Stage-1 capture: split source prefills; held-out NLL under TP (round-3 fixer, 2026-10-22)

`capture.Lookup.slots_split` (docs/TP.md, TRAIN+CAPTURE): beside a head-sharded receiver, the replicated source's
slot-cache misses are prefilled once per group of N docs, rank i taking the i-th, and broadcast. Measured with
`tests/tp/perf_stage1.py --pair qwen3-1.7b__qwen3-32b --map sup1k --no-timers` (32k docs, stride 16, every doc a
miss, 4x H200; BEFORE = the previous `capture.py`; logs on the pod in `/root/tp-fix-r3-logs`):

| degree | docs | BEFORE s/doc | AFTER s/doc | speedup | moments sha256 (BEFORE = AFTER) | peak GiB |
|---|---|---|---|---|---|---|
| TP2 | 8 | 3.485 | 3.288 | 1.06x | `3e4a575f24546cfd` | 84.2 -> 84.4 |
| TP4 | 12 | 2.202 | 1.903 | 1.16x | `20f038432432ca0f` | 69.5 -> 70.2 |

The moments are bitwise equal (sha of every moment tensor), as on CPU (`test_capture_and_hooks_tp_equal_tp1`: split vs
`KVT_TP_SPLIT_SOURCE=0` with `torch.equal`). No gain when the source is itself sharded (GLM Flash).

Round-3 breaker, rwridge_smoke picking k = 1 at TP2 vs k = 4 at TP1: the held-out pass itself (NRMSE + the k rule's
boundary NLL through the sharded mapped cache) is exact under TP for FIXED maps (`test_heldout_pass_tp_equals_tp1`,
TP2 / TP4 vs TP1 at 1e-5, fp32 CPU). The flip comes from the smoke fit (2 docs x 2k; k = 1 has a held-out NRMSE of
1.39, worse than predicting the mean), which amplifies the bf16 receiver rounding, as in section 4. (A GQA-MoE expert-parallel capture check stood here; that path and its model family were
removed 2026-10-23, docs/MIGRATION.md.)

Round-9 fixer (12:45-12:49 UTC, 4x H200): the Qwen3.5 pair's stage-1 pin `generic-mix-v1-qwen3.5` was missing from
durable (the breaker's restore failure); it is built on CPU in < 1 min by `python -m kvt.data.pool build
generic-mix-v1-qwen3.5 --rule generic-mix-v1 --cache-dir /dev/shm/hf-hub` (file sha256 efb5073f...9901f0e, 240 docs; kept at
`/root/kvt-test/tp-fix-r9-keep/data/`, to be pushed to `/workspace/kvt/data` by the lead) and a missing pool pin now
names that command. On it, Qwen3.5 0.8B -> 4B stage-1 capture at TP2 (3 docs x 32k, stride 16, sup1k): split source
1.75 s/doc, `KVT_TP_SPLIT_SOURCE=0` 3.41 s/doc, moments_sha ffadb9d2ce9df8b4 identical (bitwise). Note: the 0.8B's
DeltaNet runs transformers' reference `chunk_gated_delta_rule` (flash-linear-attention not installed in the venv).

Round-10 fixer (13:38-13:58 UTC, 4x H200, ministral-3b -> Mistral-128B sup1k at TP4, `tests/tp/_brk10_long.py
--steps cap:L`): the breaker's 64k stage-1 OOM without `expandable_segments` (8.94 GiB fp32 `C` product beside 69 GiB
of weights + ~50 GiB of fp64 sums + the prefill's fragmented blocks; `empty_cache` cannot help, the allocator already
releases free segments before it raises) is fixed by `moments.product_columns`: when the sums plus the largest whole
product exceed 0.8 x free GPU memory (agreed over ranks), `G` / `C` run in 2 GiB column blocks (19456 columns here).
Bitwise: 2k moments_sha 3948b5bbc40cddf3 = the breaker's whole-product run; 64k under `expandable_segments`
662fa9d7f2f4d2c5 blocked = whole (peak 124.6 vs 128.4 GiB). Without `expandable_segments` (the old OOM) 64k passes
(664517e2ca1dfaa5, 124.6-125.7 GiB) and 128k passes (f882cbafc8903cec, capture 57 s, peak 130.1 GiB), all ranks equal.
The 64k sha differs between allocator settings because `capture_chunk` sizes the prefill from available memory
(float noise, pre-existing). An OOM on the split-source owner rank is a crash of the group, not a hang: under TP
`kvt/pipeline/steps.py` re-raises every step exception (torchrun tears the ranks down) and the runner halves knobs
per process.
