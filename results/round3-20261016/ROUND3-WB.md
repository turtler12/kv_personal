# Round 3 — W-B: transfer-pipeline TTFT engineering (2026-10-16)

Host hannah (4×H100, `KVT_SHARD="q25-72B=cuda:0,1,2"`, driver cuda:3), branch
`manifold-1015`. Goal: cut the ~770ms of 7B→72B pipeline overhead
(2223ms transfer vs 1453ms native-7B prefill @32k) toward ≤450ms.
**Result: overhead 770 → 266ms (−65%), with bitwise-identical logits.**

## Headline (p50 @32k, 10 reps / 3 warmups, same protocol + host class as TTFT-MEASURED.md)

| arm | before (1016) | after | Δ | speedup vs 72B native (12124/12120) |
|---|---|---|---|---|
| 7B ν4, m=0 | 2223 | **1706** | −517 | 5.46× → **7.11×** |
| 7B ν4, m=1024 (anchor) | 3224 | **2720** | −504 | 3.76× → **4.46×** |
| 14B r64, m=0 | 4003 | **3530** | −473 | 3.03× → **3.43×** |
| 14B r64, m=1024 | 4914 | **4448** | −466 | 2.47× → **2.73×** |

Overhead accounting (7B, m=0): e2e 1706 − A prefill 1440 = **266ms**
(was 770ms; target was ≤450, stretch ~450→“real margin”).
Frontier impact: **7B ν4 + anc1k now sits at ~2720ms** — 547ms LEFT of 14B
native (3267ms); the dominance condition for the 7B line is now quality-only.
14B r64 + anc1k at 4448ms is 1.36s inside 32B native (5805ms).

Raw: `raw/ttft-optimized-q25-{7B,14B}.json` (e2e, no phase syncs),
`raw/phase-breakdown-q25-{7B,14B}-{unpacked,packed,packed-opt}.json`.

## Step 1 — instrument first: per-phase breakdown (committed before optimizing)

`tools/ttft_bench.py --phases` (new flag) + `kvt.timing.PhaseTimer` (new), CUDA-synced
per-phase ms. p50 of 5 reps, @32k m=0, `--skip-native`:

| phase (ms) | 7B unpacked (status quo) | 7B packed | 7B packed+opt | 14B unpacked | 14B packed+opt |
|---|---|---|---|---|---|
| A_prefill | 1441 | 1441 | 1440 | 3231 | 3230 |
| transfer (A→B H2D) | 6 | 6 | 6 | 18 | 18 |
| strip (RoPE⁻¹) | — (in map) | 7 | 7 | — | 22 |
| map (linear) | 655 (incl. strip+reapply) | 361 | **92** | 624 | **98** |
| reapply (RoPE) | — (in map) | 41 | 44 | — | 44 |
| per_layer_moves | 21 | 21 | 21 | 21 | 21 |
| B_decode (1 tok / run_on_prefix) | 96 | 96 | 96 | 96 | 96 |
| **e2e (unsynced run)** | **2218** | **1973** | **1706** | **3990** | **3530** |

The breakdown decided everything: A prefill and B decode are irreducible floor
(1441 + 96 + 6 ≈ 1543ms); the map phase was 85% of the removable overhead.

## Step 2 — what was wrong and what changed (all in `kvt/arm.py` + `kvt/mapper.py`)

The eval/bench path (`bridge_cache`) used the UNPACKED per-target-layer loop
(`map_source_cache_to_target_cache`), which per call:
1. re-staged every LinearHeadMap's weights/means with `torch.stack` (torch.as_tensor
   from CPU → H2D + stack, per target layer, per document);
2. RoPE-stripped the SAME source layer once per target layer that selected it
   (ν4/k-selected maps reuse source layers heavily: 80 target layers × k=1..4);
3. recomputed cos/sin angles inside every strip/apply call.

Changes (packed fast path, `KVT_PACKED=1` default, `=0` restores the old path):
- `bridge_cache` now prepacks the mapper once per (artifact, device, dtype) via
  `pack_linear_mapper` and maps with `map_source_cache_to_target_cache_packed`
  (2218 → 1973ms).
- cos/sin computed ONCE per bridge and reused for all 28/48 strips + 80 applies;
  each source layer stripped exactly once (`_mapped_packed`).
- `map_source_cache_to_target_cache_packed`: each source layer flattened
  (permute+reshape, memory-bound) once per kind, not once per target layer.
- shared-x_mean centering: ridge/distill fits share one x_mean row across a layer's
  8 KV heads (verified bitwise at pack time, `_rows_identical`); centering once at
  [b,s,f] instead of broadcasting to [b,h,s,f] cuts the einsum input traffic 8×
  (1973 → 1706ms; map 361 → 92ms).
- strip+map+reapply FUSION was evaluated and **rejected**: RoPE is position-dependent
  (rotation angle θ·pos), so folding it into the position-independent linear map is
  not an exact rewrite — it would need per-position weights. Not done (exactness rule).
- H2D/compute overlap: not needed — transfer is 6ms (18ms for 14B); nothing to hide.

`key_renorm` arms keep the validated unpacked path (renorm re-applies RoPE per layer).

## Numerical-equivalence gates (before any timing entered this file)

- `tests/kvt/test_packed_bridge.py` (CPU, tiny Qwen2 pair): packed cache and
  packed-path logits **bitwise equal** (`torch.equal`) to the unpacked path, 2 docs,
  bf16 and the fp32 diagnostic; fast-path refusal for key_renorm; PhaseTimer coverage.
  8/8 green (with test_ttft_anchor.py).
- `tools/packed_equiv_gpu.py` (new) on the real pairs @32k, 2 held-out docs each:
  max|Δlogits| = **0.00000** for 7B→72B and 14B→72B, top-1 identical
  (`raw/packed-equiv-q25-{7B,14B}.json`). The packed path is exact, not approximate.
- In-run control: packed-opt A_prefill/B_decode/transfer match the unpacked run to
  ≤1ms, so the −512ms is entirely the map phase.

## Step 5 — KVT_MAP_FP32 quality check (7B ν4 champion)

TTFT cost first (measured, `raw/phase-breakdown-q25-7B-packed-fp32.json`, 5 reps):
fp32 map on the packed streaming path costs **+474ms** over bf16 — e2e **2180ms**
vs 1706ms at m=0 (map phase 622ms vs 92: fp32 doubles every tensor and the einsum
runs at fp32 throughput; the bf16 cast happens per layer on its shard device, so
per_layer_moves drops to ~1ms). Memory note: the naive monolithic fp32 cache OOMed
next to the 72B shard at 32k; the committed path streams per target layer
(`_mapped_packed_streaming`, exact-match CPU test on bf16 models).

Quality (letters n=150, ctx split, plain A→B(ctx), fp32 cache arm `+fp32map`,
`raw/eval-7b-fp32map-n150.json`):

| bench | bf16 map (round 1/2) | fp32 map | Δ |
|---|---|---|---|
| QuALITY | .680 | .680 ±.077 | 0 |
| ContractNLI | .613 | **.687 ±.073** | **+.074** |

NOT free quality (+474ms), but a real finding: the bf16 map loses ~7 ContractNLI
points to mapping precision alone (mean .647 → .683). Worth a follow-up arm:
fp32 map + anchor1k would sit at ~3194ms — still left of 14B native (3267) with
mean ≈ champion-level quality from precision alone; composing fp32 with sink1+anc1k
could be the cheapest remaining quality knob on the 7B line.

## Deliverables / commits

- `kvt/timing.py` PhaseTimer; `tools/ttft_bench.py --phases` (015c8024).
- `kvt/arm.py` packed fast path + timer plumbing (015c8024); micro-opts in
  `kvt/mapper.py` (flatten-once, shared-x_mean) (packed-opt commit).
- `tests/kvt/test_packed_bridge.py` (bitwise), `tools/packed_equiv_gpu.py` (GPU gate).
- `kvt/evaluate_benchmark.py`: `+fp32map` arm label under KVT_MAP_FP32=1.
- Raw JSONs under `results/round3-20261016/raw/` (phase breakdowns committed FIRST,
  85768b2b, before any optimization landed).

## Notes for other workers

- The packed path is on by default for every `bridge_cache` call — evals pick up the
  speed automatically; row caches are unaffected (bitwise-identical logits).
- Timing rule unchanged: frontier numbers come from runs WITHOUT `--phases`
  (phase syncs add ~10-20ms of measurement overhead to e2e).
- GPUs released between blocks; W-D evals interleaved (n=300 champion line +
  bamboo/longhealth generalization queued/ran in my gaps).
