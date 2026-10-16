# ROUND 4 — W-FIT-14B: G2n8 port, q25-14B → q25-72B (nipun) — IN PROGRESS

Owner: hog. Branch `round4-g2n8`. Host **nipun** (192.222.53.87, 4×H100-80GB). Line history:
`results/manifold-20261015/ROUND2-14B.md` (champion r64+anc1024 = .767/.713, capacity saturated at
r64 on the OLD recipe), `results/round3-20261016/ROUND3-WA2.md` (AA distill falsified; round-3 best
pooled .740). Target: **pooled > .794 vs 32B native** (dominance bar; 32B native TTFT class 5805 ms,
our measured pipeline 3530/4448 ms — real headroom).

## Status (2026-10-16, pre-fit staging — blocked on W-DATA corpus)

- [x] 14B weights on nipun: already present, **pinned rev `cf98f3b3…` verified** against
  `kvt/registry.py` (`~/hf/hub/models--Qwen--Qwen2.5-14B-Instruct`, 28 GB, 9 shards). 72B
  (136 GB, rev `495f3936…`), 3B/7B and Qwen3-1.7B also cached. GPUs idle at check time; I yield
  to seal's 72B self-study generation instance first (LOWEST fit priority).
- [x] Stage-1 ν8 memory feasibility: **ν8 is FINE, no fallback needed.**
- [x] Both configs authored (below); calib_key provisional until the generic-mix pool lands.
- [x] Branch `round4-g2n8` staged + checked out on nipun `~/kv_m1015`; **Linux CPU gate: suffstats 8/8, stage-1 path green** (see Blockers for the two integrator-side items).
- [ ] Fit rank16 → evals → (conditional) r64.

## Stage-1 memory decision: ν8 goes ahead (no ν4-mix fallback)

The prompt's concern (fp64 suffstats needed CPU at ν2, 104 GB; "at ν8 the source feature dim
doubles+") does not apply to the CURRENT stage-1 path. Since the streamed-suffstats rewrite
(`kvt/suffstats.py`), the accumulator holds the **full source Gram over ALL 48 source layers**
regardless of ν — ν only selects which sub-blocks are read off at solve time
(`MomentAccumulator.blocks` / `fit_relative_depth_base(moments=…)`). Verified by direct computation
with the shipped `MomentAccumulator.bytes_for`:

- p = 48·8·128 = 49,152 source features; q = 80·8·128 = 81,920 target features.
- K+V fp64 statistics = **104.4 GB — identical at ν2 and ν8** (the old 104 GB number WAS this).
- Peak extra: ~8.6 GB of fp64 row-chunk buffers (4096 rows) + bf16 capture memmaps (read from the
  shared store, not resident).
- Per-target-layer ν8 solve block: 8·1024 features → 0.54 GB xx block. Trivial.

Hosts: **nipun 885 GB RAM → fits with >700 GB headroom** (CPU `KVT_STAGE1_MOMENTS=force
--fit-device cpu`, same keying as the round-2/3 base caches). deepseek/yash not needed for the
solve. **No forced deviation; ν8 runs as the recipe states.**

(If the fit host were ever RAM-starved: the documented fallback was ν4-mix, but with the Gram being
ν-independent that fallback would not even save memory — only dropping source layers would.)

## Configs (recipe-as-unit; one knob, in order)

Generator: `sweeps/overrides/gen_1018_g2n8_14b.py` (constructs G2 via `kvt.generic_data.g_configs`
from `rc-3ba4e6d11ff0`, then applies the G2n8 knobs + the one declared Qwen2.5 port deviation).
**Re-run on nipun after the pool lands** — `calib_key` embeds the pool jsonl sha256 and is
PROVISIONAL below; `run_hash` is final.

| file | run_hash | store_tag | knobs |
|---|---|---|---|
| `sweeps/1018_g2n8_14b.json` | `13dcc3416a2c` | `g2n8-14b-r16` | G2n8 verbatim: ν8, generic-mix base (extra_pool cleared), stage-2 `reasoning:generic-selfstudy` policy/natural, rank 16, early-stop cap 640 (p4, every 5), lr 3e-4 constant, seed 0 |
| `sweeps/1018_g2n8_14b_r64.json` | `ae60754dca8c` | `g2n8-14b-r64` | ONLY `learned.rank` 16→64 |

Declared deviations from the lily G2n8 record (PLAN port decisions):
1. `learned.continuation` 4096→**2048** — Qwen2.5 has no thinking mode, all self-study rows
   non-thinking (their non-think median was 766; halves generation cost). PLAN decision #2,
   applied identically across all three round-4 lines.
2. Source/target = q25-14B→q25-72B, 48→80 ν8 relative-depth bands (existing machinery).
3. `store_tag` family `g2n8-*` (round-4 discipline: no 1013-slot collisions; also avoids the
   round-2 rc-collision gotcha by construction).

**Order of operations (integrator's recipe-as-unit rule):** run rank16 VERBATIM first, even though
round-2 says r64 was the 14B optimum — that evidence is conditioned on the OLD FineWeb base +
L1024 distill (and round-2 also showed rank gains do NOT extrapolate across recipes: r128 lost).
r64 fires only if rank16 lands close to the .794 bar.

## Run plan (once round4-g2n8 CPU-green + seal's corpus committed + nipun free)

1. Rsync branch to nipun, re-run config generator (final calib_key), build/receive pool + selfstudy
   corpus per W-DATA's manifest (sha256-verify).
2. Fit `1018_g2n8_14b.json`: stage-1 CPU-keyed moments (104 GB, ~fits trivially), stage-2 distill
   on 72B sharded cuda:0-2 + 14B source cuda:3 (or per seal's layout when the gen instance frees).
3. Evals, letters n=150, ctx split, seed 0, `tools/anchor_eval.py`, per-row mapper_digest checks:
   - m=0, m=1024, **m=1024+sink1** (round-2 said sink1 HURTS 14B QuALITY on the old mapper —
     re-test: the interaction may flip on the new map, cf. W5-diag position-0 pathology).
   - Benches: quality_d50q10, contractnli_d50q10, longhealth_test, bamboo (LongHealth recovery =
     coverage-hypothesis prize; our round-3 longhealth was .550 "transfer-fails-format").
4. If pooled ≥ .77 at the best deployable point → n=300 + `tools/dominance_stats.py` vs committed
   full-n 32B-native rows → verdict. If close to .794 → fire r64 (one knob).
5. TTFT re-measure m0/m1024 on the H100 timing host (ν8 map cost is ~4× the ν2 apply FLOPs —
   budget check vs the 5805 ms class; our ν2 line measured 3530/4448 ms).

## Blockers / notes

- BLOCKED on: (a) stallion's round4-g2n8 CPU tests green. **Linux gate on nipun (my fit host): tests/kvt 564 passed / 3 failed** — 2 are test-ordering pollution (pass in isolation); the real one is `test_qmsum_gen.py::test_task_configs_thinking_off_and_1013_unchanged` (missing `sweeps/1013_task_bcb_ridge.json`, absent on BOTH parents — integrator-side test/data mismatch, not on my stage-1 path). `test_suffstats.py` 8/8 PASS on Linux; the macOS failure is an arm64 tolerance issue, confirmed identical on both parents by stallion. (b) seal's
  generic-mix pool + selfstudy-q25 corpus + 72B generation (nipun may serve a gen shard first).
- The eval-overlap decontamination extension to our letters benches (PLAN decision #4) is on
  W-INT/W-DATA; I verify the pool sidecar's drop counts before fitting.
