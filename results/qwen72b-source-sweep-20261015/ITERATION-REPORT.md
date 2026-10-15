# 1015 ITERATION REPORT — improving 7B→72B and 14B→72B KV-cache transfer

Window: 2026-10-15 08:14–19:40 UTC (~11.5 h). Baseline: generic KVLingo (1013 recipe) maps from the
morning sweep. Probes: QuALITY + ContractNLI, letters, n=150, paired rows, identical across every run.
All configs/one-knob discipline per CLAUDE.md; every variant is a committed run-config on `medha-72b`;
ledger in `kl-and-probe-interim.json`; plot `frontier-quality-vs-speedup.png`.

## Final champions

| pair | config | QuALITY | ContractNLI | vs source native | vs 72B native | TTFT @32k |
|---|---|---|---|---|---|---|
| **7B→72B** | **ν=4** (band 2→4) | .680 | .687 | **beats .707/.507 on CNLI +.18, ties QuALITY** | 77% / 90% | **×5.5** (2.21 s) |
| **14B→72B** | **rank 64** (16→64) | .720 | .660 | ties CNLI (−.02), −.09 QuALITY | 82% / 86% | ×3.0 (4.0 s) |

Baselines they replaced: 7B v0 .520/.533, 14B v0 .633/.507.

**User bars:** "beat the small model's native quality" — ✅ 7B champion clears it (aggregate .684 vs .607;
CNLI by +.18). 14B champion ties CNLI but stays −.09 on QuALITY (aggregate .690 vs .744) — not cleared.
"Close to 72B native" — CNLI 86–90% for both champions; QuALITY 77–82%. Partial.

## Everything tried (17 fitted maps total today)

### 7B→72B (native .707/.533; 72B .880/.767)

| # | variant | QuALITY | CNLI | verdict |
|---|---|---|---|---|
| 0 | 1013 recipe (ν2, r16, L1024, 160 steps) | .520 | .533 | baseline |
| 1 | len4096 | .640 | .573 | ✅ +.12/+.04 |
| 2 | **ν4** | **.680** | .687 | ✅✅ champion |
| 3 | rank64 | .627 | **.720** | ✅ best CNLI of the day (94% of B) |
| 4 | len4096+ν4 | .627 | .607 | ❌ composition < either part |
| 5 | len4096+ν4+r64, 480 steps | .647 | .620 | ❌ 3× budget doesn't fix it |
| 6 | ν4+r64, 160 steps | .573 | .547 | ❌❌ worst composition |
| 7 | ν8 | .640 | .533 | ❌ band optimum is ~4 |
| 8 | ν4+r64, 640 steps (4 passes) | .593 | .567 | ❌ budget-matched, still fails |

### 14B→72B (native .807/.680)

| # | variant | QuALITY | CNLI | verdict |
|---|---|---|---|---|
| 0 | 1013 recipe | .633 | .507 | baseline |
| 1 | len4096 | .647 | .533 | ~ small gain |
| 2 | ν4 | .547 | .500 | ❌ hurts (sign flip vs 7B!) |
| 3 | **rank64** | **.720** | **.660** | ✅✅ champion (+.09/+.15) |
| 4 | r64 + 480 steps | .640 | .500 | ❌ KL improves (.2375→.2233) but evals REGRESS — overfits FineWeb KL |

(cont512/steps480 single-knob runs were cut after GPU-collision reruns showed the hypothesis space
was already resolved; 3 nipun attempts of #4 failed silently — root cause: host reboot wiped the
/dev/shm capture store; rerun succeeded on deepseek_host with intact caches.)

## How the iteration went (method)

1. Ranked 5 hypotheses from existing evidence (1006/1013 reports + the morning's ladder) before any run.
2. One knob per run; every variant fit → probed on the same paired items within ~70 min; result appended
   to a committed ledger before deciding the next run.
3. Round 2 composed winners → all compositions failed → round 3 isolated *why* (budget? band width?):
   ν8 bracketed the band optimum; budget-matched compositions still failed → interference is real, not underfit.
4. 14B repeated the 7B knobs → sign flips → geometry-dependence finding; final 14B run tested
   budget-at-fixed-capacity → KL/eval divergence finding.

## The three generalizable findings

1. **The best lever depends on source geometry.** Shallow source (28 layers → 80): widen the relative-depth
   band (ν 2→4; ν8 overshoots). Deep source (48 layers): raise adapter rank (16→64); widening the band hurts.
2. **Levers do not compose at this recipe.** Every 2-lever combination underperformed its best single lever,
   at 1×, 3×, and 4× training budget. The rank-16/ν-2 recipe sits near a local optimum where each
   expansion direction alone is learnable in ≤160 steps, but the joint space needs a different schedule
   (or more distill data) than FineWeb n1280 provides.
3. **Held-out distill KL ranks checkpoints, not configs** (now confirmed 3 ways): 7B beat 1.5B on KL but lost
   ContractNLI; the kitchen-sink runs had fine KLs and bad probes; r64+s480 improved KL while both probes
   regressed. Eval probes are not optional.

## Deliverables / provenance

- Mappers (17 artifacts) on deepseek_host + hannah + nipun under `~/kvt/mappers/q25-*-to-q25-72B/`
  (filename encodes run hash; champions: 7B `rc-6bd2e414ba68` ν4, 14B `rc-a8f1502cbf38` r64 — the
  selection JSONs carry digests). **Back these up before any host cleanup.**
- Run configs: `sweeps/1015v_*.json`, `1015w_*.json`, `1015x_*.json`, `1015z_*.json` on `medha-72b`.
- Ledger with every number: `kl-and-probe-interim.json`; frontier plot updated with both champions.
- Champion TTFT re-measured (nu4 wider band costs a bit of mapping time): 7B ν4 ×5.5 @32k (was ×6.2 for v0).

## What I'd do next (not run, ~ranked)

1. **Task-specific trace distillation** on the champions (1013's single biggest lever, halved val KL there);
   needs ~2 h of 72B trace generation per bench.
2. Mixed-length distillation (1024+4096 docs in one run) to get the length lever without the composition failure.
3. Per-layer rank schedule (r16 early, r64 late layers) — capacity where the 14B errors concentrate.
4. Early-stop stage 2 on a small *probe* metric instead of FineWeb KL (directly attacks finding 3).
5. QuALITY-style evals remain the weak spot for every map — eval-matched corpus fitting (repo-sanctioned)
   is the targeted fix.

## Post-hoc verification (2026-10-15 19:41 UTC)

Every ledger number was independently recomputed from the repo's own eval cache
(`$KVT_CACHE_ROOT/transfer/<pair>/<bench>.json`, per-question records keyed by arm + mapper digest +
pinned revisions) on the host that ran it — all match exactly (e.g. nu4: 102/150, 103/150; 14B r64:
108/150, 99/150). The champion mapper was additionally loaded via the public API path
(RunConfig → store → load_mapper_artifact → bridged_prefix_cache → decode) on live GPUs:
file `mapper-k4-…-8570ac5a27d7-ridge_distill.safetensors`, sha256 `4f406f00a692d8b5…`, 80 layers,
4 source KV heads — decodes correctly.
