# 1015 — Best-source sweep: smaller Qwen → Qwen 72B KV-cache transfer (KVLingo)

Goal: find the **best source model A** whose KV cache, mapped by **KVLingo** (`ridge_distill`, exactly as
implemented on branch `lily`, METHODS.md §4), lets **Qwen 72B** (B) answer long-context questions without
prefilling — and quantify **which source wins, how it performs, and the timing advantage**.

Written 2026-10-15 from: `lily` @ `e8958bfe` (METHODS.md, CLAUDE.md, BENCHMARKS.md, `kvt/`),
`reports/1006_hetero_kvlingo.md` (method comparison: KVLingo-dense won QA), `instructions/1013_sweep.md`
(generic vs task maps, 1.7B→8B), `instructions/1014_8b32b_suite.md` (headroom gating, the key process lesson),
and `docs/experiment-memory/*` (cross-family 72B history: synthetic recall passed, public QA failed — that was
cross-family Llama→Qwen2.5-72B with a different pipeline; this sweep is **in-family** on the kvt pipeline).

---------------------------------------------------------------------------------------------------------------------
## 0. Target and candidate sources

**Target B = `Qwen/Qwen2.5-72B-Instruct`** (pin a 40-hex revision in `kvt/registry.py` on day 0).
The Qwen3 dense family stops at 32B; the 72B in the Qwen line is Qwen2.5-72B. Its geometry is
**80 layers, hidden 8192, 64 query heads, 8 KV heads × head_dim 128** — the same `8 × 128` KV geometry as every
Qwen3 dense model, which is exactly what makes the kvt mapper math valid (`kvt/registry.py` docstring).
*If the user instead means a different 72B (e.g. Qwen3-VL-72B), only §0 changes; confirm before day 1.*

Candidate sources A (all GQA, head_dim 128; `source_kv_heads` is a stored mapper field, so 2/4/8-head sources
are representable):

| A | layers | KV heads × dim | hidden | tokenizer | prefill-FLOPs ratio vs 72B (≈ ceiling on TTFT speedup) |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 28 | 2 × 128 | 1536 | same as B | ~48× |
| Qwen2.5-3B-Instruct | 36 | 2 × 128 | 2048 | same as B | ~24× |
| Qwen2.5-7B-Instruct | 28 | 4 × 128 | 3584 | same as B | ~10× |
| Qwen2.5-14B-Instruct | 48 | 8 × 128 | 5120 | same as B | ~5× |
| Qwen2.5-32B-Instruct | 64 | 8 × 128 | 5120 | same as B | ~2.2× |
| (stretch) Qwen3-4B / 8B / 14B | 36/36/40 | 8 × 128 | — | **must pass the tokenizer-equality gate** | ~18× / 9× / 5× |

Rules carried over:
* kvt captures A and B on **identical tokens** (`kvt/learn.py:73-87`) → any source whose tokenizer does not
  produce byte-identical ids on the eval + calibration corpora is **excluded** (gate test, §2). Qwen2.5 and Qwen3
  share the BPE for plain text, but this is verified, not assumed.
* B is **non-thinking** → all arms use the Qwen2.5 chat template, no `<think>`; "reasoning-on" regime =
  sampled generation with the benchmark's answer-format instruction (same prompts for every arm, CLAUDE.md rule 4).
* Qwen2 architecture differences the code must absorb (§2): no q_norm/k_norm (QKV bias instead) — content space
  is `k_proj(h)+b_k` after RoPE strip; `key_renorm` stays off (it already defaults off); RoPE theta 1e6 both sides.

**Why KVLingo:** the 1006 head-to-head picked KVLingo-dense for QA transfer (largest short+long QA gains,
survives Holm on 1.7B→8B), and the 1013 realised numbers show KVLingo task maps reach the lowest val KL at
~2-4× less wall time than HeteroFold. Ridge (closed form, ~10 min) is kept as a cheap per-source sanity arm;
HeteroFold is out of scope unless KVLingo fails broadly.

---------------------------------------------------------------------------------------------------------------------
## 1. Decision criterion (pre-registered)

Per source A, on the gated benchmark set (§3), report paired document-clustered bootstrap CIs (seed 0, 10k):

1. **Retention:** mean over benches of Δ(A→B − B). A source is *acceptable* if the pooled CI lower bound ≥ −0.05
   and no single bench loses more than 0.10 nominal.
2. **Usefulness:** Δ(A→B − A) pooled CI lower bound > 0 (the transfer must beat just using the small model) and
   Δ(A→B − Bq) > 0 (it must beat 72B without the document — proves the cache carries the context).
3. **Speed:** TTFT_transfer / TTFT_native(B) at 4k/8k/16k/32k, p50 (+p95), equal 72B hardware in both arms
   (CLAUDE.md rule 6: time exactly the scored prompts and the evaluated mapper).

**Winner = the smallest/fastest acceptable source** (max speedup subject to 1–2). Deliverable: a frontier plot
(accuracy retention vs TTFT speedup, one point per source) + the per-bench table in the image's format.

---------------------------------------------------------------------------------------------------------------------
## 2. Stage 0 — code + validation (no GPU queue until this passes; CLAUDE.md rule 7)

1. `kvt/registry.py`: add pinned Qwen2.5 entries (1.5B, 3B, 7B, 14B, 32B, 72B) with
   `expected_layers/kv_heads/head_dim`; relax the Qwen3-only assumptions behind a per-arch adapter
   (`QwenRotaryAdapter` already strips/applies RoPE generically; add a Qwen2 content-space path = no k_norm).
2. **Tokenizer-equality gate** (new `tools/tok_gate.py`): tokenize all eval docs + 500 FineWeb calibration docs
   with each candidate tokenizer vs B's; byte-identical ids required. Qwen3 sources enter the sweep only if they pass.
3. Multi-GPU B: `load_model` pins to one device — add a sharded path (`device_map="auto"` over 2–4 GPUs via
   `load_pinned_checkpoint`, which already accepts it) for the 72B; keep A single-GPU.
4. **Stage-1 memory check:** fp64 suffstats hold the full source Gram (L_A·1024)² + cross with 80·1024 target
   features. 32B source → ~34 GB + ~43 GB fp64: does not fit one H100. For the 32B source, fit stage 1 with
   `KVT_STAGE1_MOMENTS=off` on CPU (closed form, one-time) or on the 4×H100 host with the accumulator sharded.
   All smaller sources fit on-GPU unchanged.
5. Tests: CPU exactness tests for the Qwen2 content space and 2/4-head source maps (`tests/kvt/`), then a
   2-example GPU smoke of `learn` + `bridge_cache` + `evaluate-benchmark` on 1.5B→72B before any queue.

---------------------------------------------------------------------------------------------------------------------
## 3. Stage 1 — native headroom pilot (the 1014 lesson: natives first, mappers only where a real gap exists)

Benchmarks = the image's suite, mapped to existing `kvt/benchmarks/` loaders (all already implemented):

| regime | benches | n |
|---|---|---|
| short, off | `hellaswag`, `piqa`, `arc_challenge` | 500 each |
| short, gen | `zebralogic` | 200 |
| long, off | `quality` (500), `contractnli` (500), `bamboo` (84), `longhealth` (200), `longbench2` (97) | |
| long, gen | same five, generation variants, pilot n = 100 | |

Arms: every candidate A native, B native, Bq (question-only floor). Letters mode reports `option_mass` for B
(the 32B letter-calibration artefact of report 1014 §1.2 may recur at 72B; generation is primary if it does).

**Gate (per bench):** keep it iff the 95% CI lower bound of (B − best-mid-size-A) ≥ +0.05, and Bq is well below
B (the document must matter). Expect short-off benches to fall out for the 14B/32B sources and survive for
1.5B–7B; that is fine — the gate is evaluated per (bench) with the full source ladder reported regardless.

---------------------------------------------------------------------------------------------------------------------
## 4. Stage 2 — generic KVLingo map per source + eval

One generic (FineWeb) KVLingo map per surviving source, the exact 1013 recipe scaled to B=72B
(one knob per contrast, CLAUDE.md rule 2):

* stage 1: FineWeb-Edu n200+32, L32768, stride 16, scan 160k + `rows250k-2250k` pool; base ν=2 uncentered,
  λ=0.01, fp64 suffstats; seed 0.
* stage 2: distill n1280+100, L1024, rank 16, steps 160 × eff_batch 8, lr 3e-4 constant after 5% warmup,
  full-vocab forward KL on B's 128 continuation rows, early stop patience 4 / every 5 steps.
* plus a **ridge (generic) arm** per source (k ∈ {1,2,4}, canonical k rule) — 10 min each, anchors the ladder.

Eval arms per (source, bench): `A`, `B`, `Bq`, `A→B@kvlingo-generic`, `A→B@ridge` — natives are computed once
and shared across sources (keyed by model).

## 5. Stage 3 — task-specific KVLingo for the top 2 sources

For the two best sources from Stage 2, on the 3–4 benches with the largest remaining (B − A→B) gap:
task stage 1 (`task:<bench>`, natural length, stride 1) + trace distillation (B's own non-thinking generations,
seed 0, `max_new 1088`), early stop on val trace KL — the 1013 task recipe verbatim. This mirrors the image's
generic vs task-specific contrast at 72B scale.

## 6. Stage 4 — timing

`kvt timing` / `PhaseTimer` (CUDA-synced), on the **same 4×H100 allocation for both arms**:

* TTFT_native: B prefills the full prompt + 1 token.
* TTFT_transfer: A prefill + RoPE strip + map + B RoPE re-apply + B 1-token decode (source prefill **included**
  end to end, per rule 6 — the repo's `latency.py` scoping note is for component analysis only).
* Context lengths {1k, 4k, 8k, 16k, 32k} × the real eval prompts, 3 warmups / ≥10 reps, p50/p95.
* Also report decode TPS (should be identical: B decodes either way) and mapping ms alone.

Expected (to be measured, not assumed): speedup ≈ prefill-FLOPs ratio at long context (×48 … ×2.2 across the
ladder), shrinking at short context where mapping overhead and B's fast prefill dominate. The prior cross-family
72B work saw 3–4.6× first-logit ratios at 8k with a much heavier pipeline — in-family linear maps should do better.

---------------------------------------------------------------------------------------------------------------------
## 7. GPU assignment (deepseek_host excluded — being cleaned up)

| host | GPUs | region | role |
|---|---|---|---|
| **hannah** | 4×H100 | us-south-2 | 72B home #1: B-native evals, B-side captures/teacher forwards for map fits (72B sharded over 2 GPUs ⇒ two B instances per host) |
| **nipun** | 4×H100 | us-south-2 | 72B home #2: KVLingo distillation (B forward+backward through the adapter), then A→B transfer evals |
| **megha** | 2×H100 | us-south-2 | A-side: source natives, A captures, stage-1 moments (small sources), trace generation, analysis/plots |
| **david** | 2×H100 | us-southeast-1 | A-native evals overflow (results are small JSONs, rsync to the us-south-2 store) |
| **lily** | 2×H100 | us-southeast-1 | pilot natives + ridge fits for small sources; already-provisioned 8B/32B host |
| **nithya** | 1×GH200 | us-east-3 | tok-gate, CPU tests, A-side prefill timing microbench (never 72B timing — 96 GB can only CPU-offload it) |
| **yash** | 8×A100 | me-west-1 | backup / extra native-eval capacity. **Never mixed into any timed or paired comparison with H100 numbers** (CLAUDE.md rule 8) |

Storage: us-south-2 hosts share the region's persistent NFS (`/lambda/nfs/...` per `docs/lambda-setup.md`);
that NFS is the artifact home (`KVT_MAPPER_ROOT`, caches, runs). Cross-region hosts rsync results in; code moves
only via git (branch for this campaign: cut `medha-72b` from `lily`).

**72B placement:** bf16 weights ≈ 145 GB ⇒ 2×H100 (160 GB) holds weights + a 32k KV cache for small batches;
use 3 GPUs for generation evals with batch > 4. A 2×H100 host alone cannot run B — all B work lives on
hannah/nipun.

---------------------------------------------------------------------------------------------------------------------
## 8. Budget (rough, from 1013 realised walls scaled by B-forward cost ≈ 9× the 8B target)

| item | est. wall | where |
|---|---|---|
| Stage 0 code + tests + smoke | 0.5 day | local + nithya + 1 smoke on hannah |
| Native pilot (5 A ladders cheap; B on 9 benches, gen n=100) | ~1 day (B gen is the long pole: ~100 items × ~1–2k tok ÷ ~15–25 tps per instance, 4 instances across hannah+nipun) | hannah, nipun, megha, david, lily |
| Captures for 5 generic maps (B side shared across sources: 200 docs × 32k once) | ~2–3 h | hannah |
| 5 × KVLingo generic distill (14 min at 8B-target → est. 2–4 h each at 72B) | ~1 day wall, parallel over nipun(2 jobs)+hannah(2 jobs) | nipun, hannah |
| 5 × ridge generic | ~1 h total | megha |
| Transfer evals (gated benches × 5 sources) | ~1 day | hannah + nipun |
| Task maps (2 sources × 3–4 benches) + evals | ~1 day | nipun + hannah |
| Timing sweep | ~3 h | hannah (fixed allocation) |
| **Total** | **~4–5 days** elapsed | |

Checkpoints/results go under `results/qwen72b-source-sweep-20261015/` with the run-record template from
`docs/EXPERIMENT_PROGRESS.md`; every map's selection JSON, digests, seeds and git SHA recorded; nothing deleted,
failed comparisons archived with the reason (rule 8 / progress-doc discipline).

## 8b. 1-DAY FAST TRACK (owner decision 2026-10-14: the 5-day budget is cut to 1 day)

The long poles are all 72B-bound (only hannah/nipun can host B): (1) generation-regime natives, (2) five
distills, (3) per-source generation transfer evals, (4) task maps. Cuts, in priority order:

1. **No task-specific maps** (§5 deferred). Generic maps decide the source; task maps sharpen the winner later.
2. **Sources 5 → 3: 1.5B, 7B, 14B** (speedup spread ~48×/10×/5×; 3B ≈ 1.5B, 32B's ~2.2× ceiling is a weak win).
3. **Letters (no-generation) mode is primary** for the full grid — logit-scored, minutes per bench. Generation
   regime only on the 2 benches with the largest off-mode transfer gap, **n = 50**, arms B / Bq / A→B.
4. **Natives run concurrently with capture/fitting** from hour 0 (they never need the mapper).
5. **Timing: 2 lengths (4k, 32k) × 10 reps**, ~1 h.

| hours | hannah (4×H100) | nipun (4×H100) | megha / david / lily |
|---|---|---|---|
| 0–3 | code smoke; B-side capture 200×32k (shared by all sources) | B natives, letters, all benches | A natives (3 sources), A captures, tok-gate |
| 3–9 | distill 1.5B→72B + 7B→72B (two 2-GPU B instances) | distill 14B→72B; Bq natives; B gen n=50 × 2 benches | ridge fits (3 × ~10 min), analysis prep |
| 9–16 | transfer evals, letters (all benches × 3 sources) | transfer evals, gen n=50 (2 benches × 3 sources) | plots |
| 16–20 | timing sweep (fixed allocation) | overflow / retries | report + bootstrap CIs |

Accepted losses: pilot-grade generation CIs (n=50, 2 benches), no 3B/32B frontier points, no ablations
(one pre-registered recipe), task maps deferred. Deliverable unchanged: best source + accuracy table + TTFT
speedup. If a distill exceeds ~5 h, fall back to its ridge map for the eval wave and flag it.

## 9. Status (2026-10-14, local pre-GPU work DONE)

* **Branch `medha-72b`** (cut from `lily` @ `e8958bfe`, pushed): Qwen2.5 registry pins
  1.5B/3B/7B/14B/32B/72B at verified 40-hex revisions with `expected_layers/kv_heads/head_dim`
  (confirmed against each HF `config.json`: 72B = 80L / 8 KV / 128d; 1.5B+3B have **2** KV heads, 7B **4**),
  `tools/tok_gate.py`, `tests/kvt/test_q25_registry.py`, and a macOS `posix_fallocate` fallback in
  `kvt/capstore.py`.
* **Tok-gate live run:** all 9 candidates (q25 ladder + Qwen3 1.7B/4B/8B/14B) **PASS** vs `q25-72B` on the
  adversarial set with the real pinned tokenizers. Qwen3's `merges.txt` hash differs from Qwen2.5's, so the
  **full gate (FineWeb 500 + eval benches) still runs on the pod** before any Qwen3 source is admitted.
* **lily CPU suite on macOS:** 302 passed / 8 failed — 4 SSL-cert download failures (local macOS env, will not
  occur on pods), 4 pre-existing fp-tolerance near-misses in `test_suffstats`/`test_stage1_stream`
  (e.g. 2.1e-4 vs a 2e-4 bound; platform BLAS, not introduced by this branch). Re-verify both groups on a pod.
* Remaining stage-0 items (need GPU/pod): Qwen2 content-space path (no k_norm) in capture/mapping, sharded
  72B loading, 2-example GPU smoke.

## 10. Risks / open questions

1. **Which 72B** — defaulting to Qwen2.5-72B-Instruct; confirm. (Qwen3 dense has no 72B; Qwen3-VL-72B would be a
   different, multimodal campaign.)
2. Qwen3→Qwen2.5 cross-tokenizer sources may fail the gate → the sweep still completes on the Qwen2.5 ladder.
3. 32B-source stage-1 moments exceed one-GPU memory → CPU fit fallback (slower, same math to float tolerance).
4. 72B letter-mode miscalibration (seen at 32B) → generation regime becomes primary; gate handles it.
5. If no source is *acceptable* at 32k, report the context length where each source's map breaks down
   (1006 showed dense 16k–32k fits are the lever) — that is itself the answer the roadmap needs.
