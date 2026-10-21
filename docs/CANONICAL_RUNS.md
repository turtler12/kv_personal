# Canonical runs: Qwen ladder, Mistral, GLM (proposal; decisions open)

Goal: three runs that are as PARALLEL as possible. One recipe (`configs/methods/kvlingo.toml` = "sup1k"), every field
explicit; a pair config holds only what follows from its models (source, receiver, layout, backends, model-specific
map rules) and each pipeline job names its recipes, evals and arms. This doc lists what differs today, the proposal,
and the decisions to make. Commands and pods are in `docs/RUN.md`; the data (stage-1 docs, stage-2 prompts) is
defined in `docs/DATA.md`.

## 1. What differs between the three runs today

| field | Qwen ladder (1.7B -> 4B/8B/14B/32B) | Mistral (Ministral-3B -> Medium-3.5-128B) | GLM (4.7-Flash -> 5.3) |
|---|---|---|---|
| map trained (`configs/pipelines/*.toml`) | `sup1k` (nu 8) | **`sup1k_nu16` (nu 16)** | `sup1k` (nu 8) |
| stage-1 docs (pair `map_override`: the pool of its tokenizer) | `generic-mix-v1` (Qwen3 tokenizer), 32768 | `generic-mix-v1-mistral-128b`, 32768 | `generic-mix-v1-glm5.3`, 32768 |
| stage-1 intercept (pair `map_override`) | none | none | **index slot "auto"** (DSA indexer keys; GLM-only slot) |
| stage-2 answers cap | 1024 for all four receivers (fresh sets; D3) | 1024 | 1024 |
| answers / natives backend | local HF | local HF | **OpenRouter** (Z.AI fp8 GLM-5.3, Venice fp8 Flash) |
| eval suite (the job's `evals`, `n`, `n_all`) | **core13, every item** (first pass: screen6, first 100; D4) | **mistral13** (DevEval 500, QMSum 274, others first 200) | **think_only** (10 reasoning-on evals, first 200) |
| thinking | toggle (both modes) | never thinks | always thinks |
| layout | 1 GPU per step | 3 GPUs for the 128B (+1 for 3B natives) | 8 GPUs (5.3 on 1-7) |

Everything else is already identical across the three: stage-1 docs 200 + 32 of 32768 tokens in the pair's own
tokenizer (the generic-mix-v1 build rule, one pool per tokenizer, `kvt/data/pool.py`; until 2026-10-21 Mistral / GLM
used 31500 / 31488 tokens of the Qwen-cut pool; those entries are dropped) at stride 16, lambda
0.01, uncentered, rank-16 adapter, lr 3e-4, eff_batch 8, step cap 640 with early stop (patience 4, every 5 steps),
1280 + 100 selfstudy prompts, prompt cap 8192, continuation 1024, supervise "both", seed 0.

## 2. Proposal: one recipe, three per-pair knobs

Same `kvlingo` preset for all three pairs (recipes in `configs/recipes.toml`). Per pair ONLY:
1. **nu (the layer band)**: picked per pair from the stage-1 held-out loss knee (step 1 below), not 8 / 16 by habit;
   another nu is its own recipe (e.g. `sup1k_nu16`) that the pair's job names.
2. **stage-1 docs**: 32768 tokens in the pair's own tokenizer, from that tokenizer's build of generic-mix-v1 (done
   2026-10-21), or the model's full window if you extend (section 4).
3. **data**: the docs and answers come out of each pair's tokenizer and receiver; the doc SET is the same pool.

Model properties, not recipe knobs, so they stay as they are and are printed: BOS for Mistral, the GLM index slot
(its "auto" intercept is the only rule that slot has ever used), thinking capability, layout / GPU count.

## 3. Decisions for you

| # | decision | options | my suggestion |
|---|---|---|---|
| D1 | nu per pair | pick each from its knee / one shared nu for all | **knee per pair** (your plan) |
| D2 | Mistral map | train `sup1k` at the knee nu (drop the special `sup1k_nu16`) / keep nu16 | **sup1k at the knee nu**; `sup1k_nu16` stays a recipe |
| D3 | 8B answers cap | regenerate 8B answers at 1024 like the others (~0.5-1 GPU-h) / keep the migrated cap-4096 set | **DECIDED (user, 2026-10-21): 1024 for all four receivers**; the 8B `answers_cap = 4096` override is removed and every answer set is generated fresh (nothing migrated) |
| D4 | eval suite | one common suite for all three (same benches, same n, each model in its own thinking mode) / keep the three study suites | **DECIDED for the Qwen ladder (user, 2026-10-21): `core13`** = the 13 mistral13 datasets with ZebraLogic pinned thinking-on (`zebralogic@on`) and `think = ["off"]` for every other dataset (no long-QA / code thinking-on evals). First pass = `screen6` (arc, quality, longbench2, deveval, math500, zebralogic@on) on the first 100 items, then the full core13 pass |
| D5 | GLM backends | OpenRouter for GLM-5.3 answers + natives (as today) / local | **OpenRouter** (753B local generation is the slowest step of the whole plan); it is stated in every table |
| D6 | GLM index intercept | keep "auto" (fits with and without, keeps the lower held-out NRMSE) / force "none" | **keep auto** (it is a selection rule on held-out data, not a hidden default) |
| D7 | context | keep ~32k for all / extend each to its full window (section 4) | **32k first**, then a long-context run as its own contrast (one knob) |

## 4. If you extend to full context
Windows: Qwen3 32768 (already full), Mistral-Medium-3.5 262144, GLM-5.3 1048576. Two blockers: the generic-mix pool has
no documents that long (its rule cuts every doc at 32768 tokens; a long-doc pool is needed, built by one rule for
every pair that extends), and the
stage-1 / stage-2 / eval time grows with length (directive 6 in `docs/SPEEDUPS.md`; round 4 is working on chunked,
memory-bounded long-context paths). Treat "full context" as a separate one-knob contrast against the 32k runs.

## 5. Order of operations (parallel)
1. **nu knee, per pair** (cheap, one GPU set each, all three at once): stage 1 only, every nu in one pass:
   `kvt fit --pair qwen3-1.7b__qwen3-8b --map sup1k --stage1-only --nu 2,4,6,8,12,16,20,28`
   (nu must be <= the source's layer count; same command for the Mistral and GLM pairs). It writes `table.md` and
   `knee.png` under `$KVT_HOT/stats/<pair>/<stats_key>/nu-sweep-<key>/` and saves every nu's base map, so the chosen
   one is reused by the real fit. Not yet run on real data (built in round 3).
2. Set each pair's nu (D1/D2; a recipe in `configs/recipes.toml` named by the pipeline job) and the other decisions
   in the pipeline jobs; `kvt run <pipeline> --plan` for each.
3. Launch the three pipelines on three pods at the same time (`docs/RUN.md`; one writer claim per pipeline, no shared
   outputs, so they can run in parallel). Pods: ladder 8 GPUs; Mistral >= 3 x H200 (or 2 x B200); GLM 8 x H200 with
   ~1.5 TB disk + RAM (or 8 x B200).

**Open issue for B200/B300**: the pair `[layout]` GPU counts are written for H200 memory (141 GB). On B200 (180 GB) or
B300 the 128B fits on 2 GPUs and GLM-5.3 on fewer; the layout should come from free memory (directive 5) rather than a
fixed count. Tell me which GPUs you get and I set or derive the layouts.
