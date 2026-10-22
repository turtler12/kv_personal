# kvt: current rules (SPEC)

This replaces DECISIONS.md, which is kept in git as history. Where an older doc disagrees, this file wins. Keep it short:
write the rule, not the story.

## 1. What kvt is
A source model prefills; a learned map turns its KV cache into the receiver's cache; the receiver decodes.
- **Map** = a stage-1 base fit, then optionally a stage-2 learned correction.
- **Plots** compare small native / mapped arms / controls / big native, per eval.

## 2. Config layering
There are two layers. Nothing is hidden in code.
1. **`configs/globals.toml`: the shared rules every run uses.** Write each once and only change it deliberately. It covers:
   - truncation/prefix rules, the counting tokenizer for filters, selection namespace/salt;
   - λ scaling, solve dtypes, warmup rounding, tie rules;
   - loop detector, context caps;
   - bench limits (QMSum/LongBench2/LongHealth caps, MAX_ARTICLE_CHARS, task train cap);
   - scorer settings (workers, timeouts, judge temperature/max_tokens), default sampling.

   It is loaded as one `GlobalsConfig`. A key hashes only the globals sections the artifact actually reads.
2. **Run-specific configs: real choices only.**
   - `models/` (one file per checkpoint);
   - `pairs/` (ONLY what depends on the two models: source, receiver, layout, backends, model-specific map rules `map_override`);
   - `recipes.toml` (the named map / control recipes every pair shares: `{preset, tasks=[…], evals scope, override}`);
   - `methods/`: presets for stage 1 × stage 2. Task variants are ONE template per method plus a small per-bench table (n_train, n_select, trace_tokens, …);
   - `controls/`: A+FT / A+LoRA presets (named with their tasks in `recipes.toml`);
   - `prompts/` (prompt sets with visible instruction templates);
   - `evals/` (bench id, mode, budgets, n, scorer, prompt template);
   - `pipelines/`: jobs (pair, recipes, evals = eval ids / suites + item caps, arms) and plots.

Rules:
- **Pairs are model-dependent only.** The pair never decides which evals, maps, controls or arms run: the pipeline job does. Evals are two axes: the DATASET (`configs/evals`: bench, items, prompt, scorer, `input` / `output` length tags) and the THINKING mode (`off` / `on`); a job picks datasets / suites (`evals`, a pin `<dataset>@<mode>` allowed) and modes (`think`), eval id `<dataset>@<mode>`; `--plan` refuses a mode a model cannot serve (Mistral `think = ["off"]`, GLM-5.3 `["on"]`).
- Run-defining fields have no defaults in run configs; `extends` keeps presets short.
- A change that adds a variant never re-keys existing artifacts. Loss terms, adapters and stoppers are tagged unions or maps, and an absent entry means off.
- Speed knobs live in `[speed]`. They are never hashed, are `"auto"`-sized and exact up to float/GPU noise.
- Nothing in code may change data or results unless it is a config field, a pinned-data provenance field, or a documented true constant. A guard test enforces this.

## 3. Models, slots, RoPE
- **Adapters:** one per architecture family, `GqaAdapter` and `MlaDsaAdapter`. Model differences live only in `kvt/models/`.
- **Slots:**
  - GQA: `k`, `v`.
  - MLA: `rope_k`, `latent` and `index`. `index` is stage-1 only, on the 21 indexer layers.
  - Routing: `index` reads `rope_k…` then `latent…`. Any stage1 × stage2 combination is allowed if capabilities pass:
    - HeteroFold calibration and per-layer losses are GQA-only;
    - Recolor runs anywhere.
- **RoPE:**
  - Strip in fp32 at each row's real positions, then round once. Re-apply the receiver's RoPE.
  - Frequencies and scaling come from the model's own rotary class. Supported types are default, linear, yarn, llama3 and proportional; dynamic, longrope and mrope are refused.
  - Every adapter self-checks at load: codec == live rotary, plus a position-shift test.
- **Context:** `context_max` is the real window (Qwen3 32768, Mistral 262144, GLM-4.7-Flash 202752, GLM-5.3 1048576, ERNIE-21B 131072). Recipe lengths are explicit (stage-1 ≈32k, stage-2 prompt ≤8192 + 1024 continuation, eval cap 32768). `--plan` checks them against the pair's smaller window.
- **Shared tokenizer:** source and receiver must share one, by fingerprint.
- **Start tokens:**
  - Chat formats own their own start tokens.
  - `seq_prefix` (Mistral `<s>`, GLM `[gMASK]<sop>`) applies only to raw sequences: stage-1 docs and raw choice prompts.
  - There is exactly one start sequence. Encoding uses `add_special_tokens=False`.
- **transformers:** 5.20.1, in one uv project.

## 4. Thinking and supervision
- **Model thinking:** `ModelSpec.thinking` is `toggle | always | never`.
- **Endpoint thinking:** an OpenRouter endpoint declares `thinking_modes`, `reasoning_returned` and `effort`.
- **One resolver:** `resolve_thinking` decides every mode, or refuses at `--plan`. Thinking-off evals on always-think models must be substituted or dropped in the job's evals.
- **Turn splitting:** only `ChatFormat.split_turn / join_turn / strip_think` split think from answer, on token ids, per family.
- **What stage 2 supervises:** `cont.supervise = think | answer | both`, `cont.window = turn_prefix | span`, `supervise_question`, `on_unclosed = drop | error`.
  - `both` = the whole turn (the legacy behaviour). On never-thinking models it is the answer.
  - `answer`: unclosed rows are dropped and counted.
  - The loss mask is a per-row bool mask built in one place (`data/examples.py`). Held-out KL uses the same mask.
- **Task traces:** loss on the first `trace_tokens` trace tokens only, including the last prompt row.

## 5. Data
- **Stage-1 docs:** come from a `DocSource`: `pool:` (pinned jsonl + family quotas), `hf:` (pinned dataset), or `task:<bench>`. Eligibility is counted with each model's own tokenizer, so doc sets may differ per pair. The canonical source is generic-mix-v1.
- **Prompt sets** (`configs/prompts/<name>.toml`): the pinned context pool, per-family instruction templates (verbatim), the template-assignment rule, the assembly rule, and caps with their provenance (e.g. contexts ≤7,500 tokens, counted with tokenizer X at build).
  - Prompts are text and are tokenized per model.
  - Prompts over the cap are skipped and counted.
  - The answer key hashes the assembled content.
- **Answer sets** (`policy/<receiver>/<answers_key>/`):
  - one per receiver × prompt-set content × generation cap × sampling × backend;
  - resumable per row, and extensible;
  - stage 2 uses the first `cont.length ≤ cap` tokens of any set.
- **Traces:** the same idea. Generation budget ≥ trace_tokens (+64 when thinking); training uses the first `trace_tokens`.

## 6. Methods (all kept, all plug-ins)
- **Stage 1:**
  - `reldepth_ridge` (KVLingo stage 1: band ν; per-slot intercept none/fit/auto);
  - `topk_ridge` and `rwridge`, with k = lowest held-out NLL on the stage-1 selection docs, then smaller k;
  - `recolor`.
- **Stage 2:**
  - `kl_distill`, with a registry of loss terms, adapters (lowrank/mlp/full) and stoppers;
  - `attn_calib`, which keeps its own per-layer loop. Its `queries` are `native` (all receiver-processed positions after the mapped prefix) or `supervised`.
- **Early stopping:** on held-out continuation KL. The step-0 base map is a candidate.
- **Controls:** A+LoRA and A+FT (full/LoRA, CE/KD, target gold | traces | eval_rows). They are configurable for any pair or task, and not run unless an arm lists them.

## 7. Generation backends
- **Backends:** local HF or a pinned OpenRouter endpoint (slug + provider + quantization, no fallbacks). The served dated slug and the served mode are recorded, and drift is refused. `backend` is part of the result key.
- **Parity:** an optional ~20-item check against local HF. It only reports, never blocks, and costs money, so ask first.
- **Pins:** GLM's pin going forward is Z.AI fp8. The migrated GLM sets are a declared multi-provider legacy set.
- **Paid steps** need `allow_paid = true` in the pipeline.

## 8. Evals, scoring, plots
- **Configs:** evals are listed in `configs/evals` (one table per dataset, a sub-table per thinking mode). The pipeline (or job) picks `evals` + `think` (which datasets, which modes) and `arms` (natives, generic maps, task maps, controls) independently, with no pair default. The shipped jobs = what was actually run.
- **Task maps and controls:** evaluated on their own bench by default.
- **Rows:**
  - keyed by item id;
  - item order is a non-hashed fill order;
  - first pass, then an out-of-budget retry;
  - screen (first `screen_n`), then full, automatically; `pass = "screen"` stops after the screens. The pipeline's `evals` (every job's unless it sets its own) and `pass` are the two lines the user edits to iterate (docs/RUN.md); a node's key depends only on its (eval, arm, n).
- **Plots:**
  - one config-driven `kvt plot` (pair | ladder);
  - each bar uses every item that arm has, with its own doc-clustered CI and a tiny `n=` label;
  - paired stats use only the common items, with that n stated;
  - the footer lists backend / GPU / commit per arm.
- **Scorers:** versions are code constants. The DevEval harness lock is 12 hex. A mixed lock refuses that group only.

## 9. Storage, resume, runner
- **Roots:** durable `/workspace/kvt` (`data/ policy/ stats/ maps/ controls/ results/ resume/ runs/`). Hot `/root/kvt` is never pushed. Only `kvt/paths.py` reads `KVT_DURABLE / KVT_HOT / KVT_POD`.
- **Push and restore:**
  - one writer per pipeline;
  - push copies from a local snapshot, writes the sidecar last, never deletes and never truncates;
  - restore is serial: the whole `data/` tree first, then only what the DAG needs.
- **Pod ownership:** one active pod per pipeline (`WRITERS/<p>.json`, listing its output keys; take it over only with a manual `--takeover`). Pipelines with disjoint outputs run at once on pods sharing the durable tree; one whose outputs another running pipeline lists is refused.
- **Everything resumes:**
  - answers, rows and scores: per row;
  - stage-1 moments: every N docs;
  - stage 2: every held-out check.
- **Keys** never contain the GPU model or tf/torch versions. Those are recorded in rows, and plots warn when an arm mixes them.
- **Runner:**
  - `kvt run <pipeline>`: a DAG of logical step ids (answers → stats → fit → natives → screen → score → plot → full → score → plot);
  - GPU slots, leases, 3 retries;
  - on OOM, halve only the `auto` knobs;
  - frozen `plan.json`;
  - `kvt status/stop/list/show`.
  - Three shell scripts: `pod_setup.sh`, `env.sh`, `watch.sh`.

## 10. Legacy artifacts
- **The clean code has one rule per behaviour**, with no legacy switches.
- **Old maps:**
  - converted, read-only, into `maps/legacy/<pair>/<id>/` with a LEGACY.md listing how their recipe differs;
  - they stay loadable and evaluable (the GLM map in particular, since it isn't being retrained right away);
  - the GLM ν-free moments are migrated too.
- **Old results, scores, natives and answer sets** are re-keyed into the new tree so the plots of record are cache hits.
- **Verification:** a spot-check of plot numbers; there is no bitwise gate.
- **Dropped:** the FineWeb-based generic bars, and big→small.
- **Git:** never push to main. lily is pushed after the CPU gate; `cleanup-wip` holds WIP.
