# kvt cleanup + unification: plan

## Context
The repo (`/home/xiaoqingsun004/kv_cache`, branch `lily`) has grown one fork per model pair, which makes adding a pair slow and error-prone:
- **Qwen ladder (1017):** the generic `learn.py` / `distill.py` path plus pod kit `tools/receiver1017_pod`.
- **Ministral→Mistral (1018):** a custom tf-4.57 model class in `kvt/mistral3.py` plus a second pod kit.
- **GLM-4.7-Flash→GLM-5.3 (1018):** a whole parallel learn path (`kvt/glm5_map.py`), a second venv on tf 5, OpenRouter policy answers in their own format, and ~50 ad-hoc waiter scripts.

On top of that, there are:
- 4 queue designs, 3 sync loops (one with `--delete-after`), ~90 `KVT_*` env vars and 5 map-apply implementations;
- stage-2 batching that silently does nothing for sup1k, and several resume gaps;
- 3 plot scripts around a 1,178-line god-script;
- about 15k lines of dead or one-off code, plus 5.4 GB of non-kvt material in git.

**Goal:** one clean codebase.
- Small per-architecture adapters (GQA, MLA_DSA). Every map method is a swappable stage-1 / stage-2 plug-in over generic cache slots.
- Typed configs (model / pair / method / eval / pipeline).
- One pipeline runner where every step is resumable and everything durable lives on `/workspace/kvt`.
- Exact-only speedups everywhere. Natives and policy answers come from local HF or pinned OpenRouter behind one interface.
- One config-driven 1013_p1-style plot.

Inputs to this plan:
- 10 reader reports (workflow wf_6ad13019-dd3);
- a judge-panel design: 3 architects → 2 judges → synthesis → adversarial critic (workflow wf_bea2c7f9-59e).

The full design doc and the critic's list are copied into the repo in phase 0 as `scratchpads/cleanup/{design.md,critic.md}` and are the detailed spec for the implementation agents. This file is the binding summary. Where they disagree, this file wins; the critic fixes below are already folded in.

## User decisions (binding)
- **Git and files**
  - Restore point: commit the 3 dirty files, then tag `backup/pre-cleanup-20261019` at lily HEAD. **Push the tag now.**
  - Commit the cleanup locally on lily. **Push lily only after the phase-3 CPU e2e gate passes.** NEVER push main.
  - The checkout on this VM (`~/kv_cache`) is canonical. Edit in place, no worktrees. Agents never run git; the lead commits explicit paths.
  - Untracked files move non-destructively to `~/kvt_untracked_20261019/`.
  - Delete from HEAD everything that is not kvt:
    - `results/`, `research/` (the uv project moves to the root), `launch_1/`, `graphs/`, `svg/`, `demos/`, `paper/`, `archive/`, `ops/`, `subprompt_routing/`;
    - top-level `benchmarks/` and `configs/`, the Aug–Sep campaign `.md` files, `STARTUP.md`, `instructions/`, `docs/`;
    - one-off tools, pod kits, old sweeps, router tests.
- **No backwards-compat code.** Existing artifacts are mechanically repackaged and re-keyed by a one-time migration into the new durable tree. Old `/workspace/lambda_OT` dirs stay as read-only legacy.
- **Methods**
  - Keep every map method as a plug-in: ridge + canonical k, relative-depth ridge (KVLingo stage 1), Recolor, rwridge, KVLingo KL distill, and the HeteroFold attention calibration.
  - Generic vs task stage-2 data is a one-table switch.
  - Capability-gated: attn_calib and the per-layer attn/hidden losses need GQA. Recolor is allowed on MLA.
- **Controls, knobs, benches**
  - Keep the A+LoRA and FT controls (task-specific). Drop the 8b_filt targets and the DevEval CV folds.
  - Drop big→small entirely.
  - Keep the stage-2 experiment knobs as clean typed sub-configs: LossConfig → one `compute_loss`, AdapterConfig, ContinuationConfig, DataConfig, OptimConfig, StopConfig.
  - Drop the minor dead knobs: `draw_len`, `chat_layout=transcript`, `continuation=repeat`, `min_response`, `trace_loss=ce`, `key_renorm`, J0/J1 prefill-LoRA. Keep on-policy `heldout_source`.
  - Drop benches that no kept plot or arm uses.
- **Corpora**
  - The generic-mix-v1 + generic-selfstudy-v1 recipe is canonical.
  - Delete the fineweb / evalmatched / domain corpus code and the corpus builders.
  - The stage-1 doc source must still be easily swappable (e.g. "only FineWeb texts"), via a small `DocSource` plug-in (see below).
- **Pairs:** first-class configs for the Qwen ladder (1.7B source; the 4B-source pairs too), Mistral, GLM-5 and ERNIE. Delete the GLM-4-9B→4.7 code.
- **Software:** everything runs on transformers 5.20.1, in one uv project at the repo root. No vLLM.
- **Generation backends**
  - Local HF or OpenRouter. OpenRouter is pinned (slug + provider + quantization, no fallbacks); the served dated slug is recorded and drift is refused. `backend` is part of the result key.
  - A ~20-item parity report against local runs is optional and never blocks.
  - Z.AI is the GLM pin going forward. The existing GLM mixed-provider data is migrated as a declared `legacy-multi-provider` set.
- **Answer length vs training length:** the length of the sampled answer is a separate setting from the length trained on. An answer set records its generation `cap`. Stage 2 uses `cont.length ≤ cap` and truncates. Any answer set with cap ≥ length is reusable. The 8B map is migrated as-is, with "answers truncated from cap 4096" recorded.
- **GLM QuALITY-think:** use 4096 → 8192 for every arm. The migrated mapped rows count as the first pass, and the runner queues the out-of-budget retry.
- **Keys:** GPU model / tf / torch are NOT in any key; they are recorded per row and record, and plots warn when an arm mixes them. One active pod per durable tree (`WRITER` file, manual `--takeover`).
- **Durable tree** `/workspace/kvt`; weights stay local per pod. One restore and one push tool: single writer, local ledger, never deletes.
- **Runner:** one Python pipeline runner (`kvt run`) that builds a DAG from configs and handles GPU slots, retries and resume. Plus 3 tiny shell scripts.
- **Speedups:** exact-only, auto-sized, with estimated speedups only. No timing runs now; timing comes later.
- **Smokes:** fast, few items, float/GPU-noise parity. User memory: "GPU smoke over CPU exactness".

## Target layout
```
pyproject.toml uv.lock        torch 2.9.1 cu128, transformers 5.20.1, accelerate, safetensors, httpx, numpy, matplotlib; extra "scorers"
kvt/
  cli.py paths.py             kvt run|status|stop|step|weights|answers|fit|eval|score|plot|push|restore|smoke|bench|migrate
                              paths.py = the ONLY reader of KVT_DURABLE/KVT_HOT (all roots derived)
  config/   schema.py load.py keys.py      frozen dataclasses, TOML+extends+overrides, identity()/all keys (sha256 of canonical JSON)
  store/    atomic.py rowlog.py checkpoint.py sync.py writer.py
  models/   base.py registry.py rope.py chat.py placement.py gqa.py fp8_dequant.py mla_dsa.py mla_absorb.py fp8_grad.py
  engine/   base.py(sampler, item streams) ring.py(GQA StaticCache+CUDA graphs) padded.py(MLA / multi-device)
  data/     base.py sources.py(DocSource: pool | hf) corpora.py(doc sets, task:<bench>) prompts.py examples.py tokcache.py
  gen/      base.py local.py openrouter.py answers.py parity.py ratelimit.py
  stats/    base.py capture.py moments.py
  maps/     artifact.py(SlotMap kvt-slotmap-v1) trainable.py
  methods/  base.py ridge.py select_k.py nrmse.py reldepth_ridge.py topk_ridge.py recolor.py rwridge.py kl_distill.py attn_calib.py
  train/    base.py loop.py batching.py teacher.py losses.py
  controls/ finetune.py       A+LoRA (KL), A+FT (full|lora, CE[+KD], targets gold|traces)
  evals/    base.py benches/ protocol.py arms.py choice.py generate.py run.py traces.py
  scoring/  letter.py deveval.py bcb.py math500.py qmsum_judge.py workers/ harness/
  analysis/ results.py stats.py plot.py
  pipeline/ base.py dag.py scheduler.py ledger.py runner.py steps.py
  fit.py smoke.py bench.py migrate/(deleted after sign-off)
configs/  models/*.toml(12)  openrouter.toml  evals/*.toml  methods/*.toml  pairs/*.toml  pipelines/*.toml
scripts/  pod_setup.sh env.sh watch.sh
tests/    fixtures/ fakes/ contract/ <area>/ golden/<agent>/ e2e/
README.md CLAUDE.md METHODS.md BENCHMARKS.md reports/ scratchpads/(pruned)
```
The old → new module mapping is in design.md §1. Reuse targets:
- GLM `doc_kl_many` padded batching becomes `train/batching.py`.
- GLM moments checkpointing becomes `stats/moments.py`.
- `or_native` rate limiter, row resume and endpoint probe become `gen/openrouter.py` and `gen/ratelimit.py`.
- `reason.generate`, `_gqa_attention`, `item_seed` and `_uniforms` become `engine/`.
- `receiver_sweep_table.analyze` + `reason_ci.ClusterBoot` become `analysis/`.
- `resume.ResumeState` patterns become `store/checkpoint.py`.
- `mistral1018_pod/setup_new.sh` (parallel venv ∥ weights ∥ restore) becomes `scripts/pod_setup.sh`.

## Core design (frozen in phase 1)
- **ModelSpec** (`configs/models/<name>.toml`, 12 models)
  - Fields: name, hf_id@revision, adapter, tokenizer pin, chat + options, thinking (toggle/always/never), `seq_prefix`, weights (bf16 / fp8_dequant / fp8_native), skip_modules, context_max, geometry, explicit per-slot RoPE convention, hf cache dir, gpus, prefill_chunk.
  - `identity()` returns only the run-defining fields.
  - `seq_prefix` applies **only to raw (non-chat) sequences**: stage-1 docs and choice-mode raw prompts. Chat formats own their start tokens.
  - One shared guard, `exactly_one_start()`, is used by stage 1, stage 2 and eval. Encoding always uses `add_special_tokens=False`.
  - This replaces `BaseFit.bos`, `--bos` and the `_bos` names.
  - Mistral ν8-no-BOS becomes a legacy, read-only artifact. ERNIE keeps `seq_prefix=()`.
- **Slots, CacheSpec and routing**
  - GQA slots: `k`, `v` (width n_kv·hd, heads = n_kv).
  - MLA slots: `rope_k` (64, interleaved rope), `latent` (512), `index` (128, partial rope, 21 layers, `trainable=False`).
  - **Routing (critic #1):** `rope_k←(rope_k)`, `latent←(latent)`, `index←(rope_k…, latent…)`, in slot-major input order.
  - Feature groups come from routing by union-find: GQA `{k},{v}`, MLA `{rope_k, latent}`.
- **ModelAdapter** (GqaAdapter, MlaDsaAdapter)
  - Methods: `cache_spec_for`, `load(spec, placement, train)`, `prefill` (chunked), `forward`, `to_slots`, `from_slots(frozen=)`, `new_decode_state`, `decoder_layers`, `grad_context` (fp8_input_grads), `o_proj_inputs`.
  - Capability methods: `attention_probe` (ATTENTION_OUTPUT, GQA only), `attention_mass` (ATTENTION_SCORES, both), `per_layer_capture` (ATTENTION_PROBS, GQA only).
  - Capability checks run on CPU at `kvt run --plan`.
  - `placement.py` is the single byte-balanced device map + `sync_all`.
  - tf5 native `ministral3` replaces the custom class. A small override is added only if the golden check fails. The per-tensor FP8 streaming dequant and the key-prefix remap stay.
- **SlotMap artifact**
  - Per (target layer, slot): `inputs`, `W` fp32, `x_mean` [G, d_in] (G=1, or G=heads for rwridge), `y_mean` (also the GLM index intercept), optional mlp residual (activation recorded).
  - `apply()` keeps the centered form and uses the same per-head einsum layout as `mapper.py:1273` (critic #7), so bf16 eval arithmetic matches today's.
  - Eval `map_dtype` defaults to bf16 and is part of the result key. Training goes through `TrainableMap` (fp32) and `fold()`.
- **Methods**
  - Stage1 plug-ins: `reldepth_ridge` (per-slot intercept none/fit/auto, where auto = held-out NRMSE as in GLM), `topk_ridge`, `rwridge` (both + canonical `select_k`), `recolor`.
  - Stage2 plug-ins: `kl_distill` on `train/loop.py`, and `attn_calib`, which keeps its **own per-layer-group loop + post-hoc snapshot selection** (critic #2) and shares only PatienceTracker, the held-out KL evaluator and Checkpoint.
  - Presets in `configs/methods/`: kvlingo, heterofold, ridge, rwridge.
  - **Task presets are generated one per bench from each `1013_task_*.json` with every value explicit, nothing derived** (critic #3). There is one round-trip test per bench.
  - Any stage1 × stage2 combination is legal if its capabilities pass.
- **Stage-2 sub-configs**
  - `DataConfig` = SelfStudy | Traces (per-bench `trace_tokens`) | Corpus (doc_overlap, prefix_mix, pair_shuffle).
  - `ContinuationConfig` (source stored/student, heldout_source, mode, length).
  - `AdapterConfig` (lowrank/mlp/full).
  - `LossConfig` (kl, divergence, teacher_topk, attn_out, attn_map, hidden, layer_every) → `compute_loss`.
  - `OptimConfig`, `StopConfig`.
  - Speed knobs (`[speed]`, not hashed, `"auto"`): train/heldout batch, teacher memo GPU/host, heldout source cache, recompute, prefill chunk, moments device, capture docs per forward, eval batch, ring slots.
- **DocSource**
  - `pool:<pinned jsonl>` with per-family quotas. generic-mix-v1 = code/meetings/web/puzzles/chat × 40, so "only FineWeb/web" is `families={web=200}`.
  - `hf:<dataset>@<rev>:<split>:<field>` streams text docs that reach `context_len`. This is the one small builder that replaces the deleted fineweb code.
  - `task:<bench>` uses natural-length docs and a token cap.
  - The stage-1 doc-set sha is part of `run_key` and `stats_key`.
- **Generator + answer sets**
  - `GenRequest` / `GenResult` / `Generator` with backends `hf` and `openrouter:<named endpoint>`, defined in `configs/openrouter.toml` with `rpm`.
  - A hot-disk fcntl rate limiter is shared across steps (critic #22).
  - Native prompt-token *counts* are compared and recorded, not hard-asserted (critic #23).
  - Answer sets live at `policy/<receiver>/<answers_key>/{header.json, rows.jsonl, _raw/}`.
    - The header holds receiver identity, prompt set id+sha, gen cap, sampling, thinking rule, chat, backend, and the seed rule `item_seed(0, legacy fit index)` with the row↔index mapping written out (critic #8).
    - Rows resume one at a time and the set can be extended.
- **Results (RowLog)**
  - Header plus append-only rows. Flush every 32 rows or 30 s and on SIGTERM. The tolerant reader drops a torn last line and never rewrites a file it couldn't read. Rows dedup by id.
  - Shards are unioned; retry rows have `pass="retry"`.
  - `ResultRow` adds `looped`, `think_closed`, `context_tokens` and `sampler` (critic #4).
  - `result_key` = eval protocol (incl. split ctx/full, critic #14) + arm (native/qonly{model, backend} | mapped{map digest, map_dtype} | control{ckpt digest}).
  - Excluded from the key: n, batch, GPU, versions.
- **Durable tree** `/workspace/kvt` = `data/ policy/ stats/ maps/ controls/ results/ resume/ runs/ migration/`. Hot is `/root/kvt` and is never pushed (weights, venvs, captures, teacher, tokcache, scorer envs, ledger).
  - Push is a single writer from a local snapshot (copy → hash → upload, sidecar last). The ledger replaces rsync, there is no `--delete`, and resume state goes in A/B slots.
  - Restore is a serial reader that copies only what the DAG needs.
  - The eval dataset caches, DevEval repos, nltk punkt, BCB refs and the Qwen3-1.7B *filter tokenizer* (critic #13) are declared data pins.
- **Runner**
  - DAG per job: scorer_env → answers / traces (eval protocol `traces`: budget rule, no retry) ∥ stats → fit → eval screen (100) → score → plot → eval full → score → plot. Natives (screen → full) and controls are independent nodes; shared outputs collapse into one node.
  - Resources come from the pair `[layout]`, using contiguous GPU sets. Each step is a `python -m kvt step <key>` subprocess.
  - sqlite ledger with pid + heartbeat. 3 retries with backoff. On OOM, only the `auto` speed knobs are halved. Scoring runs only after rc==0.
  - Commands: `kvt status`, `kvt stop --finalize|--pause`.
- **Plot:** `kvt plot` with `kind=pair|ladder`.
  - Exact paths come from config (no globbing). Paired doc-clustered ClusterBoot is bit-compatible with `reason_ci`.
  - Screen mode uses the common prefix and shows pending k/N.
  - The footer lists backend, GPU and code commit per arm, with mix warnings.

### Example: what a new agent edits
- **New pair of existing model types:** a `configs/models/<x>.toml` (if the checkpoint is new), then `kvt smoke --model x`, then copy and edit a `configs/pairs/*.toml`, add `[[jobs]]` to a pipeline, and run `kvt run --plan`. No Python.
- **New model type:** `kvt/models/<family>.py` (the adapter ABC), an `ADAPTERS` entry, a `routing()` case, a chat format, and a tiny fixture config. The contract test suite then covers it. Method, trainer, eval and plot code never change.

## Speedups (exact up to float/GPU noise; estimates only, timing later)
| stage | change | est. speedup |
|---|---|---|
| stage 2 | padded batching for train+held-out (today `loss_many` falls back to batch 1 on every sup1k doc) + batched source prefill | 2–4× s/step on Qwen/ERNIE, 1.3–2× on Mistral/GLM |
| stage 2 | held-out source-prefill cache, GPU teacher memo, recompute off when memory allows | 1.3–2× |
| stage 2 | held-out teachers persisted on hot disk | restarts / refits skip 100 teacher passes (GLM: hours) |
| stage 1 | streaming capture (no 100–184 GB `/dev/shm` capstore), durable nu-free fp64 moments | a ν / fitter / Recolor variant re-solves in minutes instead of a 15 min–3.5 h recapture |
| stage 1 | GLM 2 docs per forward (equal length) | ~1.3–1.5× capture |
| answers / natives | per-row resume, length-bucketed slots (replaces `65536 // longest`), CUDA graphs on by default for dense single-GPU models, async next prefill | 2–3× on long-prompt groups |
| evals | ring sized per pass (not by the longest prompt in the bench), static MLA+index decode state (replaces the per-step DynamicCache copy), item sharding across free GPUs for 1-GPU receivers | GLM decode ~3–5×; Qwen 1.3–2× per GPU, × #free GPUs |
| choice QA | batched options | ~2× |
| pipeline | natives + screens scheduled early, CPU scoring concurrent, ledger push instead of a whole-mirror rewrite every 600 s (no `-t` on geesefs) | wall clock; tens of GB/h less `/workspace` writing |

## Execution (ultracode: each phase is a Workflow; a read-only critic runs between phases)
Ground rules:
- The old code is read-only at `~/kvt_ref` (`git archive` of the tag, a plain directory, not a worktree).
- Old code is run only in a **separate process** (`PYTHONPATH=~/kvt_ref`, cwd outside the repo) to dump fixtures. Golden data lives under `tests/golden/<agent>/`.
- Phase-1 files are read-only in phase 2; interface change requests go to `scratchpads/cleanup/ifc_<agent>.md` and the lead applies them between waves.
- The lead commits each agent's paths after its CPU tests pass.

**Phase 0 (lead, serial, this VM)**
1. Check free disk on this VM (`df -h ~`).
2. Move untracked files to `~/kvt_untracked_20261019/`.
3. Commit the 3 dirty files, create the tag, **push the tag only**. Save memory: "never push main; lily only; push after the gate".
4. Export `~/kvt_ref`. Copy design.md / critic.md and the live run configs (1017 sup1k, 1018 glm5 ν8/ν16, the 1013 task JSONs) to `scratchpads/cleanup/`. Rebuild the Mistral rcs on this VM from `mk_runconfigs.sh` logic, asserting `f6d4a0544319` / `fdbb2bdf6ef3`.
5. `git rm` the non-kvt material and the old kvt/tools/tests/sweeps. Add the root `pyproject.toml` + `uv.lock` (tf 5.20.1, every dependency frozen now, incl. httpx, math_verify, rouge-score, ruff). Run `uv sync` and an import check.

**Phase 1 (1 architect agent, serial): frozen interfaces, fully implemented**
- Files:
  - `config/*`, `paths.py`, `store/{atomic,rowlog,checkpoint}`, `models/{base,registry,rope,chat,placement}`, `engine/base`, `maps/artifact`, `methods/base`, and every `*/base.py`;
  - concrete dataclasses and on-disk schemas for DecodeState, PrefixProvider, ForwardOut, AttnProbe, CaptureSet, TeacherMemo, Stage2Data, StudentOut / TeacherOut, ResultRow, the control-ckpt format, the stats file, the answer-set header/rows and the score file (critic #9);
  - the 12 model TOMLs, openrouter.toml, method presets incl. the per-bench task presets, all pair TOMLs, `configs/evals/*.toml` (split per group so phase 2 can own entries), the pipelines;
  - tiny fixtures (Qwen3, Ministral3 + yarn, ERNIE interleaved, Glm4MoeLite, GlmMoeDsa in bf16), FakeAdapter, the contract test suite;
  - stubs for every phase-2 file.
- CPU tests:
  - config round trip, with presets reproducing every field of rc-8660e1807241 / 0d2800dd76de / the Mistral rcs / 1013 tasks;
  - RowLog torn line, dedup and shards; checkpoint A/B;
  - SlotMap apply / digest; RoPE round trip per convention; chat ids vs `apply_chat_template`.
- **Critic #1:** interfaces vs decisions, the dropped-field list, leftover compat code, missing capabilities.

**Phase 2 (parallel workflow; disjoint ownership; each agent owns `tests/<area>/` + `tests/golden/<agent>/`)**

Wave 1 runs in parallel:
- **A, GQA:** `models/{gqa,fp8_dequant}`. Qwen / Ministral3 / Mistral3 / ERNIE on tf5; contract suite.
- **B, MLA:** `models/{mla_dsa,mla_absorb,fp8_grad}`. Chunked = unchunked, absorbed = eager, static decode state, attention_mass. The fp8 kernel test moves to a pod smoke.
- **C, stage 1:** `stats/*`, `methods/{ridge,select_k,nrmse,reldepth_ridge,topk_ridge,recolor,rwridge}`, plus the GLM moments converter logic spec. Moment solves = full-tensor fits; mid-pass resume = uninterrupted; the select_k rule.
- **D, stage 2:** `maps/trainable`, `train/*`, `methods/kl_distill`. Batched = unbatched (1e-5); resume = uninterrupted; LossConfig terms.
- **F, generation:** `engine/{ring,padded}`, `gen/*`. Greedy = HF; streams are independent of slots; a mocked OpenRouter covers no-fallback, drift, resume, extend and rate limiting.
- **H, evals:** `evals/*` + `configs/evals/*` entries. Item ids and prompts equal the old loaders on fixture slices; traces protocol; retry merge; shards.
- **I, scoring + analysis:** `scoring/*`, `analysis/*`. ClusterBoot bitwise vs reason_ci; scorer versions constant; harness lock hash recorded per score row (critic #21); plot on a fixture tree.
- **J, pipeline + sync:** `pipeline/{dag,scheduler,ledger,runner}`, `store/{sync,writer}`, `scripts/*`. Fake steps cover crash / OOM / retry / multi-GPU packing; push never deletes; sidecar last.

Wave 2 starts after D and H land:
- **E, HeteroFold + controls:** `methods/attn_calib`, `controls/finetune`.
- **G, data:** `data/*` (DocSource pool/hf/task, examples equal old builders by token id).
- **K, migration:** `kvt/migrate/*`, run against synthetic legacy fixtures written by the old writers.

**Critic #2 (after wave 1):** duplication, model-name branches outside `models/`, new env vars, interface drift, the bench list.

**Phase 3 (1–2 agents): integration**
- `fit.py`, `smoke.py`, `bench.py`, `pipeline/steps.py`, CLI wiring.
- Gate: `kvt run tests/e2e/tiny.toml` on CPU, with a tiny GQA pair and a tiny MLA pair through answers (local + mock OpenRouter) → fit → natives → screen → score → plot → full. A kill mid-fit must leave the table identical.
- grep gates: no `KVT_` reads outside paths/env.sh; no model names outside `models/`; no `kvt_ref` imports; no orphans; ruff clean; CPU suite < 5 min.
- **Critic #3.** Then **push lily**.

**Phase 4 (8×H200 pod; starts when the pod is free; separate checkout `/root/kvc` + roots `/root/kvt-new`, `/workspace/kvt`, without touching the other session's `/root/kvt`)**
1. Run `pod_setup.sh`; GLM weights download from minute 0. Build a throwaway tf-4.57 venv for old-code fixture dumps (critic #11).
2. `kvt migrate apply --only maps,answers,stats,traces,controls`, then verify:
   - maps to float tolerance on random inputs and a real slice;
   - the 8B map from the `/workspace` v2_sup1k copy, digest checked against its rows;
   - GLM moments via a permute/split converter (critic #18).
3. Smokes run as one `kvt run configs/pipelines/smoke.toml`; Qwen / ERNIE / Mistral run concurrently, then GLM:
   - **S1:** per-model native vs slot round trip, KL < 1e-3.
   - **S2:** migrated map parity on 20 quality_off + 10 zebralogic items (Qwen 1.7B→8B, Mistral, ERNIE): choice ≥ 19/20 same prediction; generate shares a 64-token prefix on ≥ 7/10.
   - **S3:** GLM held-out KL on 4 docs, new vs old in the same tf5 venv (< 1% rel); static-MLA greedy vs old `glm5.generate`; re-solve from migrated moments ≈ recorded NRMSE; fp8_grad kernel check.
   - **S4:** one kill-9 resume on GLM stage 1/2 and on Qwen stage 2; peak stage-1 memory on 32B and Mistral (moments_device auto, critic #19).
   - **S5:** a single 2-doc run per method (topk_ridge + select_k, recolor + attn_calib, rwridge incl. GLM, lora_kl, sft); MLA attn_calib refused at plan.
   - **S6:** 1.7B→4B mini pipeline, screen_n 10, with an injected crash.
   - **S7 (costs money; ask before running):** GLM OpenRouter parity on 20 rows.
4. `kvt migrate apply --only results,scores`, then the **bitwise plot-table gate**: the old collector over the hot copies vs the new reader on every kept bar of every plot of record. The plots of record are enumerated by file and command: 1013_p1 8B/4B/14B/32B, the ladder, Mistral core3 + full, GLM 3-eval, and the ERNIE report table.
5. **Critic #4.**

**Phase 5 (1 agent): docs.** Rewrite CLAUDE.md (roots, runner, rules 1–8 restated for the new keys, no worktree), METHODS.md (stage1 × stage2, capabilities, GLM section matching the code), BENCHMARKS.md (from evals configs) and README. Prune scratchpads. **Critic #5** checks docs vs code.

**Phase 6:** after your sign-off, delete `kvt/migrate/` and the golden capture scripts.

## Verification (end-to-end)
- CPU: the full `pytest tests/` (< 5 min) plus the phase-3 tiny e2e pipeline with a kill/resume. Run on the H200 pod via podtest.sh.
- GPU: S1–S6 on the pod (float/GPU-noise thresholds above), plus the bitwise plot-table gate on migrated results.
- Finally: re-render the 1013_p1-style plots for Qwen 8B, Mistral and GLM from `/workspace/kvt` with `kvt plot`, compare them by eye against the existing PNGs, and report.

## Flagged defaults (decided by me; say if you disagree)
- screen_n = 100 for every eval (the old GLM run screened 200; full n stays per eval, GLM first 200).
- seq_prefix only for raw sequences; chat heads own their start tokens.
- One active pod per durable tree.
- Mid-pass moments pushed at most hourly, stage-2 state every 30 min (A/B latest-only).
- Big→small bars are dropped from migrated plots.
- Migration covers only artifacts behind the plots of record.
- `timing` / `latency` / `receiver_maptime` become one `kvt bench` (prefill speedup, rule 6); not run now.
