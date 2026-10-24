# CLAUDE.md — guidance for agents in this repo

Cross-model **KV-cache transfer**: a SOURCE model prefills a prompt, its KV cache is **mapped** into a RECEIVER model's
KV space by a learned map, and the receiver answers without prefilling the context itself. The toolkit is **`kvt/`**:
typed configs (`configs/`), a DAG pipeline runner (`python -m kvt run`), pinned data, and CPU tests (`tests/`).
Onboarding: `STARTUP.md`. Current state: this file's §0.

---------------------------------------------------------------------------------------------------------------------
## 0. Current state (lily-merge 2026-10-23)

* **Canonical recipe** = `docs/CANONICAL_RECIPE.md` (the one specification + decision log). Generic map per SOURCE
  adapter (`configs/recipes.toml` header; `tests/config/test_canonical_recipes.py` checks the production pipelines):
  GQA (Qwen3) `sup1k_tok` = KVLingo `sup1k` + `stage1.token_features = "embed_t_tm1"`; Ministral -> Mistral
  `sup1k_nu16_tok`; Qwen3.5 / Qwen3.8 the explicit non-token `sup1k_s2`; GLM (MLA) the explicit non-token `sup1k`;
  Gemma-4-E2B -> 31B the non-token `sup1k_nu15_p128` (docs/GEMMA4.md). Token features work for `gqa`, `qwen3_5`, `mla_dsa` sources
  (`ModelAdapter.token_features`); switch the last two after a GPU smoke. Task maps keep the non-token recipe.
* **fair-evals is the canonical eval format** (BENCHMARKS.md top): items as published, no length filters, per-pair
  windows counted in each model's own tokenizer, RULER + MRCR, suite `screen8`, by-length plots. The old format is
  legacy (tag `legacy-evals-v1`). Every result key changed on the merge (filter tokenizer removed).
* **Per-pair data, no default tokenizer** (decision 4): every pair TOML has a REQUIRED `[data]` table (`pool`,
  `prompts`) that fills the presets' `"{pool}"` / `"{prompts}"`; `check_data_tokenizers` refuses at plan time any pool,
  prompt set, task data or generated eval set counted with another tokenizer than the receiver's (the pool source
  refuses a mismatched pin at run time). Pins per pair (docs/DATA.md table, shas + commands in docs/MIGRATION.md):
  Qwen3 `generic-mix-v1` / `generic-selfstudy-v1`; every other pair its own `generic-mix-v2-<tok>` (chats in the
  receiver's template) / `generic-selfstudy-v2-<receiver>` (v1's rule in the receiver's tokens, the stage-1 pool's
  documents excluded by identity). DevEval = `eval-deveval-v2` (no length rule).
* **Chat format rule**: chats are ALWAYS rendered in the model's own chat template (`kvt/models/chat.py`), never as
  plain "User:/Assistant:" text, in training data and eval prompts; past assistant reasoning follows each template's
  own rule (`ChatFormat.render`, pinned against every template in `tests/models/test_chat_multiturn.py`). Stage-1
  chat units are rendered in each pool build's template (`configs/pools/generic-mix-v2.toml chat_render`), stage-2
  chat rows are real prior turns + the question as a new native user turn (`PromptRow.history`), MRCR is a real
  multi-turn chat; message text never carries special tokens (`chat.check_plain`).
* **No ERNIE** (decision 8): removed with its code paths (interleaved RoPE, GQA expert-parallel MoE);
  `tests/guards/test_no_ernie.py`. No synthetic needle evals, no reserved FineWeb rows.
* Migration notes, re-keys and the pin table: `docs/MIGRATION.md`. Open tokenizer issues: `docs/TOKENIZER_ISSUES.md`.

---------------------------------------------------------------------------------------------------------------------
## 1. Hard rules (do not deviate without the user saying so)

1. **Nothing about a run is assumed.** Every run-defining value is a config field (no hidden defaults; SPEC 2,
   `tests/guards/test_guard_constants.py`): a method preset (`configs/methods`), a recipe (`configs/recipes.toml`), a
   pair (`configs/pairs`), a pipeline (`configs/pipelines`) or a pinned data file's provenance. Keys hash exactly
   what defines an artifact; a new field that changes nothing is `KEY_NEUTRAL` at its default.
2. **One knob per contrast.** A contrast changes one field (plus declared couplings); list the held-fixed settings
   before queueing. More docs = same epochs.
3. **No default tokenizer or chat format.** Every token count, length rule, pool / prompt-set build, filter, eval item
   selection and chat rendering uses the pair's own tokenizer and chat format (§0).
4. **Fair comparisons.** All arms score identical items; paired differences with 95% bootstrap CIs (clusters =
   documents). Small / n.s. differences are ties ("winning = clearly winning"). Headline numbers on the eval split of
   every arm; select hyperparameters (nu, k, checkpoints) on held-out generic val loss, never on eval benchmarks.
5. **Eval-matched / domain data is per eval**: never pool benchmarks into one training corpus.
6. **Validate every new code path**: a CPU exactness test against a reference (`tests/`), then a few-example GPU smoke
   before the GPU queue uses it. Tests never regress against the branch's own baseline failing list.
7. **Never delete results, maps or data pins.** New data gets a NEW pin name (old = legacy); results of an old
   format stay on disk. Stage-1 stats / moments are recomputable caches: deleting obsolete ones to free pod disk is fine
   (user 2026-10-24; they are not pushed to /workspace by default either, `[runner] push_stats`).
8. **Report, don't decide**: experiments report measured results next to their baselines; the user makes go / no-go
   calls.
9. **Check that limits are real** (a scan window or cap is not a dataset limit).

---------------------------------------------------------------------------------------------------------------------
## 2. Git flow

* `lily` is the shared branch (other sessions push to it too). The canonical checkout on the lead VM is
  `~/kv_cache` (onetriangle); it may hold other sessions' uncommitted work: never reset / stash / checkout there.
* New experiments and multi-file changes: a branch + `git worktree` first; merge into `lily` when the CPU gate passes
  (the coordinator pushes `lily`). **Never push `main`.**
* Remote: `ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git`. Commit in small steps with a message that says what
  changed and why; artifacts never go into git.
* Pods pull with agent forwarding (`eval $(ssh-agent -s); ssh-add ~/.ssh/id_ed25519; ssh -A ...`); never sync code
  machine to machine.

---------------------------------------------------------------------------------------------------------------------
## 3. Layout

| path | what |
|---|---|
| `kvt/config/` | schema (frozen dataclasses), loader (extends, task templates, pair data slots, overrides), keys, cross-file validation (`validate.py`, incl. `check_data_tokenizers`) |
| `kvt/models/` | adapters (`gqa.py`, `qwen3_5.py`, `mla_dsa.py`), chat formats (`chat.py`), RoPE codecs, placement / layouts, thinking resolver |
| `kvt/maps/` | the slot map artifact, bridge (source prefill -> map -> receiver cache), token features (`tokfeat.py`), trainable map |
| `kvt/methods/`, `kvt/stats/`, `kvt/train/` | stage 1 (relative-depth ridge from fp64 moments, ...), captures, stage 2 (KL distill) |
| `kvt/data/` | pinned data sources, pool builder (`pool.py`), self-study builder (`selfstudy_build.py`), generated families |
| `kvt/evals/`, `kvt/scoring/`, `kvt/gen/` | bench loaders, prompts, arms, windows (`lengths.py`), generation (local HF / OpenRouter), scorers |
| `kvt/pipeline/` | DAG (`dag.py`), step bodies, runner, ledger; `kvt/store/` hot / durable store |
| `configs/` | models, pairs (`[data]` required), methods, controls, recipes, pools, prompts, evals + suites, pipelines, `globals.toml`, `data_tokenizers.toml` |
| `docs/` | `CANONICAL_RECIPE.md`, `MIGRATION.md`, `RUN.md` (running pipelines), `DATA.md`, `TOKENIZER_ISSUES.md`, `TP.md`, `SPEEDUPS.md` |
| `reports/`, `scratchpads/`, `final_plots/` | history and running notes (never rewritten) |

---------------------------------------------------------------------------------------------------------------------
## 4. Running (docs/RUN.md has the details)

* A **pipeline** (`configs/pipelines/<p>.toml`) = jobs (pair, maps, controls, evals + think, arms) and plots. The
  runner builds a DAG of steps (answers, stats, fit, native, eval, score, plot), each keyed by exactly its inputs, so
  nothing done is redone. `kvt run <p> --plan` lists the DAG and every plan error (guards included) without running.
* Commands (`python -m kvt <cmd>`): `run [--plan|--replan]`, `status`, `stop`, `step`, `fit`, `plot`, `weights`,
  `push`, `restore`, `list`, `show`, `smoke`, `perf`, `migrate`.
* Roots: `KVT_HOT` (local disk, every step writes here) and `KVT_DURABLE` (the shared volume, written only by the push
  writer); `scripts/env.sh` sets both and the venv / HF caches. Data pins live under `<root>/data/<pin>/` with a
  `MANIFEST.json` (files + sha256 + provenance); never overwrite one.
* Iterate with `evals` / `think` / `pass` in the pipeline file and `--replan` ("Choosing evals and passes" in RUN.md).

---------------------------------------------------------------------------------------------------------------------
## 5. Pods (RunPod)

* New pod: `bash /root/kvc/scripts/pod_setup.sh configs/pipelines/<p>.toml` (venv, pinned weights, restore, scorer
  envs, plan, runner). Then `source /root/kvc/scripts/env.sh` in every shell; the venv python is
  `$UV_PROJECT_ENVIRONMENT/bin/python`.
* Worktrees on a pod: `git -C /root/kvc fetch; git -C /root/kvc worktree add /root/kvc_<name> <branch>`.
* Never touch another run's `/root/kvt/{runs,results,maps,stats,resume,_hot}`; scratch goes to `/dev/shm` (delete
  after); keep >= 30 GB free on the root disk.
* `/workspace` (geesefs) wedges under concurrent heavy I/O: hot I/O stays local, one serialized writer (`kvt push`),
  no `/workspace -> /workspace` copies, probe it with `timeout`. More RAM does not fix it. PyPI is slow from pods
  (fetch big wheels from other CDNs, checked against `uv.lock`).
* CPU tests from the VM on a pod: `scratchpads/cleanup/podtest.sh` (syncs the tree, runs pytest there).

---------------------------------------------------------------------------------------------------------------------
## 6. Lessons (incidents that shaped the rules)

* Manifest rows with absolute paths made evals silently refit with defaults after a move: now evals never fit, keys
  name exactly their inputs, and a store collision is refused.
* A self-imposed scan window was mistaken for a dataset limit: check that limits are real.
* GPU fits are not bitwise reproducible run to run: compare statistically (paired CIs), never by digest.
* `/workspace` died and hung under ~10 concurrent writers: local-first writes, one pusher.
* Qwen-tokenizer defaults leaked into every pair's data (TOKENIZER_ISSUES): now `[data]` per pair + the guard.
* Plain "User:/Assistant:" chat text in a task mix was wrong: chats are always in the model's own template.
* A data mix took hours (10-24 multichat: all 3.2M WildChat rows in Python, every chat tokenized in 6 templates for 48
  docs, every cut point tokenized, one core): every builder streams in seeded order with early exit, filters cheap
  first, ranks lengths by a bound and tokenizes only what can win, runs `--jobs` workers, and builds run concurrently
  (docs/DATA.md "Fast data builds"). A new builder that scans everything or tokenizes every candidate is a bug.
* Overnight datamix (reports/1023_*): token features lift RULER (+.05-.07 on three receivers) at a small cost on
  short multiple choice; 32k stage-2 contexts, rank 64, copy- / attention-KL terms tie or lose; Mistral: many 32k docs
  beat few 256k docs (-.30); multi-hop (RULER variable tracking) stays the weak spot with thinking off.
