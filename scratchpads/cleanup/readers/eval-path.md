# Eval, scoring and plotting path: reader report

Repo: `/home/xiaoqingsun004/kv_cache`, branch `lily`. Read-only. I didn't edit anything or use the GPUs.

There are two separate eval engines, which matters for any refactor:
- **Thinking off** (`kvt evaluate-benchmark`): option and letter scoring, no generation. Results go to a JSON cache.
- **Thinking on and generation** (`python -m kvt.reason`): sampled generation. Results go to JSONL files, and code and summary tasks are scored afterwards.

On top of these sit about five overlapping readers (`tools/reason_ci.py`, `tools/gen_analyze.py`, `tools/sweep1013_report.py` + `sweep1006.py`, `plot_1013_p1.arm_items`, `receiver_sweep_table.analyze`) and three plot scripts.

## 1. Evals in the 1013_p1-style plot

The groups are hard-coded in `SUPER` at `tools/plot_1013_p1.py:97-106`. Budgets are written as "first pass → out-of-budget retry". The retry budget per item is `min(retry, CONTEXT_CAP - prompt)` with `CONTEXT_CAP=32768` (`reason.py:526`).

| group | bench id | engine | thinking | n | budget | scorer |
|---|---|---|---|---|---|---|
| short off | `hellaswag`, `piqa`, `arc_challenge` | evaluate-benchmark `--option-format text` | n/a | 500 (A∩B rows) | none | mean-NLL argmin (`evaluate_benchmark._score:374`) |
| short on | `zebralogic` (Mistral: `zebralogic_cot`) | kvt.reason | on | first 200 (`reason_ci.FULL_N`) | 4096 → 8192 | in-run regex `_letter` |
| long off | `quality_d50q10`, `contractnli_d50q10`, `bamboo_paperqa_16k`, `longhealth_test`, `longbench2_28k` | evaluate-benchmark `--option-format letters --transfer-split ctx` (Mistral adds `--bos`, cache `<b>_abcd_bos`) | n/a | 500 / 500 / 84 / 200 / 97 | none | single-token letter argmax + `option_mass` |
| long on | the same five with `_think` | kvt.reason | on | all rows (round-robin over docs) | 4096 → 8192 | in-run `_letter` |
| gen off | `deveval` | kvt.reason | off (SAMPLING_NOTHINK) | 500 | 1024 → 4096 | `python -m kvt.gen_deveval score`, local harness; needs `KVT_DEVEVAL_SCORER_VERSION=deveval-score-v2-clean` (the code default is `v1`, `gen_deveval.py:91`) |
| gen off | `qmsum` | kvt.reason | off | 274 | 512 → 1024 | `tools/qmsum_score.py judge` (Gemini 2.5 Flash via OpenRouter) |
| gen off | `math500` | kvt.reason | off | 500 (Mistral: 200) | 4096 → 16384 | `python -m kvt.gen_math500 score` (math_verify venv) |
| gen off | `bcb` | kvt.reason | off | 500 (Mistral: 200) | 4096 → 16384 | `python -m kvt.gen_bcb score` (bcb venv; key `BCB_KEY` hard-coded at `plot_1013_p1.py:127`) |
| ladder extra | `deveval_think`, `bcb_think` | kvt.reason | on | 500 | 4096 → 8192 | same scorers on the text after `</think>` |
| GLM only | `qmsum_think`, `math500_think` (+ `deveval_think`, `bcb_think`) | kvt.reason | on | first 200 | 4096 → 8192 (math: 16384) | same scorers |

**Per-pair protocols:**
- **Qwen:** all 18 groups (1.7B-8B), or the ladder (1.7B → 4B/8B/14B/32B). Commands: `tools/receiver1017_pod/map_eval_jobs.sh`.
- **Mistral:** short-off and long-off groups with BOS; `zebralogic_cot`; gen thinking off. The five long `_think` benches are dropped, by your decision (`plot_1018_mistral.py:53-56`). `--batch 8`. Commands: `tools/mistral1018_pod/full_evals.sh`.
- **GLM:** thinking on only (GLM-5.3 has no thinking-off mode). Off benches dropped; gen benches substituted with their `_think` variants via `--bench-sub`; first 200 everywhere. Natives come from OpenRouter; the mapped arm is generated on the pod. Commands: snapshot `plot_full.sh` / `evals_after_fit.sh`.

**The budgets live in at least six places:**
- `ReasonBench.max_new` in `reason_benches.py`. This is misleading: zebralogic is registered at 8192 but runs a 4096 first pass.
- `gen_*.MAX_NEW` / `RETRY_MAX_NEW`.
- `task_configs.NOTHINK_RETRY_MAX_NEW:249`.
- `reason_ci.FIRST_MAX_NEW=4096`.
- `or_native.FIRST_MAX_NEW, MAX_NEW:83`.
- Every pod `.sh`.

The analyzers then work out the first pass differently: `reason_ci.FIRST_MAX_NEW` for "on", `bench.max_new` for "gen" (`plot_1013_p1.py:278`, `gen_analyze.first_max_new`). One `EvalSpec` table should replace all of them.

## 2. How the arms run and where results are cached

**Thinking off** (`evaluate_benchmark.evaluate_benchmark:474`):
- One process runs all three arms per row: B->B, A->A, then the transfer arm(s).
- Batch size 1, rows in document order. The document prefix is reused across that document's questions via `_PrefixCache:129` (one document at a time).
- `--gpus all` launches subprocess shards that split by document (`cli._run_shards:234`, `shard_rows:259`), then merges them.
- Native cache: `$KVT_CACHE_ROOT/native/<model>/<variant>.json`, where variant is one of `<b>`, `<b>_abcd`, `<b>_abcd_bos`, `<b>_bos`, `<b>_chat`. Key = `make_key({benchmark, exact_id, dtype, arm:"native", model_id, model_rev, prefill:"amortized-ctx-v1"})`.
- Transfer cache: `$KVT_CACHE_ROOT/transfer/<A>-to-<B>/<variant>.json`. The key adds the arm label (`A->B(ctx)@rc-<hash>`, `@file:<name>`, `@k<k>`, `+sink/+win/+kn`), the prefill/decode ids and revisions, and `mapper_digest`.
- The JSON cache is rewritten whole on each flush (every 60 s).
- `tools/native_eval.py` is a natives-only duplicate with the same keys.

**Thinking on / gen** (`reason.run:729`):
- Transfer arm `A->B@<cfg>`: `$KVT_REASON_ROOT/<bench>/<A>-to-<B>/<arm>-<sha10(settings)>.jsonl` (`results_path:519`).
- Natives B/A/Bq/Aq are keyed by model: `<bench>/native/<model>/<full|qonly>-<sha10>.jsonl` (`native_results_path:540`).
- Header line: `{"settings", "batch", "sampler"}`.
- Settings: `bench, arm, version, sampling, seed, max_new`, plus optional `chat` (non-Qwen only), `gpus`, `thinking:False`, `transfer_split`, `key_renorm`, `native_sink`, `map_fp32`, `map_fused`, `mapper_digest`, `prefill_lora`, `sft_digest`.
- Native settings swap `arm` for `native` + `model` and add **`batch`** (`native_settings:529`). Continuous batching doesn't depend on batch size, so the key is only historical, and it makes `--batch 8` and `--batch auto` natives land in separate files.
- Retry file: same settings + `retry_of_max_new` + `context_cap`.
- Rows: `id, arm, pred, gold, correct, finished, score, looped, gen_tokens, think_closed, think_tokens, prompt_tokens, context_tokens, text, sampler`, with optional `max_new` / `gen_ids`.
- OpenRouter natives (`or_native.arm_keys:219`) write to the same paths with `api={...}` and no `batch`.

**Scores (three conventions):**
- DevEval: sibling file `<result>.scores.jsonl`, keyed by `(id, text_sha, arm_key)` and filtered by `scorer == $KVT_DEVEVAL_SCORER_VERSION` (`gen_deveval.py:837-854`).
- QMSum, BCB, MATH: `<dir>/_scores/<result>.scores.jsonl`, keyed by `id` + `text_sha256`. BCB and MATH also use a scorer key that includes a hash of the scorer env.

**Discovery** (`reason_ci.discover:275`): glob the directory, parse each header, match `seed` + `max_new`, and choose model-keyed > most rows > newest. This is fragile:
- Several candidate files per arm are allowed (batch, gpus and api differences); the losers show up only as notes.
- When both a local-HF and an OpenRouter native exist for the same model, the choice is implicit.

## 3. The "first 100 then finish" pattern, `--examples` and retry

- `--examples N` is **not** part of the key. `run` generates only items with no row yet in the first-pass file and appends them (`reason.py:1004-1007`). So `--examples 100` and then `--examples 500` extend the same file.
- `auto_batch` is computed from the bench's **full** item set (`pad_all`, `reason.py:878`), so the native key (which contains batch) matches between the n=100 and n=500 runs.
- `--retry-oob-from F --max-new M`:
  1. Finish any missing first passes at F.
  2. Re-run only first-pass `out_of_budget` items, at `min(M, 32768 - prompt)`, into the retry file, with RNG salt `retry_of_max_new=F`.
  3. Report the per-item merge from `merge_retry:663`.
- `task_configs.py:236-241` splits this into two queue jobs (`--max-new 4096`, then `--retry-oob-from 4096 --max-new 8192`, chained `after=`). They share the first-pass file because `max_new` matches.
- **Analyzer side:**
  - `analyze_think` uses the largest common prefix that every arm covers and that is at least `SCREEN=100` (`reason_ci.py:509-517`); arms below it are "pending (k/N)".
  - `plot_1013_p1.collect:650-663` runs analyze twice (full and n=100) and merges, so a bar can carry a smaller n.
  - Gen benches need **every** item scored (or `--bench-n`).
- `--items-from N` (`reason.py:1067`) is used by no script. Two processes appending to the same JSONL have no lock and no dedup: `have` is read once at start, and `flush` appends from each process.
- No `kvt.reason` path splits items across GPUs. Today's parallelism is one queue job per GPU per bench.

## 4. The three plot scripts

- **`tools/plot_1013_p1.py`** (1178 lines) is the god-script. On top of its core it carries:
  - `--receiver` (Qwen ladder, one receiver per plot);
  - `--receiver-pair` + `--bench-sub/--bench-n/--drop-bench/--names/--tick-names/--group-note/--header-line` (Mistral, GLM);
  - `--v2*/--v2b*` (a subprocess re-run under other env roots, because the kvt roots are module constants: `v2_collect:373`);
  - `--rev*/--rev2*`, FT and LoRA arms, ridge/HeteroFold bars hidden by `--kvlingo-only`, `--extra-native`.
  - Hard-coded captions with frozen numbers (`FT_IDS:121`, `GEN_TRAIN_NOTE:126`, `ft_caption:139`) and `global SUPER` mutation (`:803-811`).
  - Readers: `collect:623` → `sweep1013_report.analyze_off` / `reason_ci.analyze_think` / `gen_analyze.analyze_gen`.
  - Drawing: `main:939-1173`.
- **`tools/plot_1018_mistral.py`** (162 lines) is a pure argv-builder wrapper around `plot_1013_p1.main` and `receiver_sweep_table.main`. Its whole content is a pair config (SRC, RECV, CFG, NAMES, OFF/ON/GEN lists, FIRST_N, header lines).
- **GLM** has no script of its own: it calls `plot_1013_p1 --receiver-pair` from snapshot shell scripts with about 20 flags.
- **`tools/plot_receiver_ladder.py`** (149 lines) has its own `draw()` (9 bars per eval) and reads through `receiver_sweep_table.analyze`, which goes through `plot_1013_p1.arm_items`. It reuses `P.SUPER`, `P.pretty` and the background colours.

**What a single plot tool could look like.** `receiver_sweep_table.analyze(regime, bench, models, maps, n)` (`receiver_sweep_table.py:114`) is already almost the right core: one common item list, `ClusterBoot`, and an `{arm: Stat}` result. Proposed shape:
- **Data model:**
  - `PairSpec(name, source, receiver(s), display names, map cfgs, extra natives, header lines)`.
  - `EvalSpec(name, bench_id per pair, regime, n, first_max_new, retry_max_new, scorer)`.
  - A `PlotSpec` listing the groups and bar order. The ladder becomes "one source, many receivers"; 1013 becomes "one pair + extra native".
- **One reader layer** `arm_values(pair, arm, eval) -> {item: value}`, with three backends:
  - evaluate-benchmark cache rows;
  - reason rows merged with their retry;
  - gen scores (`kvt.gen_<bench>.arm_scores`).
- **One `item_set(eval)` + `clusters(eval)`.** Today this logic is split across `analysis.doc_clusters`, `reason_ci.item_cluster`, and `plot_1013_p1.plotted_items:346` (which recomputes it a second time).
- **One `draw(results, spec)`.**
- Drop v2, rev, FT, LoRA, ridge/HF bars, caption generators and the subprocess env trick. Roots should be passed in, not module constants.

**Layering problem:** `kvt/analysis.py:217` imports `bench_plot` from `tools/`, so kvt depends on tools.

## 5. `gen_*` vs `gen_*_think`, and the `reason_benches` registry

- The four `gen_*_think.py` files are 13-18-line shims. They exist only because `tools/gen_analyze.py:67` does `importlib.import_module(f"kvt.gen_{bench}")`.
  - The real switch is inside each scorer, which reads `settings.bench.endswith("_think")` from the result header and scores `think_answer(...)` (`gen_deveval.is_think:832`, `gen_bcb.py:445`, `gen_math500.answer_key:275`).
  - `gen_qmsum_think` passes `bench="qmsum_think"`.
- The fix: put `scorer` and `metric/unusable` fields on `ReasonBench`, replacing `gen_analyze.GEN`/`UNUSABLE` (`gen_analyze.py:40-53`) and the shims.
- **The registry** (`ReasonBench`, `reason.py:76`) has `name, load, extract, check, max_new, note, score, thinking`, and is filled by import side effects in `reason_benches.py`. It holds about 90 entries. Most are not plot evals:
  - `vartrack`, `longreason_*`, `babilong_*`, `longproc_tsv_*`, `longbench_{musique,hotpotqa,2wikimqa}`;
  - `longhealth_think(_p1/_p2)`; old `quality_think` / `bamboo_paperqa_16k_think` (from the pre-d50q10 eval-set ids); `quality_think_train`;
  - `generic_reason`, `zebralogic_train(_all)`, `zebra_synth`;
  - `chat_arena`, `arena_humanpref_8k`, `gsminf16k_op2..30`, `logiqa2_think`;
  - `deveval_cv0-3`, `deveval_evalctx_task_*`, `qmsum_span`;
  - `<b>_task_{train,val}` registered twice (thinking-on by default at `:693-705`, then overridden thinking-off at `register_nothink_task_benches:807`).
- `_ctx_tokens_ok:428` hard-codes the Qwen 1.7B tokenizer for length filters.
- The zebra item builders are copy-pasted four times (`_zebra_items`, `_zebra_train_items`, `_zebra_train_all_items`, `_zebra_synth_items`).
- `gen_deveval.py` (1064 lines) mixes four jobs: data fetch, harness build, gold check, and splits + scoring.

## 6. Batching and performance knobs

**`reason.generate:381` (Qwen and Mistral):**
- Continuous batching over `slots` rows in one `StaticCache` used as a ring.
- Cache length = `cache_len(pad_all, max(mx, alloc_new))`, where `pad_all` is the **longest prompt of the whole bench** (64-aligned), so every step attends over the full ring for every slot.
- Full-length boolean mask; custom grouped-query attention that doesn't repeat KV heads (`_gqa_attention:282`).
- CUDA-graph `torch.compile(mode="reduce-overhead")` per (model, slots, cache_len) (`_step_fn:313`). MoE and multi-device models decode eagerly.
- **Each new job's prefill runs inline, batch 1, inside `place()`**. Every other row stalls during a long-document prefill and bridge.
- The document prefix is reused only for consecutive same-document items (`_by_document:696`).
- `--batch` defaults to 16; `auto` uses `auto_batch:585`, capped at 32, from the hard-coded tables `MODEL_BYTES` / `KV_BYTES_PER_TOKEN` / `MODEL_GPUS` (`reason.py:548-565`).
- `slots = min(nb, len(todo))`.
- Flushes rows every `KVT_FLUSH_EVERY_S`.

**GLM (`glm5.generate:159`):**
- Left-padded DynamicCache, rebuilt by a full copy whenever a row ends.
- Converts `to_dynamic` / `from_dynamic` every step, and DynamicCache concatenation copies the cache each step (quadratic traffic).
- Eager; prefill chunked by `KVT_PREFILL_CHUNK`; absorbed-MLA decode.

**evaluate-benchmark:** batch 1, no option batching (`score_continuation` per option), parallelism only by document sharding.

**OpenRouter:** a thread pool (`--workers 24`) with a cross-process rate limiter (`rate_wait:118`, 18 rpm on limited endpoints).

## 7. Model-specific branches in the eval path

- **`reason.py`**:
  - `:208-217` ERNIE whole-turn tokenization.
  - `:318-324` MoE runs eager.
  - `:399-405` dispatch to GLM generate.
  - `:526` `CONTEXT_CAP=32768` (Qwen3 limit, applied to every pair).
  - `:548-565` per-model byte tables plus `MODEL_GPUS={"mistral-128B":3,"glm5.3":7}`.
  - `:578-582` DUAL.
  - `:595` auto_batch "historical expression" branch.
  - `:752,780` `QwenRotaryAdapter` used for every family.
  - `:811-817` `--native-chat` (GLM Flash natives use their own template).
  - `:820` `settings["chat"]` written only for non-Qwen families.
  - `:847-852` GLM refuses the bridge knobs.
  - `:896-903` legacy pair-keyed native migration.
- **`arm.py`**:
  - `:59-62, 70-76, 190-195` GLM `RowCache` / prefill.
  - `:216-221` `Glm5Map` bridge.
  - `:138-141` multi-GPU placement.
  - `:160-183` `renorm_keys` (Qwen k_norm).
- **`decode.py`**:
  - `:64-69, 118-122` GLM `RowCache`.
  - `:73-77` device_map.
- **`evaluate_benchmark.py`**:
  - `:72-111, 221` BOS handling (Mistral).
  - `:203-216, 234-240, 346-350` chat-family rewrap.
  - `:338-341` GLM refuses generative rows.
  - `:171-173, 567-570` multi-GPU clock / `model_gpus`.
- **`chat.py`:** families `qwen3`, `ernie4_5`, `mistral3`, `glm4`, `glm4_0414`, `glm4_flash`, `glm5_{max,high,low}`; `KVT_GLM5_EFFORT`; tokenizer sniffing by vocabulary id (`:332-346`).
- **`reason_benches`:** `zebralogic_cot` (Mistral), `qmsum_think` / `math500_think` (GLM).
- **`or_native.MODELS:71`:** GLM only.
- **Runtime split:** the GLM pair needs transformers ≥ 5.15 (`/opt/kv-venv5`); everything else runs on 4.57.

**Dead or legacy candidates:**
- `kvt/results.py` (a fineweb-1k stride-4 reader, used only by `kvt/frontier.py`).
- Most of `kvt/evaluate.py` (only `bootstrap_ci` and `compute_task_retention` are used by evaluate_benchmark).
- `tools/deveval_score.py` (an alias).
- In `evaluate_benchmark`: `include_direct`, the `full` split, `native_window`/`sink`, the chat option format, `--fit-missing`.
- In `reason.run`: `+lora` / `+sft` arms, `KVT_SAMPLING_TEMPERATURE`, `KVT_REASON_TRANSFER_SPLIT`, `KVT_MAP_FP32/FUSED`, `key_renorm`, `--seeds`, `--alloc-new`, static-sampler compatibility.

## Open questions and ambiguities for you

1. **Canonical eval list per pair.** Is the 18-group 1013 set (plus `deveval_think`/`bcb_think`) the master list, with each pair as a subset or substitution (Mistral `_bos` / `_cot`, no long `_think`; GLM `_think`-only)? Or should every pair carry an explicit list?
2. **n per eval.** Qwen uses all rows (zebra 200); Mistral and GLM use the first 200. Should the unified default be "first 200 everywhere, then extend", or per-pair?
3. **Native from OpenRouter vs local.** If both exist for one model, which wins? Should `api` be part of the result key (separate arms), or should OR rows count as the same arm? How do we verify "same checkpoint": provider quantization (fp8) vs local bf16/FP8?
4. **GLM-4.7-Flash natives use their own chat template** (`--native-chat glm4_flash`), while the mapped arm's source prefills the receiver's markup. Keep this asymmetry?
5. **Drop `batch` from the native result key?** It breaks continuity with existing native files, unless they are migrated or renamed.
6. **`CONTEXT_CAP=32768`** for the retry cap and length rules. Should it be per pair (Mistral and GLM have longer windows) or kept at 32k for comparability?
7. **Result discovery.** Replace glob-plus-header scanning with explicit file paths derived from the `EvalSpec` + arm? This affects how old result sets are found.
8. **Which old arms and benches survive?** Specifically: ERNIE and GLM-4 (9B→355B) chat families, FT/LoRA arms, v2/rev bars, ridge/HeteroFold bars, `key_renorm`, `native_sink`, the `full` transfer split, latency in evaluate-benchmark, `chat_arena`, `gsminf`, `logiqa2`, `longproc`, etc. Should old result files stay readable (`kvt.index archive`), or can readers ignore them?
9. **Thinking-off engine.** Keep `evaluate-benchmark` (JSON cache, letters / option NLL) as a separate engine, or fold it into one runner with a common result format?
10. **Scores layout.** Standardize DevEval to `_scores/` with a scorer key? The DevEval default (`deveval-score-v1`) differs from what the plot requires (`v2-clean`), so I'd suggest hard-coding the current version.
11. **Ladder plot.** One plot with several receivers (as now), or one plot per pair plus a ladder mode in the same tool?
12. **Splitting `kvt.reason` across GPUs.** Add proper item sharding with per-shard files and a merge (`--items-from` is unused and race-prone), or keep one job per GPU per bench?