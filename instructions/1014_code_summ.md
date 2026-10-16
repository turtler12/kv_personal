# 1014 — Generation benchmarks: code (DevEval) and summarization (QMSum), 1.7B→8B, thinking off

For the sweep agent. This adds **two benchmarks** to the 1.7B→8B (P1) comparison of `instructions/1013_sweep.md`:
- **DevEval:** write a function body, scored by running tests.
- **QMSum:** write a query-focused meeting summary, scored by key-fact recall.

Both are thinking **off**. They become **two more bar groups** in `plots/1013_p1_accuracy.png`, in a new supergroup
**"generation · reasoning off"**: code (DevEval) and summarization (QMSum).

Benchmark definitions, prompts, harness facts and the pilot are in `BENCHMARKS.md`, section "Generation, reasoning
off". Read it first. Everything not stated here follows `instructions/1013_sweep.md` (rules, CIs, health, reporting).

**Owner decisions:**
- No native gate: the pilot already showed headroom on both, so A, B and Bq are just arms.
- DevEval eval = at most 10 items per repository, from a scorable set computed once and frozen.
- Task-map targets keep truncated responses (as 1013 kept truncated traces). The maps imitate the 8B; whether the 8B
  is right doesn't matter.
- Results go in a separate report, `reports/1014_code_summ.md`.

## 0. What is new compared with 1013

1. **Free-text outputs, scored after generation.** DevEval runs tests; QMSum uses an LLM judge (Gemini 2.5 Flash,
   OpenRouter). Scoring is a separate CPU/API step after generation, never inside a `kvt.reason` generation job.
2. **Task-specific maps distill on the 8B's thinking-off RESPONSES**, its generated code or summary for the training
   items, not on thinking traces. Generalise the task stage 2 so one code path covers both:
   - thinking on (1013): target = B's trace;
   - thinking off (here): target = B's response.

   The prompt is always the eval's own (`kvt.reason.build_ids` with the bench's `thinking` flag). Everything else is
   the 1013 §3.2 recipe unchanged: loss, early stopping, budgets, configs.
3. **The same context / question split as every 1013 long-context benchmark.** A prefills only the context (the code
   file / the transcript), and the map transfers it. The question, the empty think block and everything B generates
   are B's own, native (`build_ids`: A's span = chat header + context).

## 1. Benchmarks, eval sets, arms

| | DevEval (code) | QMSum (summarization) |
|---|---|---|
| eval-bench id (`kvt.reason`, `thinking=False`) | `deveval` | `qmsum` |
| context (A prefills) | ```` ```Python\n<the target's file above the target function>\n``` ```` | the meeting transcript as `speaker: content` lines, kept verbatim (including markup such as `{disfmarker}`, `{vocalsound}`) |
| question (B, native) | `Please complete the <f> function based on the code above.\n\nThe code to be completed is:\n```Python\n<signature + docstring>\n```\n\nCompleted code:` | `Answer the following query about the meeting above in about 80 words.\nQuery: <query>` |
| length rule (eval AND training) | prefill span (`kvt.taskdata.prefill_text`) ≤ 28,000 tokens; nothing is ever truncated | same |
| eval set | the frozen scorable set (§2); repositories in hash order, **at most 10 items per repository** (the first 10 of that repository's items in item hash order), until 500 items | every **test** query of the original release that passes the length rule: **274 queries / 34 meetings** (one test meeting is 33.8k tokens) |
| item ids | DevEval `namespace` | positional: `<meeting file>#g<i>` / `#s<i>` (one test meeting repeats a query text) |
| n | all rows in the first pass (thinking off scores everything; 1013 §2) | all rows |
| clusters (bootstrap, `meta["document"]`) | repository (`project_path`) | meeting |
| score | pass@1 (DevEval `pass_k.py`) | key-fact recall (Gemini 2.5 Flash), plus ROUGE-L and mean words |
| generation commands | `--retry-oob-from 1024 --max-new 4096` | `--retry-oob-from 512 --max-new 1024` |

**How the retry flags work:** in `kvt.reason`, `--retry-oob-from X` is the first-pass budget and `--max-new Y` is the
budget for re-running only the `out_of_budget` items. Pass the same first-pass value to `tools/reason_ci.discover`
(`first_max_new`).

**DevEval prompt vs the pilot:** the pilot used DevEval's official prompt, which begins with "Please complete … based on
the contexts above the function" *before* the code. Here that sentence moves into the question, so the transferred
context is pure code.

**QMSum Bq vs the pilot:** in `kvt.reason`, `Bq` is the identical question with no context ("…about the meeting
above"). The pilot reworded it, so its Bq numbers aren't comparable.

**Arms** (all on the identical items):

| arm | what |
|---|---|
| `A` / `B` | 1.7B native / 8B native |
| `Bq` | 8B, question only (the no-context floor) |
| generic maps | ridge / HeteroFold / KVLingo: the existing 1013 P1 generic maps (`rc-9e9550b4a812`, `rc-aba17df13c7f`, `rc-a11b3dc31fd7`); reuse, no refit |
| task maps | ridge / HeteroFold / KVLingo task-specific, one set per benchmark (§3) |

No LoRA arm.

**Decoding:**
- `kvt.reason` thinking-off sampling (`SAMPLING_NOTHINK`: temperature 0.7, top-p 0.8, top-k 20), `--seed 0`, one sample
  per item.
- `--batch auto`, the same value for the first pass and the retry (the 1014 8B→32B convention).
- The pilot was greedy, so the pilot numbers aren't directly comparable.

## 2. Data build (CPU; once; under `$LOT/hf/kvt-raw/{deveval,qmsum}/` with a pinned manifest)

**DevEval:**
- **Pins:**
  - GitHub `seketeam/DevEval` commit `c1653455e0a1`: `data.tar.gz` and `Experiments/prompt/local_completion/gpt-4-1106_prompt.jsonl`. Context and question are cut from that prompt at "The code to be completed is:"; the file part is the `contexts above`.
  - HF `LJ0815/DevEval` revision `16ff740d87f5`: `Source_Code.tar.gz`.
  - 1,825 items, 115 repositories.
- **Harness on LOCAL disk** (`/root`; check the 30 GB container disk):
  - `/dev/shm` is noexec on RunPod, and `/workspace` is too slow for the per-item file swaps.
  - Python 3.9 venv with exactly the `BENCHMARKS.md` pins (`setuptools==68.0.0`, `pip==23.3`, `pytest==7.4.0`,
    `pytest-runner==6.0.0`, `func_timeout==4.3.5`, `psutil`, `tqdm`, `requirement.txt`).
  - Set `NLTK_DATA` as the DevEval README says.
  - Network is needed: each repo fetches its eggs on its first test, and DevEval's 60 s limit includes that fetch.
  - Run DevEval's `check_source_code.py` before every harness run, because a crash can leave swapped `tmp_*` files.
  - Copy gold and score logs to `$LOT/kvt/reason/deveval/`.
- **Scorable set, computed ONCE and frozen.** Gold-check every item (`tools/gen_pilot.py gold --workers 16
  --retry-workers 8`): repositories in parallel, items within a repository sequentially, TimeOut items re-run once.
  - Scorable = reference result `Pass`.
  - Strip the `" (retry)"` suffix when counting failure kinds.
  - Freeze the result as `deveval_scorable.json` and record its sha256 in the manifest.
  - Eval AND training use only scorable items.
  - Report scorable / total and the counts per failure kind.
  - The pilot's partial gold run isn't reusable (it ran 48 repos at once).
- **Split by repository:**
  1. Order repositories by `sha256("deveval-v1" + project_path)`.
  2. Eval = up to 10 scorable, length-fitting items per repository (item order `sha256("deveval-v1" + namespace)`), in
     that repository order, until the eval has 500 items.
  3. Training pool = every scorable, length-fitting item of the repositories NOT used by the eval. An eval repository's
     leftover items are not used anywhere, so no repository is shared.
  4. Val = 10% (4–100), chosen **by repository** with the 1013 rule (`kvt.taskdata.choose_val_docs` over repositories).
  5. Training items: seeded order, cap 1,280 item-views.
- **Code: two grouping levels.**
  - `meta["doc_id"]` stays the per-context id. Each DevEval item's context is a different file prefix, and
    `calibrate_traces` caches one prefix per `doc_id`, so a repository-level `doc_id` would silently reuse the wrong
    prefix.
  - Add `meta["group"] = project_path`. Use it for the eval split, the val split and the eval-overlap check.
  - Set `meta["document"] = project_path` on eval items, so `tools/reason_ci.item_cluster` clusters by repository. Add
    "repos" to `cluster_noun`.
- **Task stage-1 corpus** (ridge task; stage 1 of HeteroFold / KVLingo task):
  - **train-split repositories only:** for every file, its LONGEST training-item context. Shorter prefixes of the same
    file are (almost) contained in it; a shorter fenced prefix differs only by its closing fence.
  - Store this list separately in the task file: `task_documents` returns every split document, while `task_items`
    needs per-item contexts.
  - ≤ 28,000 tokens each, stride 1, token cap 6,553,600 (1013 §3.2).
  - Ridge's k-selection documents = the longest val-item context per val-repository file.

**QMSum:**
- **Data:** original release, GitHub `Yale-LILY/QMSum` commit `83d7768c1f2b4dfeb091385d3dc7e239b8e5bb7e`,
  `data/ALL/{train,val,test}` (162 / 35 / 35 meetings; 1,257 / 272 / 281 queries; the test answers are in the release).
  This is a new loader: the pilot used SCROLLS validation.
  - Transcript = `meeting_transcripts` rendered `speaker: content`, verbatim.
  - Queries = `general_query_list` + `specific_query_list`; reference = their `answer`.
- **Eval:** the 274 test queries that pass the length rule (34 meetings).
- **Training pool:** every query of the release's train + val meetings that passes the length rule (≈ 1,230 + 259).
  The release's `val` split is pooled into training. Our val = 10% (4–100) of this pool, chosen **by meeting**. Run the
  1013 eval-overlap check. Training items: seeded order, cap 1,280.
- **Task stage-1 corpus:** the training meetings' transcripts (≤ 28,000 tokens, stride 1, the same cap). Ridge
  k-selection = the val meetings' transcripts.
- **Key facts for the eval references:**
  - Extract once with Gemini 2.5 Flash via OpenRouter: model id pinned, temperature 0, the reasoning setting pinned,
    prompt = `tools/gen_pilot.py JUDGE_FACTS`.
  - Assert every eval item has 2–8 facts; retry, else stop and report.
  - Check `finish_reason` (Gemini's reasoning can use up a small `max_tokens`).
  - Freeze in `$LOT/kvt/reason/qmsum/keyfacts_gemini-2.5-flash.json`, with a header: model id, reasoning setting,
    date, prompt sha256.
  - Every arm is judged against this one frozen list.

**Registries** (each needed, or `stats` / `task_corpus.pin` / the job generators fail):
- `kvt/reason_benches.py`: register `deveval`, `qmsum` and `deveval_task_{train,val}`, `qmsum_task_{train,val}` with
  `thinking=False`, `max_new` = the first-pass budget (1024 / 512), `extract=lambda t: t.strip() or None` and
  `check=lambda p, it: p is not None`, as `chat_arena`. Today `_register_task_benches` would register them with letter
  extraction, `max_new=4096` and thinking on: override it for these.
- `kvt/taskdata.py`: `TASK_BENCHES`, `EVAL_BENCH`, `CANDIDATES` and `EXPECTED`.

## 3. Task-specific maps (one set per benchmark; 1013 §3.2 recipe except the targets)

- **Targets:** B (8B) generates on the training + val items.
  - Thinking off, the eval's prompt, `--seed 0`, `--batch auto`, `max_new` = the first-pass budget (1024 / 512).
  - Only as many training items as can be used (≤ 1,280 in the seeded order), plus val.
  - **Keep `out_of_budget` responses** (truncated, as 1013 kept truncated traces). Drop only `looped` / empty rows, and
    count them.
  - The target rows are the response's tokens. The `<|im_end|>` stop token is **excluded**: the stored text keeps it,
    so strip it before tokenising.
- **Stage 2 (HeteroFold, KVLingo):** exactly the 1013 task recipe, with "trace tokens" = the first `T` tokens of B's
  **response**.
  - T = 1,024 for DevEval and 512 for QMSum, or the response length if shorter.
  - Per-item mean over those rows, then the mean over items.
  - Early stopping on the val items' response KL through the current map: check every 40 items, patience 4, cap 1,280
    item-views.
  - Constant lr after 5% warmup, rank 16, lr 3e-4, KVLingo batch 8 / HeteroFold batch 1, seed 0.
- **Ridge task:** stage 1 only (as 1013).
- **Code changes that make the thinking-off path work** (today's code assumes thinking-on traces):
  - `kvt/task_stage2.py`:
    - `trace_file` matches only `max_new == trace_tokens + 64`; for thinking-off benches, key it by the bench's
      `max_new`.
    - `build_trace_items` must call `build_ids(tok, it, thinking=bench.thinking)` and strip the stop token.
    - `trace_meta` should also record the dropped-empty count and the `out_of_budget` (kept) count.
  - `kvt/taskdata.py`: `TRACE_CMD` / `stats` assume thinking on and 1,088 / 4,096 budgets. Use the per-bench budget and
    the thinking-off template.
  - `kvt/task_configs.py`: `task_jobs` hard-codes `--max-new 4096` / `8192` and `--examples on_examples`. For these
    benches use the per-bench budgets above and all rows.
  - Add a config field only if needed, hashed only when set away from its default (1013 hash-stability rule).
  - A 2-item GPU smoke for each new path (owner's standing rule: a GPU smoke is enough).
- **HeteroFold memory (DevEval):** about one context per item, so the per-document captures are large (≈ 8 KB per token
  per layer; tens of GB per layer at 1,280 items). Expect many layer groups and size the host budget
  (`KVT_JOB_MEM_GB`) explicitly.
- **Tiny-data flags** as 1013: report the training/val items used and passes per item.

## 4. Scoring (after generation)

**One `.scores.jsonl` per result file** (first pass and retry are separate files):
- Each row is keyed by item id + the sha256 of that row's generated text + the model / arm.
- Native result files are shared across pairs, so key them by model, not by a pair-relative arm name.
- The analyzer merges first pass + retry with `kvt.reason.merge_retry`.
- Each row also records the scorer version; QMSum rows add the judge model and the key-fact file hash.

**DevEval:**
- New wrapper around `tools/gen_pilot.py extract_body` / `run_pass_k`. `cmd_score` today is one sequential call with no
  TimeOut retry.
- Tag per (arm, repository); repositories in parallel (≤ 16); items of one repository sequential.
- Never run two scoring jobs on one `Source_Code` copy at once.
- Re-run TimeOut once at ≤ 8 repositories.
- **Extraction:** the longest fenced block (` ```python `, ` ```py `, ` ```python3 ` or bare), else the whole reply. If
  it defines the target function, take its body without the docstring, else the block as the body.
- **Report per arm:** no code block / unparseable / empty body (DevEval scores an empty `pass` body as Error) / looped
  / out_of_budget after the retry. All of these count as wrong.

**QMSum:**
- Per arm per item, the judge returns the supported fact numbers. Recall = supported / total.
- A reply with no parsable list, empty content or a truncating `finish_reason` = **missing, not 0**. Retry with
  backoff. If it's still missing, mark the arm incomplete; never score a missing judgment as 0 silently.
- Out-of-budget (after the retry), looped or empty answers score recall 0. Count them.
- Also compute ROUGE-L (stemmed) and the answer length in words.

**OpenRouter key:**
- The owner places it at `/root/.openrouter_key` on the pod (local disk, chmod 600). The scorer exports it as
  `$OPENROUTER_API_KEY` into the scoring job's environment only.
- Never put it in `kvenv-gpu.sh`, the repo, a log, a results file or `/workspace`, and never print it.
- If it's missing, stop QMSum scoring and ask.

**Health (1013 §7, adapted):** per arm, after the first pass + retry, if looped + unusable output > 30% (DevEval: no
block / unparseable / empty; QMSum: empty), stop extending that arm and report it. Also report B's out-of-budget rate
when it's > 10%.

## 5. Plot and report

**Plot: `tools/plot_1013_p1.py`.**
- Add a fifth supergroup **"generation · reasoning off"** after "long context · reasoning on":
  - **DevEval (code):** y = pass@1;
  - **QMSum (summarization):** y = key-fact recall.
- Bar order and colours as the other groups: A, generic ×3, task ×3, B. No LoRA bars.
- **Bq floor:** draw `Bq` as a **dashed dark-grey** line across each group, legend "8B without context". Don't use the
  light-grey chance style. `chance()` must return None for these two (its option-line regex would run on code).
- **Group labels:** `n=<items> items, <clusters> repos` / `… meetings`, the metric name ("pass@1", "key-fact recall"),
  and for task maps the training data, phrased as `<files> files / <repos> repos, <items> items` for DevEval and
  `<meetings> meetings, <items> items` for QMSum.
- Change the y-axis label to "score (accuracy / pass@1 / key-fact recall)".
- **Code:**
  - `collect()` knows only the off / on regimes: add a gen analyzer that reads the per-item scores (continuous recall
    for QMSum) with the same clustered bootstrap;
  - add `PRETTY` / `TASK_OF` entries;
  - in `cfgs.json`, use the keys `task:deveval` / `task:qmsum`.

**Report: `reports/1014_code_summ.md`** (linked from `reports/1013_sweep.md`). The same tables as 1013 §8:
- score with clustered CIs;
- Δ vs A and vs B;
- gap closed (map − A)/(B − A);
- task − generic, paired;
- the method-vs-method tables;
- outcome counts (first pass → after retry);
- training cards;
- QMSum: ROUGE-L and mean words per arm.

Add a gen list to `tools/sweep1013_report.build_report`, or write the report with a small dedicated tool; say which.
Headline numbers are judged against **A** (the 1.7B alone), as in 1013.

## 6. Order of work

1. **Code + registries** (§2–§4), with GPU smokes.
2. **Data build (CPU):**
   - DevEval: gold check → frozen scorable set → splits;
   - QMSum: loader → splits → frozen key facts.

   Commit the stats to `BENCHMARKS.md`: n eval, clusters, n train / val, length percentiles.
3. **Eval arms:** `A`, `B`, `Bq` and the 3 generic maps on both eval sets, then scoring.
4. **B responses** on the training + val items (thinking off).
5. **Task maps** (3 × 2) → evals → scoring.
6. **Plot + report.**

## 7. Not in scope

- Thinking on for these two.
- 8B→32B.
- A LoRA comparison arm.
- Any change to the existing 1013 benchmarks or their results.
