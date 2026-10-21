**C3 review of `/home/xiaoqingsun004/kv_cache/kvt` against R1 and R2 (read-only, nothing edited)**

**Bottom line.** R1 (the frozen core: schema, keys, paths, validate, chat, thinking, rope, base hooks, bridge) is largely done and consistent. In wave R2, only R2-mla, R2-score and R2-guards did their work. The other eight R2 agents read the relayed "hows it look" as a status question and made no edits: gqa, stage1, stage2, data, gen, evals, pipeline and migrate. So most R2 rows below are MISSING, and the package does not run end to end against the new core.

## Suite and ruff
- **Full suite** (`OMP_NUM_THREADS=2 pytest tests -x -q -p no:cacheprovider`): it stopped at collection on `tests/controls/test_ctl_golden.py`, because `kvt/controls/finetune.py:90` still builds `LossConfig(kl=...)`.
- **Collect-only pass:** 7 collection errors:
  - `controls/test_ctl_golden.py` and `controls/test_finetune.py`;
  - `data/test_data_corpus.py` (still uses `ContinuationConfig(heldout_source=)`);
  - `evals/test_traces.py` (`EvalSpec` missing 5 fields);
  - `migrate/test_migrate_controls.py` and `migrate/test_migrate_driver.py`;
  - `stage1/test_stage1_methods.py` (`DocSetConfig.select_stride`).
- **Importing every module:** 128 kvt modules, 3 fail to import, all through `finetune.py:90` (`controls.finetune`, `migrate.controls`, `migrate.driver`).
- **`tests/guards`:** 3 tests fail, listing 28 violations, and 5 are xfail. Details are in sections 4–7.
- **`ruff check kvt tests`:** clean.

## 1. Most severe: calls that will fail when the modules are joined
They import fine but raise `TypeError` or `AttributeError` when run:
1. `kvt/train/batching.py:255`: `teacher_key(...)` has no `loss_rows=`, which is now required by `keys.py:211`. This hits every stage-2 run.
2. `kvt/store/checkpoint.py:81`: `paths.resume_rel(job_key)` passes one argument, but the function now takes `(owner_key, job_key)` (`paths.py:229`). Every resumable job breaks. The store tests pass only because they pass `root=` explicitly.
3. `kvt/train/loop.py:84` reads `optim.warmup_frac`, `train/loop.py:199` reads `stop.eval_every`, and `kvt/train/losses.py:150` reads `cfg.kl`. All three fields were removed in R1.
4. Calls still using the old key signatures:
   - `answers_key(prompt_set=...)` with no `index_rule`: `kvt/gen/answers.py:118` and `kvt/migrate/answers.py:85`;
   - `stats_key(docs=...)` with no `stride`, `context_len` or `slot_schemes`: `kvt/migrate/stats.py:77`;
   - `run_key(...)` with no `slot_schemes`: `kvt/migrate/driver.py:483`.
5. `pair.evals.arms` no longer exists: `kvt/evals/arms.py` (`resolve_arms`, which also breaks R2-score's 6 plot tests), `kvt/pipeline/dag.py` and `kvt/migrate/driver.py:758`.
6. **GQA vs the new adapter interface.**
   - `GqaAdapter.to_slots(self, cache, *, stride=1)` at `kvt/models/gqa.py:461` has no `positions=`. Any caller written to the R1 interface gets a `TypeError` on Qwen, Mistral and ERNIE.
   - GQA declares no `ROUTES` or `SLOT_SCHEME`, so routing still goes through the fallback `_UNDECLARED_ROUTES` at `kvt/models/base.py:456-475`.
   - But `run_key` and `stats_key` require a slot scheme for both models.
7. **Example vs teacher_key types.** `Example.loss_rows` is `tuple[int,int] | None` (`kvt/data/base.py:77`), while `teacher_key` is typed `tuple[int,...] | tuple[bool,...]`. A contiguous `(r0, r1)` cannot express `supervise_question=true` when unsupervised header tokens sit between the question and the trace. Either the validator refuses that combination or the type has to become a mask. See question 9.

## 2. DECISIONS #15–#39
| # | Status | Where |
|---|---|---|
| 15 supervise/window/supervise_question/on_unclosed | PARTIAL | Schema DONE (`schema.py:845-883`). The mask builder in `data/examples.py` is MISSING. `train/batching.py:54,65` still reads `loss_rows` / `source_prefix` with `getattr`. |
| 16 prompt-set TOML | PARTIAL | `PromptSetConfig` (`schema.py:582`), `configs/prompts/generic-selfstudy-v1.toml` and content-hashed `prompt_sha` (`keys.py:113`) are DONE. MISSING: assembly in `data/prompts.py`, the byte-equality test, removal of `gen/answers.py:77 user_content`. Evals still read `configs/evals/prompts/templates.toml` (`evals/protocol.py:17`, `benches/__init__.py:22`), not `EvalSpec.prompt`. |
| 17 ChatFormat split/strip/join | PARTIAL | `models/chat.py` is DONE and tested on the real tokenizers (`tests/models/test_chat_turns.py`: 25 pass). Callers that still search for markers themselves are listed in section 4. |
| 18 tagged unions, absent term = off | PARTIAL | Schema DONE (`schema.py:906-1068`). No consumer uses it. The loss-term, adapter and stopper registries are MISSING (guards xfail). |
| 19 supervision details | PARTIAL | Fields and docs DONE. Drop+count and the pinned legacy `both` mask are MISSING (data). |
| 20 shared tokenizer | DONE | `registry.tokenizer_fingerprint`, `validate.py:265-270` |
| 21 evals: `n` clip, own_task | DONE in schema/validate | `MapEntry.evals` (`schema.py:1543`), `validate.py:76-108` |
| 22 stop_after_screen, takeover | PARTIAL | `JobConfig.stop_after_screen` (`schema.py:1656`). Nothing uses it in the pipeline. |
| 23 thinking resolution | PARTIAL | `models/thinking.py` and `validate.py:225-238` are DONE. Duplicates remain: `gen/answers.py:57 thinking_of`, `evals/protocol.py:55 resolve_thinking`. `gen/openrouter.py:200` still sends `{"enabled": False}`; there is no served-drift check against `reasoning_returned` and no use of `reask`. Bug: `thinking._endpoint` (`thinking.py:35-45`) treats `BackendId(kind="legacy")` as local HF, so legacy GLM sets skip the endpoint and `reasoning_returned` checks. |
| 24 RoPE B1/B2/R1–R6 | PARTIAL | rope.py R1/R2/R4 DONE (`rope.py:50,96-119,139-167`); base hooks DONE; MLA DONE (B2/R3/R5). **GQA MISSING**: B1 bf16 strip at `gqa.py:468`, B2 at `gqa.py:461`, R2 `rotary_dim=int(hd*factor)` at `gqa.py:397`, and R3 (no self-check). The provenance hash is not written to capture, map or result records (no consumer). R6 is DONE, with GQA cases xfail. |
| 25 evals vs arms orthogonal | DONE in schema (`schema.py:1626-1627`), broken in callers (section 1, item 5) |
| 26 controls presets | DONE (`configs/controls/*.toml`) |
| 29 FineWeb bars removed | PARTIAL | Presets swapped (`configs/methods/{ridge,heterofold,rwridge}.toml`). The migrate-side filter is unverified. |
| 31 docs and self-describing CLI | **MISSING, and no agent owns it** | No `docs/`. `README.md` (45 lines) is the old TrustRouter blurb. `CLAUDE.md` (265 lines) describes the OLD kvt (`runconfig`, `KVT_*` env knobs), which misleads agents. `kvt list/show/docs` don't exist; `kvt weights` and `kvt migrate` are `_todo` (`cli.py:131,177`). |
| 32 context_max | DONE | `configs/models/*.toml`; checks at `validate.py:198-245` |
| 33 no hidden constants | PARTIAL | Guard tests exist (R2-guards). 25 numeric violations remain, plus config homes R1 didn't add (section 7). |
| 34 own tokenizer only | DONE in schema (`eligibility` dropped, `schema.py:605-632`). Data code not checked against the new rule. |
| 35 clean, legacy maps under `maps/legacy` | PARTIAL | `paths.legacy_map_rel` (`paths.py:179`). Migrate still writes `paths.map_rel` (`migrate/driver.py:504`); no LEGACY.md. |
| 36 k = lowest NLL, then smaller k | MISSING | Schema docstring DONE (`schema.py:677-683`). `methods/select_k.py:34,56` still breaks ties on cosine, then time. |
| 37 `AttnCalibConfig.queries` | PARTIAL | Field DONE (`schema.py:1132`). `methods/attn_calib.py` does not use it. |
| 38 plots: all items per arm | DONE (R2-score), but its tests are blocked by `evals/arms.py` |
| 39 traces off-by-one | PARTIAL | Documented (`schema.py:864-867`, `data/base.py:62-69`). Builder and pin test MISSING. |

## 3. critic2.md
1. **GQA bf16 RoPE strip: MISSING** (`gqa.py:468`). This is still the largest numerics difference from the old code for every Qwen and Mistral fit.
2. **#24 elsewhere:** see the table. Only GQA is left.
3. **Traces off-by-one:** documented. Builder MISSING.
4. **Choice evals re-insert and re-extend per option: MISSING** (`evals/choice.py:59-60`).
5. **ERNIE MoE gets CUDA-graphed: MISSING.**
   - `gqa.py:717` still relies on `_can_compile_fullgraph`; there is no `graphs=False`.
   - `DecodeState.compile_step` is declared in base, but `GqaDecodeState` doesn't implement it.
6. **Promised speedups:**
   - shard steps MISSING (`pipeline/dag.py`);
   - capture docs per forward: `"auto"` is still 1 (`stats/capture.py:74`), MISSING;
   - async next prefill: needs a decision from you.
7. **Duplication:**
   - `free_bytes` exists (`placement.py:187`), but the old probes remain at `stats/moments.py:271-299`, `train/teacher.py:116-135` and `engine/padded.py:131-138`. PARTIAL.
   - `maps/bridge.py` exists but **has zero callers**. Five copies remain: `evals/arms.py:194-215`, `methods/select_k.py:139,150`, `train/batching.py:169,350`, `methods/attn_calib.py:306`. PARTIAL.
   - Think markers: section 4.
   - `stop_loops`: the field exists (`gen/base.py:47`), but the `getattr` at `engine/padded.py:171` and `EvalGenRequest` at `evals/generate.py:43` are still there. PARTIAL.
   - The `_order` duplicate remains (`benches/generation.py:50`, `benches/reasoning.py:33`).
   - Double prefill in select_k / topk / rwridge: MISSING.
8. **Interface drift:**
   - DONE: `dtype` in the ABC, the `Example` fields, the chat methods, the endpoint fields, the `DecodeState` docstring, and the single `stage1` job kind (`keys.py:46`).
   - harness lock: still 12 hex (`scoring/harness/__init__.py:118`), deliberately kept for legacy keys. SCHEMAS.md contradicts itself on this (line 296 says 12 hex, the example at line 302 has 16).
9. **Chunked rollouts: MISSING** (`methods/kl_distill.py:59-76`). The other items are phase-3 work.
10. **Hidden constants:** most are still there (section 7). `kl_distill.py:122` still chooses the held-out path with `isinstance(TraceData)` instead of `HeldoutConfig.path`. The trace budget rule is still `<=` (`dag.py:446`, `validate.py:36`); see question 3.

## 4. extensibility_critic.md A1
- **DONE:**
  - #1 schema; #2 (`HeldoutConfig`, `snapshot_every`, `SpeedConfig.ckpt_every_s` at `schema.py:1445`); #3; #5; #6; #10;
  - #11 key only (its caller `migrate/stats.py:77` is broken);
  - #12 hooks only (`stats/capture` doesn't call `capture_slots`);
  - #16 (`schema.py:1583,1590`); #18; #21.
- **PARTIAL:**
  - #4: `loss_rows` exists, but nobody builds it and `Batch` / `compute_loss` don't use it.
  - #7: `Bench.extract` is documented, but the `"\n\n"` joiner and context/question order are still hard-coded at `models/chat.py:346`. That duplicates `PromptTemplate.chat_joiner` and `PromptAssembly`, so there are three homes for one rule.
  - #8: `EvalSpec.prompt` and `data` exist, but the data pins aren't hashed (R1-config call #10).
  - #9: schema and key DONE, data MISSING.
  - #14: `paths` DONE; `store`, `sync` and `writer` (push never truncates, per-pod logs) MISSING.
  - #15: `validate.py` DONE; no `tests/config/bad/` fixtures (not checked whether `test_validate.py` covers each check).
  - #17: in `validate.py` only.
  - #24: the stop file is declared (`train/base.py:100`), but no record is written.
  - #25: `AGENT_BRIEF.md` still doesn't list DECISIONS.md and still ranks design.md above SCHEMAS.
- **MISSING:**
  - #13: `step_id` and `run_plan_rel` exist (`keys.py:236`, `paths.py:252`), but `dag.py` doesn't use them.
  - #19: no `DATA_KINDS`.
  - #20: no `STEP_KINDS`.
  - #22: plot `out` key not checked.
  - #23: no weights step.

## 5. rope_audit.md
- **B1:** GQA MISSING; MLA DONE.
- **B2:** base and MLA DONE; GQA MISSING.
- **R1:** DONE.
- **R2:** rope.py DONE; GQA call site still wrong (`gqa.py:397`), so the 3 proportional cases stay xfail.
- **R3 self-check:** base and MLA DONE; GQA MISSING. No records store the provenance.
- **R4:** DONE.
- **R5:** DONE (MLA, `routing`).
- **R6:** DONE.
- **The audit's own tests are out of date and unowned:** `tests/rope_audit` fails on 4 dynamic/longrope cases because those types are now refused. No R2 agent owns that file.

## 6. hidden_constants.md (section 2a)
- **R1-config made many single-option rules documented definitions rather than fields.** This is defensible under #35, but you asked for fields: truncate, sample_offset, lam_scale, tie_break, align_round, k_rule, `CorpusData` identity/heldout, `ContinuationConfig.rows`, optim order.
- **Real gaps with no config home:**
  - `TraceData.train_cap` (`TASK_TRAIN_CAP`, `evals/benches/core.py:27`);
  - the BENCH table (QMSUM/LB2/LONGHEALTH/MATH500/MAX_ARTICLE_CHARS);
  - the SCORER table;
  - `DocSetConfig.namespace` (`HF_NAMESPACE`, `data/sources.py:59`; the `options.py:191` salt);
  - `EvalSpec.cluster_by` / `pairing` / `retry_on` / `option_score` / `qonly_chat`;
  - `PlotConfig.require_retry_complete`;
  - judge `temperature`.
- **`SftControl` is out of step with `OptimConfig`:** it still has `warmup_frac` (`schema.py:1265`) and lacks `betas`, `eps`, `reduce`, `shuffle_salt`, `lora_init`, `precision` and `drop_looped` (L-2 to L-8).
- **Done:** `select_stride`, `solve_dtype`, `score_slots`, `scan_limit`, `mapped`, `prompt_cap`, the `TraceData` drop/keep/strip fields, `warmup_steps`/`betas`/`eps`, `LossConfig.reduce`, `HeldoutConfig.path`, `select_metric`, `EvalSpec.sampler/loop/order/prompt`, `PlotStats`, `ReaskConfig`, `index_rule` in `answers_key`.

## 7. Lists you asked for
**New duplication**
- `TRACE_MARGIN = 64` (`config/validate.py:63`) vs `TRACE_THINK_MARGIN = 64` (`pipeline/dag.py:83`).
- The three homes for the prompt joiner (`chat.py:346`, `PromptTemplate.chat_joiner`, `PromptAssembly`).
- `maps/bridge.py` next to five hand-rolled copies.
- `placement.free_bytes` next to three probes.
- MLA's shifted-cache marker is private to `mla_dsa.py:207` (ifc_R2-mla #3 asks to move it into base).

**Model-family logic outside `kvt/models`**
- `data/sources.py:59` `"qwen3-kv-transfer-v1"`.
- `evals/benches/options.py:191` `"qwen3-kv-transfer-"`.
- `evals/benches/generation.py:33` `"<|im_start|>user\n"`.
- GLM-specific converters in `kvt/migrate/{maps.py:116-249, stats.py:29-64, answers.py:229-251, legacy.py:48-215}`. These are probably fine as legacy-format readers; see question 10.

**Think markers handled outside ChatFormat**
The literal-only guard passes because these read `fmt.think_close` rather than a string literal:
- `evals/generate.py:91-94` takes the FIRST marker for `think_closed` / `think_tokens`.
- `evals/benches/extract.py:19-20` takes the LAST marker (`rfind`). This contradicts the R1 rule ("first `</think>` ends reasoning") and the scoring code (`scoring/common.py:73`, which uses `strip_think`). Until R2-evals moves it, extraction and scoring can disagree on rows with two close markers.
- `gen/openrouter.py:251-262,352` has its own `join_turn` and served-mode check.

**Env vars:** clean.
- `KVT_DURABLE`, `KVT_HOT` and `KVT_POD` are read only in `paths.py:20-62`.
- `OPENROUTER_API_KEY` in `gen/openrouter.py:88`.
- `HOME` passed through in `scoring/deveval.py:178`.
- Subprocess env set or filtered in `pipeline/runner.py:342-344`, `migrate/gate.py:36`, `scoring/bcb.py:105` and `scoring/math500.py:79`. None of these is a knob.

**Hidden constants:** the guard list.
- `engine/padded.py:61 LOOP_*`; `gen/answers.py:51-52 REASK_*`.
- `pipeline/ledger.py:42,44 HEARTBEAT_S/STALE_S`; `pipeline/dag.py:83`.
- The eval constants above.
- Scoring `WORKERS`/`CHUNK`/`RETRY_WORKERS`/`MAX_TOKENS`/`ATTEMPTS`/`OUTER_TIMEOUT_S`.
- Guard gap: it flags only numeric literals, so string rules such as the `"\n\n"` joiner and the salts are caught only by luck.

**Broken interfaces between modules:** section 1.

## 8. Questions for you
1. **Re-run R2 with an explicit go-ahead.** R2-gqa, stage1, stage2, data, gen, evals, pipeline and migrate stopped at a status check because the relayed request was "hows it look". R2-gqa matters most: it carries the bf16 strip numerics.
2. **`supervise="both"` on never-thinking receivers** (Mistral, ERNIE). `check_supervise` allows it (`thinking.py:91-112`), while #23 literally says refuse. Which wins?
3. **Trace budget rule.** critic2 #10 asks for equality; R1 chose `<=` so the t1024 maps, trained on traces generated at a 4,096 budget, stay valid. Which wins?
4. **#37 `queries` default** is `native` vs `supervised`. It is still flagged as undecided.
5. **Should single-option hidden rules be fields?** Yes = required fields, per #33 (a); No = documented definitions, as R1 did. Also: add the BENCH and SCORER tables and `TraceData.train_cap`, `DocSetConfig.namespace` and `SftControl.warmup_steps`/`betas`/`eps`? R2 can't clear the guards without them.
6. **Who owns #31** (README, docs/, a CLAUDE.md rewrite, `kvt list/show/docs`)? No R2 row has it, and the current CLAUDE.md describes the deleted code.
7. **Who updates `tests/rope_audit`** for the now-refused dynamic/longrope types?
8. **Harness lock length:** keep 12 hex (legacy keys reproduce) and fix the 16-hex example in SCHEMAS.md?
9. **`Example.loss_rows` as a contiguous `(r0, r1)`:** is it OK to forbid `supervise_question=true` (and, under `mapped="context"`, instruction plus answer supervision with an unsupervised header between them), or should it become a bool mask now, before keys freeze?
10. **Is `kvt/migrate` exempt** from the "no model-family logic outside `kvt/models`" rule, since it reads legacy GLM formats?
11. **MLA judgment calls:** marking caches fed at shifted positions (beyond B2, one GPU sync per forward), and not marking right padding. Accept both?
12. **Eval subsets:** with `round_robin` only on the five long-QA `_think` evals, the `_off` and `_think` screens score different items. Accept that?

Files: `/home/xiaoqingsun004/kv_cache/kvt/models/gqa.py`, `/home/xiaoqingsun004/kv_cache/kvt/train/batching.py`, `/home/xiaoqingsun004/kv_cache/kvt/store/checkpoint.py`, `/home/xiaoqingsun004/kv_cache/kvt/models/thinking.py`, `/home/xiaoqingsun004/kv_cache/kvt/config/validate.py`, `/home/xiaoqingsun004/kv_cache/kvt/maps/bridge.py`, `/home/xiaoqingsun004/kv_cache/kvt/controls/finetune.py`, `/home/xiaoqingsun004/kv_cache/scratchpads/cleanup/ifc_R2-guards-R3.md`