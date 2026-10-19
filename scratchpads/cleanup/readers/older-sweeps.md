# KVLingo method-optimisation experiments (10-06 to 10-18): read-only report for the planner

Nothing was edited. Sources read: reports 1006_hetero_kvlingo (head), 1010, 1013, 1014_length, 1015_generic_screen_final, 1015_why_long_output (§9–10), 1015_finetune_vs_transfer, 1016, 1017_receiver_size, 1017_big_to_small, 1017_benchmark_coverage, 1018_nonqwen_generic; instructions/1013_sweep.md; scratchpads/1018_sink_qwen_notes.md; sweeps/README.md and the key sweep JSONs; METHODS §10.4–10.5; CLAUDE.md. The kvt import graph was parsed with AST, with no repo code executed.

---

## (1) What the experiments concluded

| Knob / question | What was tried | Result | Evidence |
|---|---|---|---|
| **Method family** | ridge (top-k R² layers), HeteroFold (Recolor + attention calibration), KVLingo (relative-depth ridge + KL adapter) | **KVLingo won.** HeteroFold's calibration stage added nothing over its base (1006). Ridge thinking-on runs looped and were health-stopped (1013). Every later study uses only `ridge_distill`. | 1006 TL;DR; 1013 Update 3 |
| **Generic vs task map** | Generic FineWeb map vs per-benchmark map trained on the receiver's traces | With thinking on, task maps clearly beat the 1.7B on 5 of 6 benches (ZebraLogic .79 = 8B). The old FineWeb generic map hurt with thinking on. Later the G2n8 generic map closed most of that gap. ZebraLogic is the one place a task map is still needed. | 1013; 1016 §4 |
| **Stage-1 corpus** | FineWeb-only vs `domain:generic-mix` (code / meetings / web / puzzles / chat, 40 docs each) | **generic-mix won.** DevEval context loss .322 → .231, K/V R² .31/.15 → .53/.39. | 1016 §3; 1015 §9.4 |
| **Eval-matched / domain corpora** | `evalmatched:<b>`, `domain:gutenberg-fiction` / `atticus-contracts` / `edgar-10k` | Helped only ContractNLI (ridge). **Dropped.** | 1006 §2b; CLAUDE §8 |
| **Stage-1 docs × length** | 200 × 32,768 tokens at stride 16 (≈409.6k rows); 65M-token stream tested for ν | Kept at 200 × 32k. A larger base (65M tokens) only helps ν 16, and that version was worse after stage 2 (G4n16s65). | 1015 §9.12; 1016 §3 |
| **Stride** | 16 for generic; 1 for task maps | Never re-tuned: "kept from KVLingo defaults". | 1016 §3 last bullet |
| **ν (source layers per target layer)** | 2 / 4 / 6 / 8 / 12 / 16 / 28 | Validation picked ν 16 on 65M-token bases and ν 12 on the pool. **ν 8 kept by user decision** (cost / simplicity). Mistral: ν 16 + BOS won (DevEval +.042\*). GLM: ν 8 config with a ν 16 alternative queued. | 1015 §9.12; 1016 §3; 1018 §2.4 |
| **Centering** | centered vs uncentered ridge | Uncentered (paper form). Never ablated. | 1016 §3 |
| **λ** | 0.01 only (RunConfig refuses others) | Fixed by rule. | CLAUDE §4 |
| **Stage-2 data** | FineWeb next-token text; FineWeb on-policy (8B samples); AM-Qwen3 235B responses (amR); repeat / restatement; 8B's own answers to "self-study" instructions over real contexts | **8B's own answers to generic-selfstudy prompts (G2) won.** Real following text (G2n8text) was worse. 235B answers (G1n8) were worse on long-val (+.026) and on ZebraLogic (.425 vs .510). Repeat arm: evals failed. On-policy FineWeb did not fix ZebraLogic. | 1014 rounds 0–3; 1016 §3 |
| **Mapped-prefix length (FineWeb era)** | 512 / 1k / 4k / 8k / 12k, mixtures | A trade-off: best when the training prefix matches the eval's context (8k − 1k: ZebraLogic −.14\*, QuALITY +.07\*). Mixtures land at the average of their parts. Superseded by natural-length chat prompts (≤ 8,192 tokens). | 1014 §5.3 |
| **Supervised length** | FineWeb 1k vs 4k; chat natural cap 4,096 (G2n8) vs 1,024 (**G2n8-sup1k**); G2n8long with a 16k cap | 1k ≥ 4k: long-val −.0034 ± .0009 at two seeds, ties on 17 of 18 evals, 44% of the supervised tokens. **sup1k is the canonical stage-2 recipe** (`rc-8660e1807241`). The 16k cap was not better. | 1015 §10.11, §10.18; 1016 header |
| **Thinking flags in stage 2** | per-family flags (puzzles / chat on; code / meetings / web off) vs every row thinking-on (H2 sup1k-think) | Per-family flags kept. H2 verdict in 1015 §10.17 (not adopted). | 1016 §3 |
| **Family mix** | equal strata vs 50% logic (G4) vs 75% logic (G5) vs no Knights & Knaves (LOGO-KK) vs added constraint-table rows (ctab) | Equal strata kept. G4: no gain on fresh puzzles and worse long-val. G5: gate not met. ctab: refuted. | 1016 §3–4; 1015 §9.12, §10.15–16 |
| **Rank** | 4 / 16 / 64 (1006), 256 (1014), MLP adapter, full-W training (G2n8-full) | Rank 16 kept: 256 tied, MLP flat. The 1016 report still lists full-W as "queued" (lr 1e-4 diverged; 3e-5 next); I found no result for it. | 1014 round 5; 1016 §3 |
| **Stage-2 docs / steps** | 50 / 200 / 500 / 1000 docs (1006, needle; 500 best); docs3x (3,840 docs, 480 steps); lr 1e-3 | Canonical: 1,280 train + 100 held-out prompts, 640-step cap, early stop. Early stop lands at 115–205 steps (< 1 pass), so the step cap never binds. docs3x saw only 1.06× the docs. lr 1e-3 early-stopped at 95. A "4× corpus" (XL) on branch `round4-g2n8` moved nothing. | 1014 round 0; 1016; commits a8529aac / 0c8345c2 |
| **Early stopping** | fixed 160 steps (1013) vs early stop on held-out KL | **Early stop kept**: patience 4, a check every 5 steps, constant lr after 5% warmup. The fixed 160 steps were about 10% short of convergence. | 1016 §3 |
| **On-policy / DAgger (student rollouts, G3), reverse KL** | `continuation_source="student"`, `heldout_source`, `divergence` | Tied its control (+.020 n.s.). **Dropped.** | 1016 §3; 1015 §9.11 |
| **Joint prefill LoRA (J0 / J1)** | `reason_distill --prefill-lora-rank` | Strong on ZebraLogic (= 8B). Long-context replications fell below A. **Not carried forward.** | 1010 §8–9 |
| **A+LoRA / full fine-tune controls** | `reason_sft`, `sft_small`, `lora_native` | Generic map beats a LoRA trained on the same docs on letter QA. On DevEval, transfer beats every fine-tune (−.05\*). These were **comparison arms**, not part of the method; the 1013 plot still draws LoRA / FT bars. | 1010 §9a; 1015_finetune |
| **Big → small (8B → 1.7B)**: fusion, reader-LoRA, context-weighted KL, anchor, split layout | `kvt/fusion.py`, DistillConfig `teacher` / `adapter_skip` / `cw_eps` / `anchor_alpha` / `decoder_lora_rank` / `split_at_context` / `freeze_map` | **Failed. Dropped.** | 1017_big_to_small final verdict |
| **Null map / pair shuffle** | `pair_shuffle="cross_doc"` | A diagnostic control only. | 1015 |
| **8B → 32B** | full 1013 suite | Dropped by the owner (no native headroom). Archived. | 1013 status; 1014_8b32b |
| **BOS / attention sink** | Mistral: letters prompts lacked `<s>`, so the map scored at chance. With `--native-sink 1`: .638. Adding BOS to eval prompts and to stage-1 docs (`base.bos`): base KL 5.55 → .257. Qwen sink diagnostic: pre-registered, commit 99fd852d. | Mistral: **every sequence must start with the family's BOS / sink token, in stage 1, stage 2 and eval.** The user chose to map the entire cache (no native sink at eval). Qwen sink result: **not recorded anywhere I could find.** GLM: every sequence opens with `[gMASK]<sop>`. | 1018 §2.1–2.4 |
| **Precision** | fp32 vs bf16 map application | Not the cause of the failures. Maps are applied in bf16 (`KVT_MAP_FP32=1` optional). | 1010 §8 |

Two points on scale:
- **G2n8-sup1k beats the 1.7B on 12 of 18 evals.** It ties on LongHealth off and on, BAMBOO-think, LongBench v2-think and QMSum, and loses on ZebraLogic.
- **Across the receiver ladder it recovers .35–.39 of the gap on QuALITY.** Receiver-size task maps were run only for ZebraLogic, with the 1013 task recipe `rc-d20f4e599ee7`.

---

## (2) The final canonical recipe

The recipe is "G2n8-sup1k". The Qwen run is `rc-8660e1807241` = `sweeps/1017_receiver_sup1k.json`. GLM is `sweeps/1018_glm5_sup1k.json` (`rc-0d2800dd76de`). The Mistral winner `rc-fdbb2bdf6ef3` exists only as output of `tools/mistral1018_pod/mk_runconfigs.sh`, under `/root/m18/runconfigs/` on the pod; it is not in `sweeps/`.

### Method dispatch
- **`method="ridge_distill"`**
  - `RunConfig` is at `kvt/runconfig.py:338`.
  - `_learn_ridge_distill` is at `kvt/learn.py:432`.
  - A GLM pair branches out to `glm5_map.learn` at `kvt/learn.py:468-475`.
- **The corpus guard is misnamed.** At `kvt/learn.py:458-466` the generic-mix pool only passes because `evalmatched.is_evalmatched` also returns True for domain pools (`kvt/evalmatched.py:235-241`).

### Stage 1: `BaseFit` (`runconfig.py:44`)

| Field | Value | Notes |
|---|---|---|
| `corpus` | `domain:generic-mix` | Source at `kvt/domain.py:120`; builder in `kvt/generic_data.py` (`POOL_NAME`, line 98); pool path `$HF_HOME/kvt-raw/domain/generic-mix-<VERSION>.jsonl` |
| `n_train` / `n_select` | 200 / 32 | `n_select` only feeds the held-out NRMSE (and GLM's index intercept) |
| `context_len` | Qwen 32768, GLM **31488**, Mistral **31500** | Chosen per tokenizer so the same 232 docs survive in the same order |
| `stride` | 16 | |
| `draw_len` / `scan_limit` / `extra_pool` / `reseed` / `chat_wrap` / `dedupe` | 0 / 160000 / "" / 0 / F / F | FineWeb-selection knobs; mostly inert for a domain pool |
| `bos` | Mistral only | `runconfig.py:64`, commit 5c21935d |

Other stage-1 settings:
- **RunConfig fields:** `ridge_lambda` 0.01; `kv_nu` 8 (Mistral 16); `kv_center_ridge` False; `k_candidates` [1, 2, 4] (unused by ridge_distill); `seed` 0.
- **Layer bands:** `relative_depth_scores` at `kvt/layer_selection.py:313`, with centre c(t) = t·(Ls−1)/(Lt−1) and the ν nearest layers, ties to the lower index.
- **Solve:** fp64 sufficient-statistics moments, then a fp32 `kvt.ridge._solve_spd`.
  - The fit goes through `_fit_relative_depth_stage` (`learn.py:572`) and `fit_relative_depth_base` (`distill.py:463`).
  - Keys are RoPE-stripped and rounded to bf16.
- **Base cache:** `basecache.base_key("ridge_distill_base", …)` (`learn.py:511-529`).

### Stage 2: `DistillStage` (`runconfig.py:150-212`)

This is translated field by field into `DistillConfig` (`kvt/distill.py:44-219`) by `RunConfig.stage_configs` (`runconfig.py:493-534`). The two classes hold the same data under different field names; this duplication is a cleanup target.

| Field | Value | Notes |
|---|---|---|
| `data` | `reasoning:generic-selfstudy` | `reasoning_corpus.py:71`, sha256 41ee9cde…; rows built by `generic_data.py`; file `$KVT_SELFSTUDY_DIR/generic-selfstudy-v1.jsonl` |
| `n_train` / `n_heldout` | 1280 / 100 | Held-out = rows 0–99 |
| `context_len` | 9216 | Prompt cap = 9216 − 1024 = 8192 |
| `continuation` / `continuation_mode` / `continuation_source` | 1024 / natural / policy | Turn cap = 1024 − len(tail): 1,019 thinking-on, 1,015 thinking-off |
| `chat_layout` / `min_response` / `draw_len` / `prefix_mix` | prompt / 0 / 0 / () | |
| `rank` / `init_std` / `adapter` | 16 / 0.02 / linear | No alpha scaling |
| `steps` / `eff_batch` | 640 (cap) / 8 | |
| `lr` / `lr_schedule` / `warmup_frac` / `weight_decay` / `grad_clip` | 3e-4 / constant / 0.05 / 0 / 1.0 | |
| `stopping` / `eval_every` / `es_patience` / `es_min_delta` | early_stop / 5 / 4 / 0 | `kvt/early_stop.py:50` `PatienceTracker`; step 0 (the base map) is a candidate |
| Loss | `loss_kl` 1, every other loss 0 | `teacher_topk` None, `train_means` False |
| `doc_overlap` | allow | **Not read** by the chat path |

### Policy answers (the receiver's own turns)
- **Generation path:**
  - `kvt.distill.mixed_thinking_turns` (`distill.py:1972`) and `policy_continuations` (`:2065`).
  - The file key comes from `policy_store_path` (`:2034`), under `KVT_POLICY_STORE`.
- **Sampling:**
  - Thinking-on rows use T .6 / top-p .95 / top-k 20 (`kvt/reason.py:61`).
  - Thinking-off rows use T .7 / top-p .8 / top-k 20 (`reason.py:62`; also `distill.POLICY_SAMPLING`, line 1943).
  - Each row has its own seed, `item_seed(0, str(i))` (`reason.py:249`).
- **Pre-generation and cache:**
  - Turns are generated ahead of the fit by `tools/gen_policy_answers.py` and recorded by `tools/policy_answers_manifest.py`.
  - The durable cache is `/workspace/lambda_OT/kvt/policy_answers/<M>/cap1024/`.
- **The 8B reference map was trained differently.** It used G2n8's cap-4,096 turns cut to 1,024 by `tools/truncate_policy_store.py`; the other receivers sampled at cap 1,024 directly.
- **GLM** reads an OpenRouter file (`KVT_GLM5_POLICY`), with every row thinking-on at effort High.

### Eval protocol (the 1013 plot)
- **Thinking off:** raw text with no chat template (letters for long QA, option text for short QA); Mistral adds `<s>`.
- **Thinking on:** `--max-new 4096`, then the items that ran out of budget are retried at 8,192.
- **Generation budgets:** DevEval 1,024 + 4,096; QMSum 512 + 1,024; MATH / BCB 4,096 + 16,384.
- **Sampling:** seed 0, continuous sampler.
- **Order:** first 100 items, then extend.
- **Statistics:** paired, document-clustered 95% bootstrap CIs.
- **Plot:** `tools/plot_1013_p1.py` (1,178 lines; bars come from flags `--v2*` / `--v2b*` / `--rev*` / `--rev2*` / `--receiver*`).

---

## (3) Code used only by superseded experiments

Live path:
- `kvt learn --run-config` → `ridge_distill` (`learn.py`, `distill.py`, `layer_selection`, `ridge`, `mapper`, `basecache`, `capstore` / `suffstats`, `resume`, `teachercache`, `store`, `runconfig`, `calibration`, `domain`, `generic_data`, `reasoning_corpus`, `chat`, `arch`, `mistral3`, `glm5*`, `fp8_grad`)
- `kvt.reason` (+ `reason_benches`, `gen_*`, `taskdata`)
- `evaluate-benchmark` (+ `benchmarks/*`, `arm`, `decode`, `cache`)
- `plot_1013_p1`

The live entry points import 33 modules at top level. Every other module is reached only through imports inside functions.

### A. Not reachable at all from cli / reason / learn / distill / evaluate_benchmark (parsed with AST)
- **`kvt/glm.py`:** no importers anywhere. Superseded by `glm5.py`. Delete.
- **`kvt/ctab_gen.py`:** only `tests/kvt/test_ctab_gen.py` imports it. The ctab study was refuted. Delete both.
- **`kvt/gold_traces.py`:** used by `tools/ft1015/or_traces.py` and `test_gold_traces.py`. 1015 FT only.
- **`kvt/lora_native.py`:** used only by `kvt/analysis.py:224` (A@lora rows).
- **`kvt/reason_copytest.py`:** no importers (a `-m` entry point from 1009).
- **`kvt/task_configs.py`:** used only by tests (`test_doc_overlap`, `test_reason_sft_task`, `test_qmsum_gen`, `test_task_stage2`, `test_sweeps`). It built the 1013 task sweep JSONs.
- **`kvt/gen_*_think.py` (4 files, 13–18 lines each):** thin aliases, possibly registered dynamically.
- **`kvt/analysis.py` and `kvt/index.py`:** offline analysis and provenance tools, not on the fit/eval path. But `plot_1013_p1.py:271` imports `kvt.analysis.base_bench`, so analysis is on the plot path.
- **`kvt/benchmarks/{arc,hellaswag,piqa,needle,needle2}`:** look unreachable but are loaded dynamically by name. Short QA (arc, hellaswag, piqa) is live; needle is from the 1006 era.

### B. Reachable only through superseded branches inside live modules (need surgery, not just file deletion)
- **`rwridge.py` (374 lines):** `learn.py:226-237, 284-285, 316-319`; `test_rwridge.py`. Archived method.
- **`heterofold` (no module of its own; spread across files):**
  - `learn.py:25`, `:209-216`, `_learn_heterofold` `:682-893`
  - `mapper.fit_heterofold_map*` with `moment_match.py` (`mapper.py:903, 1105, 1196`)
  - `attn_calib.py` (995 lines; imported at `learn.py:859` and `runconfig.py:495`)
  - `CalibStage` (`runconfig.py:96-148`)
  - `tokcache.py:622`
  - tests `test_attn_calib*`, `test_heterofold_memory`, `test_moment_match`
- **`ridge` with canonical k selection:**
  - `select_k.py` (330 lines), `learn.py` ridge path, `learn_stream.py` (`cli.py:363`)
  - CLI `select-k`, `--k`, `--k-candidates`, `--stream`
  - CLAUDE rule 1.3 depends on this. Delete only if the user drops ridge.
- **Task maps** (still used by the ladder's ZebraLogic task maps via `tools/receiver1017_pod/jobs_task.sh` with `sweeps/1013_task_zebralogic_kvlingo.json`):
  - `reason_distill.py` (570 lines; `distill_traces`)
  - `task_corpus.py` (stride-1 natural-length stage 1; `calibration.py:117-124`, `runconfig.py:413`, `learn.py:460`)
  - `taskdata.py` (622 lines)
  - `task_stage2.py` (595 lines; the HeteroFold-trace calibration, also imported by `reason_distill:175`, `reason_sft:219`, `sft_small`, `attn_calib:651`)
  - `trace_target` / `trace_loss` (gold / ce / 8b_filt) are 1015 FT-only variants.
- **FT / LoRA control arms:**
  - `reason_sft.py` (571 lines): `registry.py:217` (+lora: names), `reason.py:773` (A@lora), `distill.py:1649` (`decoder_lora_rank`, big→small), `reason_distill.py:464`
  - `sft_small.py` (865 lines): `reason.py:777, 795` (A@sft), `reason_benches.py:892` (deveval_cv folds), `plot_1013_p1.py:723` (FT bar validation), `task_stage2.py:80`
  - `deveval_aug.py`: `sft_small:498`
- **Big → small:**
  - `fusion.py` via `registry.py:224` (`DUAL` models)
  - DistillConfig fields `teacher`, `adapter_skip`, `cw_eps`, `anchor_alpha`, `decoder_lora_rank`, `split_at_context`, `freeze_map` (`distill.py:181-215`; dozens of references in `distill.py`, e.g. `cw_eps` ×16)
  - `DistillStage.teacher`
  - tools `bigsmall_*`, `fusion_1017.py`, `self_control_1017.py`, `pilot_lora_1018.py`, `b2_pilot.py`
- **Superseded stage-2 variants inside `distill.py` (2,251 lines):**
  - `prefix_mix` (×12); `continuation_source` "repeat" / "next" / "student"; `heldout_source` / `divergence`
  - `chat_layout="transcript"`; FineWeb corpus mode `data="corpus"`
  - `pair_shuffle` (1015 null control); `loss_attn_out` / `attn_map` / `hidden` with `PerLayerCapture` (`:554-627`)
  - `teacher_topk`, `distill_alpha`, `key_renorm`, `adapter` mlp / full (`MlpResidual` in `mapper.py`)
  - `center_ridge=True`
- **Corpora and data builders:**
  - `evalmatched.py` and `domain.py` eval-matched pools (gutenberg / atticus / edgar / wikipedia / contracts / scifi / sff). `evalmatched` is still imported by `calibration.py:135, 448`, `distill.py:1291`, `learn.py:459`, `runconfig.py:410, 557` and `reason_benches.py:595` (LongHealth folds).
  - `fineweb_long.py` and the FineWeb presets: `calibration.py` `CALIBRATIONS` (`:511`), `fineweb_at` (`:433`), `FINEWEB_1K`.
  - `legacy_ids.py` (`runconfig.py:652`, `analysis.py:22`); `RunConfig._preset` / `_flags` / `legacy_id`; `from_learn_args` / `from_parsed_args`; `_HASH_IF_SET` hash-stability shims (`runconfig.py:310`).
  - `reasoning_corpus` am-qwen3 / longalign and every `generic-selfstudy-*` variant other than v1 (logic, text, q38, think, nokk, ctab, kkfld-fresh, qa, logic75). These are `reasoning_corpus.py:65-116` and `generic_data.py:146-160, 1033-1300+, 1495-1600`.
  - `qa_onpolicy.py` (`reason_benches:670`), `zebra_synth.py` (`reason_benches:402`).
- **CLI and other leftovers:**
  - `frontier.py` (`cli.py:550`), `plot.py`, `tables.py`, `evaluate_lm.py` (`cli.py:448`, `__init__.py:15`)
  - CLI flags `--distill-*`, `--attn-*`, `--map-method`, `--calibration`, `--no-calibrate`, `--center-ridge`, `--distill-smoke`
  - `kvt.reason --key-renorm`, `--native-sink`, `--items-from`, `Aq` / `Bq` arms
  - `--native-sink` is a diagnostic; Bq is used by the 1013 plot
- **Tools that are clearly experiment-specific:**
  - `why_long_*` (8 files), `why_round3`, `why_scale`, `round5_*`, `stage1_r2`, `stage2_on_base`, `onpolicy_distill`, `trajectory`
  - `adapter_step_scale`, `selfstudy_teacher`, `superset_policy_store`, `subset_policy_store`, `think_policy_store`, `truncate_policy_store`, `regen_policy_store`
  - `sweep1006`, `sweep1013_report`, `summary_1008`, `allscreen_*`, `generic_screen`, `gen_pilot`, `copy_probe`, `ckpt_eval`
  - `compare_qwen32_to_8b*`, `smoke_32b`, `smoke_reason_sft`, `profile_reason_sft`, `tools/ft1015/*`
  - `tools/b2_repro_es.sh`
- **Sweeps:** about 60 of the 64 JSONs are superseded: 1006–1008 domain / findver / marathon / kvlingo, the 1013 heterofold / ridge, and the 1015 deveval variants. Only `1017_receiver_sup1k.json`, `1018_glm5_sup1k*.json` and (if task maps stay) `1013_task_zebralogic_kvlingo.json` are live.

### Other things that look wrong
- **The policy store lives under the mapper root.** `policy_store_path` defaults to `MAPPER_ROOT.parent/policy_cont`, while the durable answers sit in `policy_answers/<M>/cap1024` with a separate manifest format. That is two layouts for one artifact.
- **The GLM map is a parallel copy of the stage-2 trainer.** `glm5_map.py` (1,036 lines) reimplements stage 2 instead of plugging into `distill.py`. It has its own `check_config` guard and store key suffix `-glm5_high`.
- **Docs and code disagree on early stopping.** The CLAUDE.md §3 table says HeteroFold and FineWeb early stop are "canonical"; the code no longer uses them on the canonical path.
- **Same store_tag for two pairs.** The Qwen and GLM sup1k configs share `store_tag` `kv-n1280-L9k-st640-f3fba713`; they are disambiguated only by the pair directory.

---

## OPEN QUESTIONS / AMBIGUITIES FOR THE USER

1. **Keep only `ridge_distill`?** Delete ridge (and canonical k selection, CLAUDE rule 1.3), HeteroFold (`attn_calib`, `moment_match`, `CalibStage`) and rwridge outright?
2. **Task maps:** keep the stage-1 task corpus at stride 1 and the trace-trained stage 2 (`reason_distill`, `task_corpus`, `taskdata`; still used for the ladder's ZebraLogic task maps), or drop task maps entirely?
3. **What does the cleaned plot draw?** The request says "small native / mapped / big native". Should the old-generic, task-map, LoRA r3/r32 and FT bars (and therefore `sft_small`, `reason_sft`, `lora_native`, Bq) go, or stay as optional bars?
4. **ν per pair:** the Qwen ladder uses ν 8 (user decision), Mistral's winner is ν 16 + BOS, and GLM has both configs. Should ν be a per-pair default in the new pair config, or one global value? Which ν is final for GLM?
5. **BOS / sink rule:** make "every sequence starts with the family's BOS / sink token in stage 1, stage 2 and eval" a universal property of the model-family adapter (Qwen has none; GLM uses `[gMASK]<sop>`; Mistral uses `<s>`)? The Qwen sink diagnostic result was never written down. Is it known? ERNIE stage-1 docs also lacked BOS and were not rerun.
6. **Per-pair `base.context_len`** (32768 / 31488 / 31500) is chosen per tokenizer to keep the same 232 docs. Should the new config derive it automatically ("the same docs, truncated to the shortest length that keeps all of them"), or keep it explicit?
7. **ERNIE-4.5 0.3B → 21B-A3B** is a fourth working pair (1018 report). Is it in scope for unification, or archived?
8. **Hash and legacy compatibility:** the user said no backwards compatibility. May `_HASH_IF_SET`, `legacy_ids`, the presets and `from_legacy_id` go, even though that changes every `rc-<hash>`, `calib_key` and store slot, so existing mappers and eval rows in `/workspace` would no longer be found by key? Or should there be a one-time re-key / migration of the live maps (sup1k ×4 receivers, Mistral, GLM)?
9. **Policy-answer reproducibility:** the 8B reference map was trained on cap-4,096 turns truncated to 1,024; the others sampled at cap 1,024. Should the canonical pipeline always sample at the cap (and accept that a rebuilt 8B map differs by noise)? Should local and OpenRouter answers share one store layout and manifest (GLM uses an OpenRouter file and is all thinking-on)?
10. **Collapse `DistillStage` and `DistillConfig`** (two parallel classes with renamed fields, `runconfig.py:493-534`) into one config. Drop the inert fields `k_candidates`, `doc_overlap` (chat path), `scan_limit` / `extra_pool` / `reseed` / `chat_wrap` / `dedupe` (domain pool), and treat `steps` explicitly as a cap?
11. **Unfinished one-knob arms:** G2n8-full (full-W from ridge init) is "queued" in 1016 and H2 sup1k-think is in 1015 §10.17. Can their code paths (`adapter="full"` / `mlp`, the think corpus) be deleted?
12. **Branch:** CLAUDE.md says the single source of truth is `lily`, but the request says "edit … in main". Which branch is the target? The backup "commit X" is unspecified.
13. **First-100-then-extend:** should it become a first-class runner feature (`--examples 100`, then extend at the same batch size, since the batch size is part of the RNG stream per instructions/1013 §2)? Or is the continuous sampler's per-item stream now independent of batch size, so that constraint can go?