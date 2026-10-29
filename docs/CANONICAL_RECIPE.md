# Canonical KV-map recipe (generic map) — specification + decision log

The ONE place the canonical recipe is specified; anything not written here is not part of it. Every choice has an
owner in the decision log (**user** = decided by the user; **agent default** = open for the user's review).
Evidence: `reports/1023_datamix_rounds1-3.md`, `reports/1023_datamix_round4.md`, `reports/1023_datamix_round5.md`,
`reports/1023_mistral_longdoc.md`, `final_plots/`. Methods in general: `METHODS.md`.

## 1. The recipe

`sup1k_tok` (`configs/recipes.toml`) = preset `kvlingo` + `stage1.token_features = "embed_t_tm1"`. The non-token
recipes (`sup1k`, `sup1k_s2`, `sup1k_nu15`, ...) stay defined for finished runs; no production pipeline lists them
(`tests/config/test_canonical_recipes.py`).

### 1.1 Stage 1 — closed-form map (`reldepth_ridge`)
| field | value | note |
|---|---|---|
| band | each target (slot, layer) reads the source KV at the `nu` source layers nearest the same relative depth | keys RoPE-free (stripped before, the receiver's RoPE re-applied after) |
| `nu` | per pair (Qwen3 8; Mistral 16; Qwen3.5 2 blocks; Gemma E2B 15; Gemma E4B type bands nu 4; GLM 8 = the preset's, not swept, kept by the user 2026-10-26) | Qwen3 nu 16 / 28 = tie or worse |
| `lam` / `center` / `intercept` | 0.01 / false (uncentered, no bias) / none (GLM-5.3 `index` slot: `auto`, the lower held-out NRMSE of with / without) | |
| `token_features` | `embed_t_tm1`: the SOURCE input-embedding rows of tokens t and t-1 (t-1 = zeros at a sequence start) | lookups only; no receiver forward on the context |
| docs | the pair's `generic-mix-v4-*` pool (6 families: code, dialogue, web, puzzle, chat, multichat; 48 docs each); 200 train + 32 select in key order | built per pair with its own tokenizer and chat template (`docs/DATA.md`) |
| doc length | the pair's training length (32,768 tokens) | many docs beat fewer longer docs |
| stride | 16 (train), 1 (select) | |

### 1.2 Stage 2 — learned adapter (`kl_distill`)
| field | value | note |
|---|---|---|
| adapter | low-rank, rank 16, init_std 0.02 | rank 64 worse |
| loss | forward KL to the RECEIVER's own answers, first 1,024 answer tokens (`supervise = "both"`) | copy-weighted KL tie; attention-map KL worse |
| data | the pair's `generic-selfstudy-v4-*`: 1,380 base rows + 276 multichat rows = 1,656; first 120 held out, 1,536 train | per receiver (`docs/DATA.md`) |
| context cap | prompts <= 31,744 tokens (context_len 32,768); base families <= 8,192 | |
| layout | `mapped = "context_only"`: only the context is mapped, head and question native (§2) | train = eval layout |
| optimizer | AdamW lr 3e-4 constant, warmup 32, eff_batch 8, clip 1, cap 640 steps, seed 0 | |
| stopping | held-out KL every 5 steps, patience 4, keep the best | |
| task mix | OPEN: generic `tasks` family under test (`sup1k_tok_tasks`) | added only if it wins on RULER + MRCR at no screen cost |

### 1.3 Canonical recipe per pair (source adapter)
| pair family | source attention | recipe |
|---|---|---|
| Qwen3 (1.7B / 4B -> 4B / 8B / 14B / 32B) | GQA | `sup1k_tok` |
| Ministral-3B -> Mistral-128B | GQA | `sup1k_nu16_tok` |
| Qwen3.5 -> Qwen3.5 / Qwen3.8 | hybrid (DeltaNet + attention) | `sup1k_s2_tok` |
| GLM-4.7-Flash -> GLM-5.3 | MLA | `sup1k_tok` |
| Gemma-4-E2B -> Gemma-4-31B | gemma4_kv (sliding + full) | `sup1k_nu15_tok` |
| Gemma-4-E4B -> Gemma-4-31B | gemma4_kv, type bands | `sup1k_tad_nu4_p128_tok` (trained; best step = what patience 4 keeps) |
| DeepSeek-V4-Flash -> DeepSeek-V4-Pro | dsv4 (sliding + CSA / HCA compressed rows), type bands | `sup1k_tad_tok` (nu 8; not run: D85) |

Task-specific maps (Qwen3 only) keep the non-token recipe.

## 2. The mapping protocol — what the source does vs the receiver
The SOURCE prefills ONLY the context. The RECEIVER handles natively the opening chat head (incl. any system /
thinking / reasoning-effort message), the question / final user turn, the assistant opening, thinking and decoding.
The source still reads the head before the context, but only the context is mapped; the head KV is the receiver's own
(computed once per receiver and head, `kvt.maps.bridge.native_head_slots`). Same layout in evals and stage 2.
Examples (Qwen3; [R] receiver-native, [S] source-prefilled + mapped):
* long QA: [R] `<|im_start|>user\n` · [S] document · [R] question `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n` · [R] decode
* thinking on (Qwen3.8): [R] reasoning-effort system message + head · [S] document · [R] question + assistant + `<think>\n` · [R] reasoning + answer
* chat history (MRCR, LoCoMo, stage-2 multichat rows): [R] opening head · [S] all prior turns incl. their turn markers · [R] the new final user turn + assistant opening · [R] decode
* stage-2 row: [R] head · [S] document · [R] instruction + assistant opening · [R] the receiver's stored answer (KL)

HeteroFold (`attn_calib`) keeps mapping context + instruction. Answer sets are the receiver's full-prompt answers.

## 3. Evals
Protocol: `BENCHMARKS.md`. Items as published; per-pair windows in each model's own tokenizer; screen = 100 answered
items, full = 500; every arm of a pair answers the same items. Canonical suite `screen9chat` (D49: every eval in the
chat template) = DevEval, RULER, MRCR, LoCoMo, ARC, QuALITY, LongBench v2 (the three as thinking-off chat questions),
MATH-500 (thinking off), ZebraLogic (thinking on); `screen9` = the same with raw-prompt ARC / QuALITY / LongBench v2. RULER is the primary
long-context measure, MRCR and LoCoMo the long multi-turn chat measures. RULER variable tracking is reported thinking
off (canonical) and thinking on (`ruler_vt@on`, diagnostic). GLM-5.3 has no thinking-off mode: the GLM pipeline
(`glm-tok`) runs screen9chat with `think = ["on"]` (D51). Comparisons paired by item, 95% bootstrap CI;
"winning = clearly winning".

## 4. Rules that are part of the recipe
* No default tokenizer or chat format: every count, cut, filter and rendering uses the pair's own; a plan-time guard
  refuses a pool / prompt set built with another tokenizer.
* Chats are always rendered in the model's own chat template; past assistant reasoning follows that template's rule.
* No receiver forward pass on the context at inference.
* One knob per contrast; never delete results (new pins get new names).

## 5. Known limitations (measured)
* Multi-hop: variable tracking ~.20 thinking off (native 8B .53); ~.85 with the receiver thinking (native 1.00).
* Length decay: the gap to native grows with context (Qwen3 4k -.12 -> 16k -.23; Mistral .92 at 4k -> .60 at 128k).
* Token features cost ~.01-.02 on short multiple-choice tasks (ARC / QuALITY; significant at 4B).

## 6. Decision log
| # | decision | owner | evidence / note |
|---|---|---|---|
| D1 | canonical recipe = token features (`embed_t_tm1`) | user | RULER +.05-.07 on 3 receivers, MRCR up |
| D2 | fair-evals = canonical eval format; old = legacy (tag `legacy-evals-v1`) | user | |
| D3 | nothing defaults to a Qwen tokenizer / chat format | user | |
| D4 | chats always in the model's own chat format (pools: receiver template; stage-2 chat rows: real prior turns + new final user turn) | user | plain "User:/Assistant:" rejected |
| D5 | past reasoning in chat histories follows each model's template | user | |
| D6 | MRCR as a real multi-turn chat | user | |
| D7 | stage 1 = many docs at the training length | evidence | Mistral 25 x 256k vs 200 x 32k: -.30* |
| D8 | rank 16 (not 64) | evidence | |
| D9 | plain forward KL (no copy / attention terms) | evidence | |
| D10 | ERNIE removed from the repo | user | |
| D11 | non-GQA sources keep the non-token recipe until a GPU smoke | user | superseded by D42 |
| D12 | stage-2 context cap 8,192; answers cap 1,024 | carried over, open | cap superseded by D44f (31,744) |
| D13 | task mix in stage 2 | OPEN | test running |
| D14 | stage-1 task data (same distribution in both stages) | OPEN, low priority | |
| D15 | Mistral canonical = `sup1k_nu16_tok` | user | one knob vs the Mistral map |
| D16 | task-specific maps keep the non-token recipe | user | |
| D17 | chat-history stage-2 rows: question native | user | superseded by D27 |
| D18 | pool chats in the receiver template incl. its reasoning block | user | |
| D19 | self-study docs exclude exactly the pair's stage-1 pool docs (by identity) | user | replaces `web_excluded_rows` |
| D20 | GLM v2 self-study pin built; its paid answers only when GLM is refit | user | |
| D21 | ERNIE-only code deleted; a GQA MoE block is refused | user | |
| D22 | CLAUDE.md rewritten; STARTUP.md recreated | user | |
| D23 | 8 flagged guard constants allowlisted | user | |
| D24 | thinking-on chat head unified with Gemma's head_think | user | |
| D25 | tasks-v3 MRCR decontamination by the receiver-window rule | agent default, open | |
| D26 | synthetic needle eval and its FineWeb reservation dropped | user | |
| D27 | mapping protocol: source maps only the context; head, question, opening, thinking, decode native; evals and stage 2 | user | §2; implemented (D35) |
| D28 | turn markers inside a chat history are part of the mapped context | user | native-marker variant = optional diagnostic |
| D29 | per-pair stage-2 sets = v1's length rule in the receiver's tokenizer and head | user-reviewed | Qwen3 reproduces v1 byte for byte |
| D30 | the self-study units pin stays v1's (its web candidates omit 5 legacy-excluded docs) | agent default, open | |
| D31 | tasks v3 statistical gates reported, not enforced (position decile 6.8% vs gate 7%) | agent default, open | |
| D32 | Gemma stage-2 patience 128 | merge scope | closed by D47 |
| D33 | Gemma pairs share one pin pair (31B tokenizer + template) for E2B and E4B | merge | |
| D34 | `+nativehead` arm variant removed (every mapped arm uses the native head) | user | |
| D35 | D27 implemented in evals and stage 2; HeteroFold keeps the old layout | user / agent default for HeteroFold | re-keyed mapped results and KVLingo maps |
| D36 | eval size = n answered per pair (100 / 500), skipped reported; `per_cell` not hashed | user / agent default | re-keyed RULER / MRCR results |
| D37 | answer-set rows reused from any stored set with the same receiver, format, stop ids, sampling and prompt sha | user | `kvt.gen.answers.reuse_rows` |
| D38 | Gemma token features = the RAW input-embedding table (no sqrt(hidden) scale, no per-layer embeddings) | agent default, open | `tests/models_gemma4/test_gemma4_tokfeat.py` |
| D39 | `stage1.band = "type_abs_depth"`: per attention type, nu same-type source layers nearest the absolute depth (gemma4_kv) | user rule / agent default layout | `tests/models_gemma4/test_gemma4_type_bands.py` |
| D40 | backend `"auto"` = the model card's pinned unquantised OpenRouter endpoint, else local `hf` | user / agent default shape | qwen3.8-27b DeepInfra bf16, gemma-4-31b Crusoe bf16; qwen3-32b stays local |
| D41 | choice-eval natives always run locally on `hf` (no prompt logprobs on OpenRouter) | agent default, open | |
| D42 | canonical generic recipe = token features for every source adapter | user | supersedes D11 |
| D43 | 6th family `multichat` (WildChat-4.8M real chats) in both stages | user | `kvt/data/multichat.py`; v4 pins |
| D44 | multichat filters, bins, row counts and stage-2 sizing (n_train 1,536, held out 120, prompt cap 31,744) | agent default, open | `docs/DATA.md` |
| D45 | LoCoMo eval: official prompt + scorer, real multi-turn chat, first speaker = user | user / agent default details | `kvt/evals/benches/locomo.py` |
| D46 | stage-2 rows whose prefix does not open with the native head are dropped and counted | agent default, open | alternative: strip leading whitespace |
| D47 | Gemma stage 2 uses the default patience 4 (closes D32); E4B keeps its trained `_p128` map | user | E4B best KL @ step 120 |
| D48 | every eval's first n items are a representative subset (round-robin cells / conversations); no per-category plot split | user | `tests/evals/test_locomo.py` |
| D49 | evals chat-formatted only: only the map's performance in chat matters; suite `screen9chat` (arc / quality / longbench2 -> `*_chat`, thinking off, "Answer: X" letter-scored) replaces `screen9` in the live pipelines | user (2026-10-25) | raw-prompt evals and their results kept; `configs/evals/suites.toml` |
| D50 | thinking-off generate budgets >= 2048 first pass ("let it say whatever"): arc / quality / longbench2 `*_chat` 256/512 -> 2048/4096, RULER 128 -> 2048, MRCR 1280 -> 2048, DevEval 1024 -> 2048 (retry 4096 kept), LoCoMo 50 -> 2048 (official 50: LoCoMo's scorer keeps the reply's first line, so a longer budget only changes rows the 50 cap cut) | user rule (2026-10-25) | re-keyed those results; stopped first-pass rows of local arms reused (`kvt.evals.run._reused`), OpenRouter rows regenerated |
| D51 | GLM-4.7-Flash -> GLM-5.3: GLM-5.3 samples with its card (`generation_config.json`: T 1.0, top_p 0.95; no top_k = top_k 154,880, the vocab) and reasoning effort Max = the template default, locally and on Z.AI (`effort = "max"`); screen9chat thinking on: ruler / mrcr / locomo / `*_chat` gain `@on` (budget 4096 / retry 8192, MRCR 16384, scored after `</think>`, same items as `@off`); GLM-4.7-Flash natives on local hf (the Venice endpoint is gone) | user (2026-10-26); top_k = vocab: agent default, open | re-keyed every GLM-5.3 key (no GLM results existed); pipeline `glm-tok` |
| D52 | GLM-4.7-Flash natives on OpenRouter Novita bf16 (`glm4.7-flash-novita-bf16`, unquantised, top_k): all 9 screen9chat `@on` natives, replacing local hf (eager MLA decode on B300 took ~12 h for MRCR / LongBench v2 alone). Its 200k gate skips the longest MRCR / LongBench v2 items for every arm of the pair | user (2026-10-26) | re-keyed the GLM-4.7-Flash native results (hf rows kept on disk, unused) |
| D53 | GLM-5.3 mapped / native arms may decode on vLLM 0.32.0 (`kvt_vllm`: exported prefix injected by a KV connector, bf16 MLA cache, fp8 ue8m0 indexer cache, vLLM's seeded sampler); its rows go to the SAME result key as the local hf arm, tagged `sampler = vllm-<version>` and `served.engine` | agent default, open (alternative: key the engine) | gates (a)-(d) in `kvt_vllm/gates/README.md` before any eval row; `_reused` never reuses vLLM rows (sampler differs) |
| D54 | vLLM is a generation backend like OpenRouter: `vllm:<server>` (`configs/vllm.toml`, long-lived server, `kvt.gen.vllm.VllmGenerator`) picked per native model (`backends.natives`) or for the mapped arms (`backends.mapped` / job `mapped`); vLLM-served rows share the HF key (`BackendId.identity()` = hf), provenance in `served` (+ `sampler`), so a step resumes across hf and vllm; choice evals stay on hf; answer sets stay hf / openrouter | user (2026-10-27) | no re-key; golden keys unchanged |
| D66 | reason4 suite (`configs/evals/reason.toml`, `zebralogic_r`): GSM-Infinite, LongReason, DocMath-Eval CompLong, ZebraLogic, thinking on in EVERY arm; n per bucket (`strata = "bucket"`, `screen_n = 50`); buckets = mapped chars / 4 in 0-16k / 16k-64k / 64k+, the same items for every pair (window skips per pair, reported); ZebraLogic buckets = the paper's search-space groups (small / medium / large / xlarge); maps Qwen3.5-4B / Gemma E4B / GLM / Hy | user (2026-10-27): evals, per-bucket n, thinking on, CompLong, maps; agent default, open: chars / 4 estimator, edges 16k / 64k | new eval ids; `zebralogic_r@on` has `zebralogic@on`'s protocol but its own key (rows re-run) |
| D67 | reason4 prompts and scoring keep each dataset's official wording, context first: GSM-Infinite medium + hard, ops 5-10, `normalforward`, 100 rows per (subset, length, op) pinned, the official instruction after the question (official: a user turn before `Problem:`), the `Solution:` cue dropped, the official keyword extraction; LongReason splits 8k / 32k / 128k, official template verbatim, "The answer is X" letter pattern; DocMath the official CoT system text after the question (official: system turn), a deterministic "the answer is" / `\boxed{}` number extraction in place of the gpt-3.5 extractor, `normalize` with a safe arithmetic evaluator in place of `eval` | agent default, open | pins `eval-gsminf-v1`, `eval-longreason-v1`, `eval-docmath-v1` |
| D68 | a mapped arm's SOURCE prefill may run on a vLLM server (`source_backend = "vllm:<server>"`, job or pair `backends.source`; `kvt.gen.vllm_source.VllmSource`): the connector captures the source's KV rows (TP 1, prefix caching off, bf16 cache) and kvt maps them exactly as an HF capture; rows keep the hf key (source capture numerics are a serving detail), provenance `served.source_engine`; a map reading a slot vLLM does not keep is refused | OPEN (agent default; alternative: key the source engine) | no re-key; golden keys unchanged; `kvt_vllm/gates/source_gate.py` before any eval row |
| D81 | reason4 thinking budget: every reason4 eval (`gsminf`, `longreason`, `docmath`, `zebralogic_r@on`) decodes one pass of 16384 thinking + answer tokens, no budget retry (was 4096 / retry 16384, ZebraLogic 4096 / 8192); `zebralogic@on` of screen9 keeps 4096 / 8192 | user (2026-10-28): "thinking budget 16k ... dont do the retry" | RE-KEY of the reason4 results (none existed); numbered after hy3's D69-D80 |
| D82 | `arc_chat` keeps split `question`: question + lettered options mapped, the chat instruction and opening native; the one multiple-choice eval whose options enter the mapped span (`mapped_options = true`; every other choice / letter-scored eval keeps options + instruction outside it, `tests/config/test_eval_spans.py`). Measured on Hy-1.8B -> Hy3: mapped ARC .425 with options mapped vs .900 with options native | OPEN (agent default: protocol unchanged, no re-key; alternative: options native, a re-key of `arc_chat`) | no re-key |
| D83 | reason4-gemma4-e4b: the Gemma-4-31B natives (and its q-only control) decode on the b300's own vLLM server `vllm:gemma-4-31b-b300n` (job `natives`, which may now override a pair model's backend), not OpenRouter Crusoe (~0.8 items/min, provider errors on 16-32k gsminf rows); the pair's other pipelines keep Crusoe | user (2026-10-28): "for gemma rekey" | RE-KEY of the reason4-gemma4-e4b 31B native / q-only results to the hf key (vLLM rows); other pipelines unchanged |
| D84 | DeepSeek-V4-Flash -> DeepSeek-V4-Pro (`dsv4-tok`): both sample with the card (T 1.0, top_p 1.0; no top_k = vocab 129,280), reasoning effort High = encoding_dsv4's default (no Max system prefix), thinking toggled per request; screen9chat with the suite's own modes (`think = ["off"]`, ZebraLogic `@on`), since V4 has a non-think mode (GLM-5.3, D51, has none); answers + natives on OpenRouter Crusoe fp8 | user (2026-10-28): effort high | new model keys, nothing run |
| D85 | `dsv4` slots (`kvt/models/dsv4.py`): pre-RoPE rows, one row per token. `swa` / `swa_main` = the shared K=V row (sliding window; only its last 127 rows injected); `csa`, `csa_index`, `hca` = the pooled blocks, column t holding block t // rate (zeros until it closes); a block's injected row = its FIRST column (the column stride-16 stage 1 samples), its last where the first is an all-zero native-head row; `csa_state`, `idx_state`, `hca_state` = the raw compressor kv / gate projections, fitted on every position, only their tail injected (the protocol: the receiver never prefills the context); type bands (`sup1k_tad_tok`): each slot reads its own kind; indexer slots (`csa_index`, `idx_state`) not trained in stage 2 (no gradient through top-k). Token features of a block row = those of its first column | OPEN (agent default; alternatives: block token features = the window mean, map compressor inputs per token and let the receiver's compressor pool (D2), let the receiver prefill the last <= 131 context tokens instead of mapping the states; recommended: keep the block and sliding slots, stop mapping the three state slots and inject their tails masked (kv 0, gate -1e30), pending the round-trip / masking check E0, reports/1028_dsv4_plan.md on lily; the masked option is `stage1.states = "masked"`, recipes `sup1k_tad_tok_masked` / `smoke_tad_tok_masked`, receiver scheme `dsv4-prerope-pertoken-maskedstates-v1`; default off) | new slot scheme `dsv4-prerope-pertoken-v1`, nothing run |
| D86 | Mapped DeepSeek-V4-Pro arms decode on vLLM (`configs/vllm.toml` `deepseek-v4-pro-b300`, `kvt_vllm.dsv4`) with kvt's pinned bf16 cache: sliding and compressed rows bf16 on the FlashInfer sparse backend (injected exactly), indexer keys fp8 ue8m0, compressor states fp32 (+ the model's `ape`); vLLM's own V4 default on SM10x is FlashMLA with `fp8_ds_mla` rows (448 fp8 + 64 bf16 dims), which the plugin also fills. The exports' V4-Flash rows come from the Flash vLLM server's capture (`deepseek-v4-flash-b300`, TP 1, the same bf16 cache; indexer keys dequantised from fp8) | OPEN (agent default; alternative: serve `fp8_ds_mla` as native V4 serving does, which needs a per-server kv cache dtype; user (2026-10-28): "whichever is faster"; recommended `fp8_ds_mla`, pending a bf16 vs fp8 A/B of decode throughput + injection) | serving provenance only, no re-key; nothing run |
| D87 | DeepSeek-V4 training rows from vLLM: `train_rows = "vllm"` (map recipe field, key-affecting; needs `stage1.states = "masked"` and a two-phase pair) takes stage 1's targets / source rows, the held-out docs' rows, stage 2's teacher hidden states and source prefixes from the pair's servers (`backends.mapped` Pro TP 4, `backends.source` Flash) in runner-managed capture steps (Pro up -> Flash up -> both down for the moments and the fit, which trains on HF Pro); recipes `sup1k_tad_tok_masked_vllm` / `smoke_tad_tok_masked_vllm` | OPEN (agent default: `hf`; gated by `kvt_vllm/gates/train_gate.py`: stride rows <= 2x HF noise, teacher KL <= 2x HF-noise KL, anchor) | new keys only with `vllm` (stats key, map run key, stores, teacher memo namespace); nothing run |
| D88 | DeepSeek-V4 stage-2 teacher from vLLM only: `stage2.teacher = "vllm"` (map recipe field, key-affecting through the run key only) takes the teacher hidden states of every stage-2 example (train + held-out) from the pair's `backends.mapped` server (Pro TP 4) in one runner-managed `capture teacher` step after the stats step (HF, all GPUs) and before the fit (server down; strict preloaded memo `_hot/teacher/<receiver>/vllm-<server hash>/`); stats, stage 1 and source prefixes stay HF, so the stats / stage-1 keys equal the HF recipe's; any `stage1.states`; not with `train_rows = "vllm"`, per-layer loss terms or student rollouts; recipes `sup1k_tad_tok_masked_vt` / `smoke_tad_tok_masked_vt` | OPEN (agent default: `hf`; gated by `kvt_vllm/gates/train_gate.py`'s teacher check: per-token KL(HF \|\| vLLM) <= 2x the HF-noise KL) | new run keys only with `vllm`; stats key unchanged; nothing run |
| D89 | Items too long for an arm's backend (request = prompt + largest decode > vLLM `max_model_len` / `context_max` / endpoint `context`, or the backend refuses the length): one terminal `too_long` row per item for that arm (no request, no retry, no exported prefix), steps complete and score; plots / compare / paired CIs drop the item for every arm (answered by none); stored rows reused (DSv4 MRCR: OpenRouter's pre-check estimates ~1.15x kvt's exact DeepSeek count, refusing 4 items kvt fits in 1,048,576) | user (2026-10-29): "failed rows for every arm" | no re-key; result rows gain finish `too_long` |
