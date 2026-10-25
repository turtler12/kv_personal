# Canonical KV-map recipe (generic map) — specification + decision log

Status: canonical on `lily` from the 2026-10-23 merge (`lily-merge`). This file is the ONE place the canonical recipe is
specified. Anything not written here is not part of the recipe. Every choice has an owner in the decision log
(**user** = decided by the user; **agent default** = chosen by an agent and still open for the user's review).
Evidence: `reports/1023_datamix_rounds1-3.md`, `reports/1023_datamix_round4.md`, `reports/1023_datamix_round5.md`,
`reports/1023_mistral_longdoc.md`, `final_plots/tokfeat/`.

## 1. The recipe

Recipe name: `sup1k_tok` (configs/recipes.toml) = preset `kvlingo` + `stage1.token_features = "embed_t_tm1"`.
The previous canonical recipe `sup1k` (no token features) stays as an explicit, named recipe (legacy / non-GQA pairs).

### 1.1 Stage 1 — closed-form map (`stage1`, kind `reldepth_ridge`)
| field | value | note |
|---|---|---|
| method | relative-depth ridge: each target (slot, layer) is a linear map of the source KV at the `nu` source layers nearest the same relative depth | keys RoPE-free (RoPE stripped before, the receiver's RoPE re-applied after) |
| `nu` | per pair (Qwen3: 8; Mistral: 16 — the pair's existing value) | ν 16 / 28 on Qwen3 = tie or worse (round 2) |
| `lam` | 0.01 | |
| `center` | false (uncentered, no bias) | |
| `intercept` | none | |
| `token_features` | `"embed_t_tm1"`: the SOURCE model's input embedding rows of token t and t-1 appended to every design (t-1 = zeros at a sequence start) | embedding lookups only; no receiver forward pass |
| docs | `generic-mix-v4-*` pool of the pair (6 families: code, dialogue, web, puzzle, chat, multichat; 48 docs each), 200 train + 32 select docs in key order, named in the pair's `[data].pool` | per-pair build with the pair's own tokenizer and chat format (D43) |
| doc length | the pair's training length (Qwen3: 32,768 tokens), many docs | Mistral: 25 x 256k lost to 200 x 32k at every window (-.30) |
| capture stride | 16 | |
| chats in docs | rendered in the RECEIVER's own chat template; `multichat` docs = ONE real WildChat-4.8M conversation each, the build's longest, as its whole multi-turn chat | user decisions (D4, D43) |

### 1.2 Stage 2 — learned adapter (`stage2`, kind `kl_distill`)
| field | value | note |
|---|---|---|
| adapter | low-rank, rank 16, init_std 0.02 | rank 64 = worse (RULER -.04*, ARC -.02*) |
| loss | forward KL to the RECEIVER's own answers, first 1,024 answer tokens (`supervise = "both"`, `window = "turn_prefix"`) | copy-weighted KL = tie; attention-map KL = -.021* |
| data | `generic-selfstudy-v4-*` of the pair's receiver: its v1 / v2 set's 1,380 rows + 276 `multichat` rows (real WildChat histories, native final user turn: half the conversation's own next message, half a refer-back question), 1,656 rows, the first 120 held out (train 1,536), named in the pair's `[data]` | per-receiver build (D43) |
| task mix | OPEN: the generic `tasks` family (10 capability subtypes from ordinary documents) is under test (`sup1k_tok_tasks`) | added only if it wins on RULER + MRCR without a screen6 cost |
| context cap | 31,744 prompt tokens (context_len 32,768): multichat histories spread over five bins up to it; the five base families stay <= 8,192 | D43 (32k histories: user) |
| question placement | NATIVE on every row, head native too (D27, `mapped = "context_only"`): the source maps only the context | native question = tie on Qwen3 (round 3); matches the eval protocol |
| chats in prompts | real prior turns in the receiver's chat format = the mapped context; the self-study question is a new native final user turn | user decision |
| optimizer | lr 3e-4 constant, warmup 32, eff_batch 8, clip 1, cap 640 steps | |
| stopping | early stop on held-out KL every 5 steps, patience 4 | |
| seed | 0 | |

### 1.3 Pairs and where the recipe applies
| pair family | source attention | canonical recipe | why |
|---|---|---|---|
| Qwen3 ladder (1.7B -> 4B / 8B / 14B / 32B) | GQA | `sup1k_tok` | validated on 4B / 8B (2 seeds) / 14B |
| Ministral-3B -> Mistral-128B | GQA | `sup1k_nu16_tok` (= its sup1k_nu16 + token features; one knob vs the current Mistral map) | user (F1); to be refit |
| Qwen3.5 / Qwen3.8 | hybrid (DeltaNet + attention) | `sup1k_s2_tok` (nu 2 blocks + token features; D42) | the token block joins every k / v / h group; CPU-exactness-tested, GPU smoke pending |
| GLM-4.7-Flash -> GLM-5.3 | MLA | `sup1k_tok` (D42) | CPU-exactness-tested, GPU smoke pending |
| Gemma-4-E2B -> Gemma-4-31B | gemma4_kv (sliding + full) | `sup1k_nu15_p128_tok` (nu 15 = every E2B own-KV layer, stop patience 128, D32, + token features D38/D42) | CPU-exactness-tested, GPU smoke pending; per PAIR (E4B -> 31B: type-band sweep `configs/pipelines/archive/gemma4-tad.toml`, D39) |

## 2. The mapping protocol (D27) — what the source does vs the receiver
The SOURCE prefills ONLY the context. The RECEIVER processes natively everything else: the opening chat head (incl. any
system / thinking / reasoning-effort message), the question / final user turn, the assistant opening, thinking and
decoding. The source still reads the head before the context (so its context KV is computed as usual), but only the
context part is mapped; the head KV is the receiver's own (identical for every request of a format: computed once).
Same layout in evals and in stage-2 training. Examples (Qwen3; [R] receiver-native, [S] source-prefilled + mapped):
* long QA: [R] `<|im_start|>user\n` · [S] document · [R] question `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n` · [R] decode
* Qwen3.8 thinking on: [R] reasoning-effort system message + head · [S] document · [R] question + assistant + `<think>\n` · [R] reasoning + answer
* chat history (MRCR, stage-2 chat rows): [R] opening head · [S] all prior turns incl. their turn markers · [R] the new final user turn + assistant opening · [R] decode
* stage-2 row: [R] head · [S] document · [R] instruction + assistant opening · [R] the receiver's stored answer (KL)

Implemented (2026-10-23): every mapped eval arm (no `+nativehead` variant any more; `arm_fields` keys
`native_head: true`) and stage 2 under `stage2.data.mapped = "context_only"` (the `_selfstudy` preset default;
`Example.head` = the head length). The head's receiver KV is computed once per receiver and head ids
(`kvt.maps.bridge.native_head_slots`) and spliced in before `from_slots` (packed stage-2 sequences each get their own
head). HeteroFold (`attn_calib`) keeps the pre-D27 layout explicitly (`mapped = "context+instruction"`). Answer sets
are unchanged (the receiver's full-prompt answers). Tests: `tests/stage2/test_native_head_stage2.py` (CPU exactness of
the splice, packed == one per forward, head KV reused), `tests/models_gemma4/test_native_head.py`,
`tests/models/test_chat_multiturn.py::test_every_prompt_opens_with_the_native_head`.

## 3. Evals (canonical protocol: fair-evals)
* Item sets as published, no length filters; each pair's window = min(source, receiver context_max) counted in each
  model's own tokenizer; items beyond it are counted and never run.
* Eval size (user "D29" eval-size decision, logged as D36: the log number D29 was already the stage-2 length rule): screen = 100 ANSWERED items, full = 500 answered (`globals [runner] screen_n` / `full_n`), filled by
  walking the eval's canonical order and skipping items beyond the pair window (`kvt.evals.lengths.pair_walk`); the
  screen is the first 100 of the full 500; every arm of a pair answers the same items; plots report n answered and k
  skipped, and "n < N: ran out" when a dataset has fewer. RULER draws 13 per (length, task) cell (507), MRCR 60 per
  (needles, bin) cell (1,440; ~580 fit a 40k window). `screen_all` is gone.
* Suite `screen8` = ARC, QuALITY, LongBench v2 (all 503), DevEval, MATH-500, ZebraLogic (thinking on), RULER, MRCR;
  every eval thinking off except ZebraLogic.
* RULER is the primary long-context measure (by category: retrieval / multi-hop / aggregation / QA, and by length).
* MRCR runs as a real multi-turn chat in each receiver's format.
* LoCoMo (user 2026-10-24) is the canonical long-conversation eval next to MRCR (suite `longchat` = MRCR + LoCoMo;
  whether it joins `screen8` is open): 10 conversations (19-32 sessions, 13.7k-26.4k Qwen3 tokens: every item fits a
  32k window) as a real multi-turn chat, 1,986 QA in canonical order, the official question texts and scorer (D42).
* Multi-hop (RULER variable tracking) is reported with thinking off (canonical) and, as a diagnostic, thinking on
  (`ruler_vt@on`): the map reaches ~.85 with thinking on vs ~.20 off.
* Comparisons: paired by item, 95% bootstrap CI; "winning = clearly winning".

## 4. Rules that are part of the recipe
* No default tokenizer or chat format anywhere: every count, cut, filter and rendering uses the pair's own; a plan-time
  guard refuses a pool / prompt set built with another tokenizer.
* Chats are always rendered in the model's own chat template; past assistant reasoning follows that template's rule.
* No receiver forward pass on the context at inference.
* One knob per contrast; never delete results (new pins get new names; old = legacy).

## 5. Known limitations (measured)
* Multi-hop: variable tracking ~.20 with thinking off (native 8B .53); ~.85 with the receiver thinking (native 1.00).
* Length decay: the gap to native grows with context (Qwen3 4k -.12 -> 16k -.23; Mistral: a map .92 at 4k -> .60 at 128k).
* Token features cost ~.01-.02 on short multiple-choice tasks (ARC / QuALITY; significant at 4B).

## 6. Decision log
| # | decision | owner | evidence / note |
|---|---|---|---|
| D1 | canonical recipe = token features (`embed_t_tm1`) | user (2026-10-23) | RULER +.05-.07 on 3 receivers, MRCR up |
| D2 | fair-evals = canonical eval format; old = legacy (tag `legacy-evals-v1`) | user (2026-10-22/23) | |
| D3 | nothing defaults to a Qwen tokenizer / chat format | user | |
| D4 | chats always in the model's own chat format (stage-1 pools: receiver template; stage-2 chat rows: real prior turns, question = new final user turn) | user | plain "User:/Assistant:" (agent choice) was rejected |
| D5 | past reasoning in chat histories follows each model's template | user | |
| D6 | MRCR as a real multi-turn chat | user | |
| D7 | stage 1 = many docs at the training length (not fewer, longer docs) | evidence (Mistral round) | 25 x 256k vs 200 x 32k: -.30* |
| D8 | rank 16 (not 64) | evidence | |
| D9 | plain forward KL (no copy / attention terms) | evidence | |
| D10 | ERNIE removed from the repo | user | |
| D11 | non-GQA sources keep their non-token recipe (`sup1k_s2` for qwen3_5, `sup1k` for mla_dsa) until a token-feature GPU smoke | user (decision 2: "canonical recipe stays the EXPLICIT non-token recipe for now") | code supports them (CPU tests); not GPU-validated |
| D12 | stage-2 context cap 8,192; answers cap 1,024 | carried over (sup1k) — open for review | 32k stage 2 tied |
| D13 | task mix in stage 2 | OPEN (test running) | |
| D14 | stage-1 task data (same distribution in both stages) | OPEN, lower priority (user) | |
| D15 | Mistral canonical = `sup1k_nu16_tok` | user (F1) | one knob vs the current Mistral map |
| D16 | task-specific maps (qwen8b-task) keep the non-token recipe | user (F2) | |
| D17 | chat-history stage-2 rows: question native (new final turn); other rows keep the recipe's mapping | user (F3) | |
| D18 | stage-1 pool chats: receiver template as-is incl. its reasoning block (Mistral [THINK], Qwen3 <think>, Gemma thought channel) | user (F4) | |
| D19 | stage-2 self-study documents exclude exactly the documents in the pair's stage-1 pool (by document identity; no re-tokenizing) | user (F5, simplified) | replaces the old Qwen-counted web_excluded_rows rule |
| D20 | GLM v2 self-study pin built now; its paid OpenRouter answers only when GLM is refit | user (F6) | |
| D21 | ERNIE-only code deleted (GQA-MoE TP coverage dropped; a GQA MoE block is refused loudly) | user (F7) | |
| D22 | CLAUDE.md fully rewritten; STARTUP.md recreated | user (F8) | |
| D23 | lily's 8 flagged guard constants allowlisted | user (F9) | |
| D24 | thinking-on chat head unified with Gemma's head_think | user (F10) | |
| D25 | tasks-v3 MRCR decontamination by the receiver-window rule | agent default (F11) — open for review | |
| D26 | synthetic needle eval and its FineWeb haystack reservation dropped | user | no FineWeb rows reserved for new pins |
| D28 | turn markers inside a chat history are part of the mapped context (one contiguous block); only the opening head and the final user turn are native | user | native-marker variant = optional later diagnostic (MRCR / chat recall) |
| D27 | mapping protocol: source prefills ONLY the context; receiver natively handles head (incl. system / thinking / effort), question, assistant opening, thinking, decode; in evals AND stage 2 (supersedes D17 / F3: every row's question native) | user | IMPLEMENTED (D35); fixes mapped thinking heads (Qwen3.8 / Gemma); train = eval layout |
| D29 | per-pair stage-2 sets = v1's length rule (contexts <= 7,500, user turn <= 8,192) counted in the receiver's own tokenizer and chat head (`--length-rule v1`) | lily-merge plan (C6), user-reviewed | a Qwen3 receiver reproduces generic-selfstudy-v1 byte for byte |
| D30 | the self-study units pin stays v1's frozen one (no legacy re-export): its web candidates still omit the 232 docs of the old FineWeb 32k base (5 self-study-side docs) | agent default (track C) — open for review | dropping it needs a legacy re-export + decontam re-scan |
| D31 | tasks v3 built with its statistical gates reported, not enforced: last position decile 6.8% (gate 7%; v2 7.1%) | agent default (track C) — open for review | only the 85 chat rows differ from v2; the tasks mix is still OPEN (D13) |
| D32 | Gemma canonical = `sup1k_nu15_p128`: nu 15 (all own-KV layers) and early-stop patience 128 instead of 4 (Gemma stopped at half an epoch with 4) | merge scope (Gemma session) — measured pre-D27 on legacy pins; refit on the v2 pins | the patience divergence from §1.2 is Gemma-only |
| D47 | D32 CLOSED: Gemma stage 2 uses the default early stop (patience 4 checks x every 5 steps, keep the best), like Qwen; canonical Gemma recipes `sup1k_nu15_tok` (E2B) / `sup1k_tad_nu<N>_tok` (E4B type bands); the `_p128` recipes stay for runs already trained on them (E4B `sup1k_tad_nu4_p128_tok`, best @ step 120 = the step patience 4 would have kept) | user (2026-10-24, via the Gemma session) | E4B v4: best KL .238 @ 120, drifting to .27 by 310; E2B pre-D27: p128 best @175 vs p4 @80, DevEval n.s. (.405 vs .395) |
| D33 | Gemma pairs' data = `generic-mix-v2-gemma4` / `generic-selfstudy-v2-gemma4` (31B tokenizer + template; one pin pair serves E2B and E4B: same tokenizer, same receiver) | merge (handoff plan) | docs/MIGRATION.md pins |
| D34 | (superseded by D27 implemented) the `+nativehead` arm variant is removed: every mapped arm and stage 2 use the native head; prompts must open with the whole head (refused otherwise) | user (D27) | |
| D35 | D27 implemented: evals (every mapped arm) + stage 2 (`mapped = "context_only"`); HeteroFold keeps the pre-D27 layout | user (D27) / agent default for HeteroFold — open | re-keys every mapped result and every KVLingo map |
| D36 | D29 implemented: n answered per pair (100 / 500), skipped reported; `per_cell` not hashed (prefix-stable sizing) | user (D29) / agent default for the per_cell values and the un-hashing — open | re-keys RULER / MRCR / ruler_vt / ruler_mistral results |
| D38 | Gemma token features (`gemma4_kv` sources): E_src = `get_input_embeddings().weight` rows in the model dtype, the RAW table (Gemma's sqrt(hidden) embedding scale is applied in its forward and is NOT in the features; the per-layer input embeddings `embed_tokens_per_layer` are NOT used); the token block joins every feature group of the source (the one k_src+v_src group; with type bands both the sliding and the full group). Requested as "D30" (that number was already taken) | agent default — open for review | `tests/models_gemma4/test_gemma4_tokfeat.py` |
| D39 | stage-1 band knob `stage1.band = "type_abs_depth"` (hashed only when set; default = today's band): each receiver layer reads the nu source layers of its OWN attention type (each model's `layer_types`) nearest its ABSOLUTE depth (s / (L_src - 1) vs t / (L_tgt - 1), every layer incl. KV-shared ones; ties -> lower; nu capped at the type's count); a KV-owning source layer gives its own K/V, a KV-shared one its attention input h. One moments pass serves a nu sweep {2, 4, 8, all} (stage 1 only, held-out val loss, lam 0.01). Implementation choices (agent default): per type one feature group, KV features as `[K \| V]` UNPADDED per type (`src_kv_sw` 2 x 512 = 1024, `src_kv_g` 2 x 1024 = 2048 on E4B; numerically the zero-padded k_src / v_src without their zero columns), h width hidden (2560); gemma4_kv sources only | user (rule) / agent default (slot layout) — open | `tests/models_gemma4/test_gemma4_type_bands.py`; E4B -> 31B fp64 sums 225 GB plain / 250 GB + tokens (configs/pipelines/archive/gemma4-tad.toml SIZING) |
| D37 | answer-set row reuse: missing rows are restored from any stored set (hot or durable) with the same receiver identity, chat format, stop ids and sampling whose row prompt_sha + flag match; only the rest is generated | user ("restore as much as possible, generate the rest") | `kvt.gen.answers.reuse_rows` |
| D40 | generation backend default: a pair's `[backends]` `answers` / `natives` may say `"auto"` = the model card's pinned unquantised OpenRouter endpoint (`configs/models/<m>.toml` `openrouter`, key-neutral) when it names one, else local `"hf"`; resolved when the pair loads, so keys hash the concrete backend. Cards naming one (2026-10-24 /endpoints probe): qwen3.8-27b -> DeepInfra bf16, gemma-4-31b -> Crusoe bf16; no bf16 endpoint: qwen3-32b (fp8 only; user: stays local bf16), every source (not served, or Mistral's own API at quantization "unknown" without top_k). Pins kept explicit: qwen3-32b pairs `hf` (user), qwen3.8-27b answers `hf` (stored set reused), GLM explicit fp8 endpoints | user (OpenRouter where served, local otherwise) / agent default for the `auto` + card-field shape — open for review | re-keys the generate-eval natives of qwen3.8-27b and gemma-4-31b; live probe: provider prompt_tokens == local prompt ids on every row (both formats, incl. MRCR multi-turn), served reasoning mode as requested |
| D41 | natives of CHOICE evals (option NLL) always run locally on `hf`, whatever the native backend says (OpenRouter returns no prompt logprobs); the backend applies to generate evals (`kvt.evals.arms.native_backend`). Supersedes the plan-time refusal of an OpenRouter native on a choice eval (GLM: a choice eval now plans GLM-5.3 locally, which the GPU check may refuse) | agent default (2026-10-24) — open for review | plot footer lists both backends of such an arm (`backend hf/openrouter:<ep>`) |
| D42 | canonical generic recipe = TOKEN FEATURES ONLY for every source adapter (`sup1k_tok` for GQA and GLM, `sup1k_nu16_tok` Mistral, `sup1k_s2_tok` Qwen3.5 / 3.8, `sup1k_nu15_p128_tok` Gemma); the plain recipes stay defined (legacy) but no production pipeline lists them (supersedes D11) | user (2026-10-24) | `tests/config/test_canonical_recipes.py`; `qwen3-32b-tok` runs `sup1k_tok` only, 4B -> 32B first |
| D43 | 6th generic family `multichat` in BOTH stages: real multi-turn chats from WildChat-4.8M (`allenai/WildChat-4.8M` @ c827c6df, non-toxic release; LMSYS-Chat-1M dropped by the user), rendered as real turns in the receiver's / build's own template (never plain text), the source models' assistant turns kept. Stage 1: 48 docs = the build's 48 LONGEST conversations (one per doc, >= 32,768 tokens). Stage 2: 276 rows (the per-family count), conversations disjoint from the pair's stage-1 pool (by uid), history = the first k exchanges (mapped incl. markers), native final user turn = half the conversation's own next user message, half a refer-back template about user turn j (repeat / quote / summarize / continue / what did I ask); 32k histories, even length bins via several cut points, at most 3 rows per conversation; supervision = the receiver's own answer (first 1,024 tokens). Filters accepted by the user: >= 2 user turns, English, no moderation flag, no empty message, 13-gram decontamination vs every eval incl. MRCR and LoCoMo, the degeneracy filter (unique word-13-gram ratio < 0.5 or the longest message echoing the transcript) | user (2026-10-24) | pins `wildchat-multichat-units-v2`, `generic-mix-v4-*`, `generic-selfstudy-v4-*` = the pairs' data (v3 on units v1 = legacy; docs/MIGRATION.md); `kvt/data/multichat.py` |
| D44 | D43 implementation choices: (a) also drop conversations with > 5% non-Latin letters (WildChat's language field is the most frequent per-turn language), AutoGPT agent-loop logs (first user message opens with "CONSTRAINTS:"), one-paste chats (longest message > 50% of the chars), and junk (> 10% of the chars in whitespace-free runs of > 50 chars: digit expansions, base64, escaped JSON, which the longest-first stage-1 order otherwise picks first); (b) units = conversations of >= 16,000 chars; (c) one conversation per first-user-message hash (the longest), which also removes regenerated / continued copies of a session; (d) stage-2 bins of history tokens [128, 2k), [2k, 4k), [4k, 8k), [8k, 16k), [16k, 31,744), 56 / 55 / 55 / 55 / 55 rows, conversations in salted hash order, each serving its bins longest bin first, one row per bin; follow-up / refer by row parity; (e) multichat rows thinking off; (f) stage 2 sized for v3 on every generic kvlingo recipe that reads the pair's prompts (configs/recipes.toml overrides: n_train 1,536, n_heldout 120, prompt_cap 31,744, context_len 32,768; the `_selfstudy` preset keeps the legacy 1,280 / 100 / 8,192 / 9,216 so legacy run records reproduce; `sup1k_L32k` pins its 1,280 / 100); (g) Qwen3.8 gets its own pool build (its template keeps an empty reasoning block on earlier assistant turns; guarded by `same_chat_conversations`) | agent default (2026-10-24) — open for review | `tests/data/test_data_multichat.py`, `tests/data_pool/test_pool_multichat.py`, `tests/data/test_multichat_layout.py` (a multichat row == an MRCR v2 prompt on Qwen3 / Gemma / Mistral / Qwen3.8) |
| D45 | LoCoMo eval (`locomo`, pin `eval-locomo-v1` = snap-research/locomo @ 3eb6f2c5 `data/locomo10.json`, `kvt/evals/benches/locomo.py`): the conversation = the chat history (mapped), the question = a new native user turn in the official `QA_PROMPT` + per-category additions of `task_eval/hf_llm_utils.py` (category 2: the DATE hint; category 5: the paper's two options, "No information available" vs the adversarial answer, order by sha256(salt NUL id) instead of the unseeded `random.random()`); scorer `locomo` = the official hf post-processing + `task_eval/evaluation.py` per-category F1 (multi-hop split on commas, open-domain reference before `;`, adversarial = the reply names the "not available" option); categories 1 multi-hop / 2 temporal / 3 open-domain / 4 single-hop / 5 adversarial (paper Table 5 counts); headline = the mean over ALL categories (the paper's "Overall", adversarial included), the plot split by category; budget 50 (official), thinking off, the nothink profile (not the official temperature 0.4 / top_k 10 sampling); items in canonical order (conversation, then QA order), D29 sizing (screen = conv-26's first 100 QA, full = conv-26 / 30 / 41 + 3 of conv-42); LoCoMo conversations + QA added to the training-data decontamination (longdoc export bench texts; self-study tasks chat 13-gram + eval-prompt 8-gram checks) | user (add LoCoMo, MRCR-style chat, paper protocol + scorer, D29 order) / agent default for the rest — open for review | open defaults: (a) roles: the speaker of the conversation's FIRST turn = user, the other = assistant (the requested speaker_a -> user is impossible: 6 of 10 conversations open with speaker_b and every chat must open with a user turn); speaker NAMES are not shown (questions name them: "What did Caroline research?"); (b) a speaker who ends one session and opens the next: one message joined by a blank line; (c) the trailing user-side turn of 3 conversations (closing remarks, cited by no QA: checked) is left out so the history ends with an assistant turn; (d) session header "[<date_time>] " before a session's first turn; photos " [shares a photo: <BLIP caption>]" after the turn text; (e) the screen / full sets are 1 / 4 conversations (bootstrap clusters), the screen has no adversarial item (QA are grouped by category): a round-robin over conversations would spread both; alternative (user): one user turn per session |
| D46 | stage-2 rows whose prefix does not open with the receiver's native chat head (the first message's leading whitespace tokenizes together with the head's last token: 6 / 276 multichat rows of generic-selfstudy-v4-qwen3) are dropped and counted (`dropped_head_merge` in the stage-2 notes) instead of failing the fit | agent default (2026-10-24) — open for review | alternative: strip the leading whitespace in the builder (new pins) |
| D48 | every eval's first n items are a representative SUBSET of the whole set: LoCoMo's canonical order = conversations round-robin (10 per conversation in the first 100) with each conversation's categories interleaved in proportion (bench `locomo` v2, `kvt/evals/benches/locomo.py subset_order`, globals `[benches.locomo] order_salt`; supersedes D45's conversation-by-conversation order and its (e)); RULER (13 tasks x 500 per length) and MRCR (800 per needle count) already round-robin over equal (length, task) / (needles, bin) cells = the published ratios. Plots: one group per eval (no RULER / LoCoMo category split) | user (2026-10-24: "locomo shld be 10 per convo in the right ratio, basically js n=100 (or whatever n) is a SUBSET"; "can u NOT split RULER and LoCoMo by category") | `tests/evals/test_locomo.py::test_subset_order_every_prefix_is_representative`, `test_real_set` (10 per conversation in the first 100, each within one item of its category mix); every LoCoMo result key changes (bench v2): natives and maps re-run |
