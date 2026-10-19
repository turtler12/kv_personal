# 1018: the generic KV map on a non-Qwen family (ERNIE-4.5 0.3B → 21B-A3B MoE), G2n8-sup1k recipe

*2026-10-18, in progress.* Live state / resume commands: `scratchpads/1018_nonqwen_state.md`.

**Headline (2026-10-18 ~16:15 UTC, final for tonight).**
- **ERNIE-4.5 0.3B → 21B-A3B (MoE): the canonical recipe works as is.** QuALITY-off: map .530 vs 0.3B .360, **+.170
  [+.118, +.222]***, gap recovered **.51 [.38, .63]** (Qwen 1.7B → 8B / 14B / 32B: .38 / .39 / .35); DevEval: map .208 vs
  .072, **+.136 [+.101, +.173]***, gap recovered **.55 [.43, .68]**; QMSum: a tie (+.008 [−.019, +.034]). Stage 2 adds
  +.056* over the stage-1 base on QuALITY. Prefill 9.5× faster at 8k (eager-MoE receiver; ~7× by active parameters).
- **Ministral-3-3B → Mistral-Medium-3.5-128B (dense, 3 GPUs): works on chat-format generation, fails on raw letters.**
  DevEval map .384 vs 3B .280, **+.104 [+.063, +.144]***, gap recovered **.49 [.32, .64]** (128B .494); chat-format
  QuALITY a tie (−.020); canonical letters QuALITY
  at chance (.254; .638 with the receiver computing position 0, still −.058* below the 3B). Diagnosis: the 128B's
  first-token sink K / V and its layer-2–5 keys are not linearly predictable from the 3B; letters prompts have no BOS,
  so position 0 is a mapped content token the receiver uses as its sink. Prefill 12.8–14.8× faster (1 GPU vs 3).
- Code: `kvt/arch.py`, `kvt/chat.py`, `kvt/mistral3.py`, KV-head mismatch, multi-GPU receiver; Qwen3 ids / keys /
  numerics unchanged (CPU tests).

**Re-plan (user, 2026-10-18 ~06:20 UTC: "no niche models").**
- **Primary:** `mistralai/Ministral-3-3B-Instruct-2512-BF16` → `mistralai/Mistral-Medium-3.5-128B` (dense, 8 KV × 128 both,
  full attention, shared tokenizer; YaRN differs: source factor 16 / orig 16,384 + llama-4 query scaling β .1, receiver
  factor 64 / orig 4,096, attention factor 1.416; receiver FP8 checkpoint dequantised to bf16 ≈ 250 GB on 3 H200s).
  Cost ≈ 0.04–0.05× of a receiver prefill.
- **ERNIE (below): minimal proof of concept only** (answers → stage 1 + 2 → QuALITY-off natives + map, one GPU, background).
- **Secondary** (if time, or if the Mistral path fails): DeepSeek-R1-Distill-Llama-8B → -70B. **Dropped:** Ling (Track B).
- **Future work:** Gemma 4 (irregular attention: K = V global layers, per-layer-type head dims, shared-KV source).

**Question.** Does the canonical generic recipe (G2n8-sup1k, `rc-8660e1807241`, reports 1016 / 1017) work outside Qwen3, for a
small → large pair with a real cost saving, where the receiver is a MoE?

## 0. Protocol
- **Pair (Track A):** source `baidu/ERNIE-4.5-0.3B-PT` (rev b565cf6; dense, 18 layers, 2 KV heads × 128) → receiver
  `baidu/ERNIE-4.5-21B-A3B-PT` (rev 87db954; MoE, 28 layers, 4 KV heads × 128, 64 experts top-6 + 2 shared, ~3B
  active). Both: rope θ 5e5 (no scaling, interleaved-pair RoPE), full attention, vocab 103,424, identical tokenizer and
  chat-template files (sha-checked). bf16 receiver (FP8 receivers have no backward in transformers 4.57).
- **Recipe = `sweeps/1017_receiver_sup1k.json`, unchanged.** Only the pair changes. Couplings forced by the pair
  (declared):
  - map output space = 28 layers × 4 KV heads × 128; source features = 8 source layers × 2 KV heads × 128 = 2,048 per
    token (Qwen 1.7B → 8B: 8,192 → 1,024);
  - relative-depth bands c(t) = t·17/27, 8 source layers each;
  - tokenizer = ERNIE's.
- **Stage-1 data:** the same 240 generic-mix pool texts. All 240 reach 32,768 ERNIE tokens (median ERNIE / Qwen token
  ratio 1.06), so the base doc set (200 train + 32 selection, key order) is unchanged; each doc is the first 32,768
  ERNIE tokens of the same text.
- **Stage-2 data:** the same 1,380 `generic-selfstudy-v1` prompts (sha256 41ee9cde…), re-wrapped in ERNIE's chat
  template (`<|begin_of_sentence|>User: … \nAssistant: `). ERNIE-4.5-PT has no thinking toggle, so every row is served
  as the plain turn (the no-think equivalent) with the non-thinking sampling (T .7, top-p .8, top-k 20); per-row
  streams `item_seed(0, str(i))` unchanged. Answers = the receiver's own turns, cap 1,024.
- **Evals:** natives (source, receiver) and the map, paired, document-clustered 95% CIs; reasoning off.

## 1. ERNIE proof of concept (0.3B → 21B-A3B)

**Code path validated** (7-step GPU smoke, `tools/arch_smoke.py`): load 41 GiB; full-length caches with each model's own
heads (2 / 4); RoPE strip vs pre-RoPE key max rel. err 1.8e-3 (bf16), round trip 6e-8; identity bridge KL 0; backward
through the bf16 MoE finite / non-zero; chat ids == apply_chat_template. Ring decode vs HF generate diverges only at
bf16 near-ties (top-2 margin ≤ .125 logit at every divergence; CPU fp32 test exact).

**Stage 1** (ν 8, uncentered ridge on the 200 × 32,768 generic-mix docs): held-out NRMSE .4275 (32 selection docs).

**QuALITY-off, early read on the stage-1 base map (no stage 2)**, n = 500 (50 docs), unpaired 95% half-CIs:

| arm | accuracy |
|---|---|
| ERNIE-0.3B native | .360 ± .044 |
| 0.3B → 21B, base map (stage 1 only) | .474 ± .044 |
| ERNIE-21B-A3B native | .692 ± .040 |

Paired, document-clustered (50 docs; `tools/receiver_sweep_table.py --source ernie-0.3B`): base map − 0.3B **+.114
[+.072, +.158]***; 21B − 0.3B +.332 [+.280, +.384]*; base map − 21B −.218 [−.264, −.170]*; **gap recovered .34 [.23,
.46]**. So stage 1 alone already beats the source clearly.

**Stage 2 (sup1k, rc-8660e1807241 unchanged; 27 s / step on one H200):** held-out KL .534 (base) → best **.1996 @ step
365**, early stop at 385 (the Qwen fits stopped at 80–195; this one kept improving slowly). QuALITY-off, paired, 50 docs:

| arm | accuracy | − 0.3B | gap recovered |
|---|---|---|---|
| ERNIE-0.3B native | .360 [.310, .410] | | |
| base map (stage 1) | .474 [.428, .520] | +.114 [+.072, +.158]* | .34 [.23, .46] |
| **sup1k map** | **.530 [.478, .582]** | **+.170 [+.118, +.222]*** | **.51 [.38, .63]** |
| ERNIE-21B-A3B native | .692 [.642, .740] | +.332 [+.280, +.384]* | |

sup1k map − base map +.056 [+.018, +.094]*; sup1k map − 21B −.162 [−.208, −.118]*. **The recipe works on ERNIE as is**:
the map beats the source clearly and recovers half of the gap (the Qwen 1.7B → 8B / 14B / 32B maps: .38 / .39 / .35 on
this bench).

**DevEval and QMSum (generation, thinking off, ERNIE's chat template; paired; DevEval 500 items / 76 repos,
deveval-score-v2-clean; QMSum 274 / 34 meetings, judge qmsum-score-v1):**

| eval | 0.3B | sup1k map | 21B | map − 0.3B | map − 21B | gap recovered |
|---|---|---|---|---|---|---|
| DevEval | .072 [.049, .096] | **.208 [.169, .249]** | .320 [.269, .371] | **+.136 [+.101, +.173]*** | −.112 [−.151, −.071]* | **.55 [.43, .68]** |
| QMSum | .212 [.183, .242] | .220 [.188, .252] | .419 [.385, .451] | +.008 [−.019, +.034] | −.199 [−.230, −.167]* | .04 [−.10, .15] |

QMSum is a tie with the source (the map's answers are short: mean 80 tokens vs 91 for the 21B), as it was for the Qwen
1.7B → 8B map (−.006).

**Stage-1 held-out R² (8 selection docs, `tools/stage1_r2.py`):** mean K .709, V .517 (last layers V ≈ .33–.37).

**Prefill cost (`tools/receiver_maptime.py`, H200, fused apply, synthetic ids, median of 10):** map 0.059B params.

| tokens | 0.3B prefill | map apply | 21B-A3B prefill | speedup |
|---|---|---|---|---|
| 1k | 10.4 ms | 1.5 ms | 313.6 ms | 26.3× |
| 8k | 4.7 ms / 1k | 1.0 ms / 1k | 54.8 ms / 1k | 9.5× |

Caveat: the receiver runs transformers' eager MoE (a Python loop over experts), which is far from an optimised MoE
kernel; by active parameters (0.36B + 0.06B vs ~3B) the saving is ~7×.

## 2. Mistral (Ministral-3-3B → Mistral-Medium-3.5-128B)

**Code path** (`kvt/mistral3.py`): transformers 4.57 has no `ministral3`; it is Mistral + a llama-4 query scale after RoPE
(q × (1 + β log(1 + ⌊pos / orig⌋)); β .1 / orig 16,384 for the 3B, 0 for the 128B). Our 4.57 class equals transformers
5.6.2 bitwise (tiny models, both real rope configs, prefill + cached decode). The 128B FP8 checkpoint (per-tensor
`weight_scale_inv`) is dequantised to bf16 at load (bitwise = 5.6's Fp8Dequantize) and spread over 3 H200s (layers
20 / 34 / 34; 61 / 88 / 91 GiB). One tokenizer for both (the 128B's tokenizer.json; = 5.6's on 1,140 texts).

**9-step GPU smoke** (`tools/mistral_smoke.py`): all pass — real-text NLL 3B 3.7 / 2.5, 128B 3.3 / 2.4 nats; caches on each
layer's device; RoPE strip vs k_proj max rel. err 2.7e-3 with the receiver's YaRN attention factor 1.416, round trip
8e-8; identity bridge KL 8e-5 (argmax 1278 / 1278); ring decode == HF generate; backward across 3 GPUs finite;
build_ids == apply_chat_template; mini stage 1 + 2.

**Prompt format (all arms):** the receiver's chat template, empty system prompt, reasoning_effort none:
`<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]…[/INST]`
(declared: the 3B source sees the two [MODEL_SETTINGS] tokens, which its own template never emits; their embedding
rows look untrained, norm .27 like the other unused specials).

**Stage-1 docs: one declared shape change.** With the Mistral tokenizer only 215 of the 240 generic-mix docs reach 32,768
tokens: 23 puzzle docs and 2 web docs are 31,573–32,758 tokens. Dropping them would cut the puzzle stratum from 40 to 23
of the 200 train docs. Instead the context is shortened to **31,500 tokens** (the shortest doc is 31,573), so the doc set
and its order are exactly the Qwen / ERNIE set (200 train + 32 selection, 40 per family). Base rows 200 × ⌈31,500 / 16⌉ =
393,800 (−3.9%). Run configs: `mistral_sup1k_L31500` (rc-f6d4a0544319) and the base-only `mistral_base_nu8_L31500`.

**Natives so far (QuALITY-off, n = 500):** Ministral-3-3B .696.

**Natives (QuALITY-off, n = 500, 50 docs):** Ministral-3B .696 [.658, .736]; Mistral-Medium-3.5-128B .886 [.858, .912].
Ministral-3B DevEval .280 (140 / 500), QMSum key-fact recall .454 [.413, .494].

**Stage 1:** held-out NRMSE .414 (ERNIE .428). **Stage 2 (sup1k, rc-f6d4a0544319):** 55 s / step on 3 H200s (peak 72 GiB
on the train GPU); held-out KL base (step 0) **5.55** → 5.27 / 4.27 / 2.73 at steps 5 / 10 / 15. The base KL is
anomalous (Qwen bases .3–.4, ERNIE .53): the base map has some large systematic error that a rank-16 correction removes
quickly.

**Checked (rotary conventions):** the source-side strip uses the 3B's own rotary: its YaRN (factor 16, mscale = mscale_all_dim
= 1) has attention_scaling 1.000 (read from the loaded model, smoke step 3); the receiver's is 1.416 and its strip divides
by s² (strip vs k_proj 2.7e-3, round trip 8e-8). The llama-4 query scaling multiplies queries after RoPE, so the
cached keys / values (and the captures) never see it (`kvt/mistral3.py` Ministral3Attention).

**Pre-registered diagnostic readout (`tools/map_diag.py`, base map, 2 docs × 2,048-token prefix + 128 continuation
tokens; written before it runs):**
1. Share of the base KL from position 0 (BOS / sink): KL(all mapped) vs KL(mapped, position 0 native).
2. Keys vs values: KL with only keys mapped vs only values mapped.
3. Per layer: KL with only layer L mapped (10 worst), and per-layer relative error of K / V (position 0 split out).
4. Decision rule: if position 0 carries most of the base KL (KL with position 0 native < ½ of all-mapped), the declared
   eval-time variant **"receiver computes position 0 natively"** (`evaluate-benchmark --native-sink 1`: a 1-token
   receiver prefill replaces the mapped K/V at position 0) is evaluated on QuALITY-off for the trained map and the base
   map, with and without it (no refit). A refit with it only if it clearly helps and time allows.

### 2.1 Mistral results (2026-10-18 ~14:15 UTC)

**Stage 2 stopped by the wall clock** at step 215 (`KVT_DISTILL_STOP_FILE`, 13:30 UTC): best held-out KL **.1706 @ step
199**, 3 of the 4 patience checks already without a new best (essentially at early stop). Declared: best-so-far.

**QuALITY, paired, 50 docs, n = 500:**

| prompt format | 3B native | base map | sup1k map | sup1k map, pos. 0 native (`--native-sink 1`) | 128B native |
|---|---|---|---|---|---|
| letters (canonical; raw text, no BOS) | .696 | .252 (chance) | **.254 (chance)** | .638 | .886 |
| chat (the receiver's template, `<s>` first; diagnostic) | .698 | — | **.678** | .670 | .882 |

- letters: map − 3B −.442 [−.494, −.390]*; with native position 0: −.058 [−.102, −.018]*; native first 4 / 16
  tokens: .642 / .628 (− 3B −.054* / −.068*); base map + native position 0 .248 (still chance).
- chat: map − 3B **−.020 [−.064, +.024] (tie)**; map − 128B −.204 [−.242, −.164]*.
- The chat-format arm rules out an eval-path bug (critic's main alternative): in the format stage 2 was trained on, the
  same map and code give a sane cache. It ties the 3B and does not beat it.

**Diagnostic readout (pre-registered; `tools/map_diag.py`, 2 chat-wrapped docs, 2,048-token prefix):**

| | base map | sup1k map |
|---|---|---|
| KL, all positions mapped | 5.30 / 5.83 | .65 / .52 |
| KL, position 0 native | 5.98 / 5.61 | .52 / .55 |
| KL, keys mapped only (values native) | 5.49 / 5.96 | .42 / .50 |
| KL, values mapped only (keys native) | 3.63 / 3.89 | .52 / .42 |
| worst single layers (KL with only that layer mapped) | L3 1.2–2.2, L5 1.0, L4 .7–.8, then ≤ .24 | |
| key rel. error, positions ≥ 1, layers 2–5 | 1.0–1.13 (other layers ≤ .47) | 2.0–5.1 |
| position-0 rel. error K / V (mean over layers) | 3.9 / 6.1 | 4.9 / 5.4 |

1. Position 0 does not carry most of the base KL on generic chat text (rule not met), so the native-sink variant was
   not pre-selected; it was run because QuALITY letters prompts have no BOS (position 0 = the first document token, the
   receiver's sink), and there it moves the map from chance to .638.
2. Keys dominate; four early receiver layers (2–5) are not linearly predictable from the 3B (ridge rel. error ≈ 1 =
   learned nothing); stage 2 compensates elsewhere (KL .17) while those keys drift further (rel. error 2–5).
3. Position 0's K / V (the attention sink, massive activations) are mispredicted by 4–6× its norm even after stage 2.

**DevEval (generation, thinking off, the receiver's chat template = the stage-2 format; deveval-score-v2-clean, 500
items, 76 repo clusters):** 3B .280 [.233, .328] (140 / 500; 63 first passes out of budget at 4,096), **sup1k map .384
[.332, .438]**, 128B .494 [.448, .541]; map − 3B **+.104 [+.063, +.144]***, map − 128B −.110 [−.149, −.074]*, **gap
recovered .49 [.32, .64]** (map turns: mean 262 tokens, 2 out of budget; the 128B native ran at batch 10 after the
auto-batch run ran out of memory on GPU 2).

**Verdict for Mistral (QuALITY part; DevEval above changes the picture):** the method transfers mechanically (the cache is usable in the trained prompt format) but does
**not** work by the criterion: the map ties the 3B source at best (chat format) and loses in the canonical letters
format. Two reasons: (a) the 3B source is already strong here (.696 vs .886: gap .19 vs .33 for ERNIE, .22–.26 for
Qwen 1.7B → 8B–32B), while the map costs ≈ .20 against its receiver — the same size as the Qwen maps' cost (QuALITY
map − receiver −.13 to −.17); (b) the receiver's early-layer keys and sink tokens are outside what a per-token linear
map from this source predicts. Candidate fixes (all need a refit; not run): a native sink / first-W-tokens window in
training and eval; more source layers for target layers 2–5 (ν 12 / 16); the receiver computing its first ~6 layers
natively (cheap: 6 / 88 of its prefill).

**Prefill cost (`tools/receiver_maptime.py`, fused apply, synthetic ids, median of 5):** map 1.48B params (88 × 2
matrices of 8,192 → 1,024). 3B prefill + map on one H200 vs the 128B on 3 H200s (pipelined layers, no tensor
parallelism; declared):

| tokens | 3B prefill | map apply | 128B prefill | speedup |
|---|---|---|---|---|
| 1k | 18.8 ms | 13.9 ms | 418.0 ms | 12.8× |
| 8k | 19.3 ms / 1k | 11.6 ms / 1k | 456.9 ms / 1k | 14.8× |

The cost saving is real (≈ 0.07× of the receiver's prefill time, and 1 GPU instead of 3); the accuracy is not there.

### 2.2 Eval-format fix (2026-10-18 evening, new pod; binding user decision: map the ENTIRE cache, fix only the format)

**Protocol check (code).** The Qwen thinking-off rows of the 1013 plot were NOT chat-wrapped: short QA = raw option-text
continuation, long QA = raw letters (`--option-format letters`), both tokenised with `add_special_tokens=False`
(`BENCHMARKS.md` "no generation, no chat template"; `kvt/benchmarks/spec.py` `_letter_options`; the chat template only in
the separate generative `_chat` variant). Qwen3 has no BOS token, so raw text is its natural input. Mistral's tokenizer
prepends `<s>` by default and both Mistral models use position 0 (`<s>`) as the attention sink; the Mistral letters run
dropped it, so position 0 was a mapped content token (→ chance, §2.1).

**Fix = the minimal parity protocol (user decision):**
- thinking-off groups (short QA, long QA): exactly the Qwen raw-text protocol (logit scoring, no chat template) with ONLY
  `<s>` prepended (unsplit rows: before the prompt; ctx-split rows: before the context), for ALL arms
  (`evaluate-benchmark --bos` / `tools/native_eval.py --bos`; cache names `<b>_abcd_bos`, `<b>_bos`; commit 110a3bf3);
- kvt.reason generation / "reasoning on" benches: the family chat template (`<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT]
  [MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]…[/INST]`), as the Qwen kvt.reason benches used
  the Qwen chat template; the 3B has no thinking toggle, so "reasoning on" = the bench's own think-then-answer
  instruction under the same template for every arm, i.e. a visible chain of thought (no thinking toggle in the 3B).
  ZebraLogic's prompt has no such wording (answer-only would sit near the floor for every arm), so it runs as
  `zebralogic_cot` (commit 6779f7b): the same items / ids / gold / order, the answer line replaced by the think benches'
  instruction ("Think it through, then answer with the letter of the correct option, in the form "Answer: X"."), same
  budget (4,096 + 8,192) — the Mistral protocol for reasoning benches;
- **the 5 long-QA reasoning-on benches (`*_think`) are omitted** for Mistral (user decision): the read-only audit found
  that under reasoning_effort none the 3B answers immediately (72–100% of its outputs start with "Answer: X", median 4
  tokens; QuALITY-think .730 vs off .710), so those cells don't test reasoning. Its 3B rows are kept (archived), not plotted.
  Plot groups: short QA off, long QA off, ZebraLogic (CoT), generation;
- guard: `ChatFormat.requires_bos` (mistral3 only) — every encoded Mistral prompt on every eval path (evaluate-benchmark
  natives / bridged ids / ctx split, native_eval, timing, kvt.reason `build_ids`) must start with `<s>` exactly once,
  else the run is refused (`tests/kvt/test_bos_variant.py`, 20 tests, real Mistral + Qwen tokenizers);
- the map = the existing sup1k map, unchanged (rc-f6d4a0544319, `mapper-…-c08951762ba6-ridge_distill`, digest
  9898681…, sha256 4283aee6…); every cache position mapped (no native sink / native layers); no retraining.

**Sanity screen (QuALITY, raw letters + `<s>`, first 200 questions = 20 docs, paired, document-clustered):**

| arm | accuracy |
|---|---|
| Ministral-3B native | .710 [.655, .765] |
| sup1k map (entire cache mapped) | .670 [.580, .760] |
| Mistral-128B native | .870 [.840, .900] |

map − 3B −.040 [−.115, +.035] (tie); 128B − 3B +.160 [+.100, +.220]*; map − 128B −.200 [−.285, −.115]*. The fix works:
the same map moves from chance (.254, no BOS) to .670, matching the chat-format diagnostic (.678, §2.1).

**Full evals (n ≤ 200 per eval, user-approved; DevEval 500 / QMSum 274 all items):** 128B on GPUs 0–2 (pipelined, one
active at a time; bf16 ≈ 250 GB does not fit 2 × 141 GB with 32k activations, so no second receiver instance), 3B natives
on GPU 3. Budgets as the protocol: DevEval 1,024 + 4,096 retry; QMSum 512 + 1,024; MATH-500 / BCB 4,096 + 16,384;
think benches / ZebraLogic 4,096 + 8,192. Reasoning-on and generation arms: kvt.reason `--batch auto --gpu-gb 128`
(128B / map), auto (3B).

### 2.3 ν 16 + `<s>`-prefixed stage-1 docs (2026-10-18 night; user decisions)
- **ν 16 (no BOS), H200:** rc-534afba18e33 = rc-f6d4a0544319 with only `kv_nu` 8 → 16 (map 2.95B params). Base held-out
  KL 4.457 (ν 8: 5.55); stage 2 stopped by the user at step 60 (best .1761 @ 59; archived intermediate, not evaluated).
  The 4×H200 pod then died (RunPod-side) during the BOS recapture; its local results were lost (state file).
- **Stage-1 docs with BOS** (`base.bos`, commit 5c21935d; hashed only when on): each of the 232 docs = `<s>` + its first
  31,499 content tokens (same docs / order; content truncated by 1 token, declared). Guards: every stage-1 doc and every
  stage-2 prompt (1,380) starts with exactly one `<s>` (logged OK in the fit). Run rc-fdbb2bdf6ef3 = rc-534afba18e33
  with only `base.bos` on; same cached 128B answers, rank 16, lr, early stop, seed; 2×B200 (128B over 2 GPUs, 33 / 55
  layers; peak 134 GiB alloc on the train GPU).
- **Base held-out KL (step −1, same 100 held-out rows):** ν 8 5.55 → ν 16 4.457 → **ν 16 + BOS 0.257**. The stage-1 base
  was broken by the position-0 mismatch (stage-1 docs started with a raw content token; every stage-2 / eval sequence
  starts with `<s>`, the receiver's attention sink); with `<s>` in stage 1 the base alone sits in the range of the Qwen
  bases (.3–.4). (ERNIE's stage-1 docs also had no BOS; noted, not rerun.)

### 2.4 ν 16 + BOS fit and the winner (2×B200, paired, pre-registered)
- **Fit rc-fdbb2bdf6ef3:** early stop of the recipe at step 140/640 (patience 4; the declared step-200 wall-clock cap did not
  fire); best held-out KL **.1230 @ step 120** (base .257; ν 8 fit best .1706, old pod). Map
  mapper-k16-l0.01-s16-std0-696d874cea7b-ridge_distill, digest 00b9341abcba; 52 s/step.
- **Rule (pre-registered):** ν 16 + BOS wins iff it beats ν 8 on QuALITY-off or DevEval with a paired CI excluding 0 and
  doesn't lose on the other; otherwise ν 8. Both maps evaluated on B200 with identical items / budgets / seed.

| eval (B200) | n (clusters) | 3B | ν 8 map | ν 16 + BOS map | 128B | ν16+BOS − ν8 |
|---|---|---|---|---|---|---|
| QuALITY-off, raw letters + `<s>` | 200 (20 docs) | .715 | .680 | .705 | .880 | +.025 [−.050, +.095] (tie) |
| DevEval (v2-clean, 1,024 + 4,096) | 500 (76 repos) | (B200 rerun pending) | .384 | .426 | (pending) | **+.042 [+.006, +.077]*** |

**Winner: ν 16 + BOS** (DevEval CI excludes 0, QuALITY tie). ν 8's DevEval on B200 (.384) equals its H200 value. The full
evals + plot use the ν 16 + BOS map with every bar (both natives included) from B200. Eval layout: the 128B over both
B200s (44 / 44 layers, KVT_RECEIVER_GPU0_SHARE=1.0), batch 8 (auto batch assumed an even split and ran out of memory
with the default 33 / 55 split).
