# 10-10 big picture: when is a KV map worth having?

Consolidation of every report (1005–1009), today's long-output pilots, a code audit, a cost model and a literature
review. The question it answers is the user's: *"maybe the conclusion is the map isn't doing much and you should just
LoRA the small model — when is a map valuable?"*

Pair: Qwen3-1.7B (A) prefills the context → map → Qwen3-8B (B) reads the question and decodes. "A+LoRA" =
the 1.7B with a LoRA (rank 3 ≈ the map adapter's 3.3M params, unless noted) trained on the SAME 8B outputs with the
SAME full-vocab KL objective, steps and held-out selection (`kvt/reason_sft.py`), decoding alone.

## 1. One-paragraph answer (so far)

Generic (FineWeb-trained) maps clearly beat the 1.7B only where the answer is a **single token after a long context**
(short QA NLL; letter-scored QuALITY / BAMBOO / ContractNLI). Everywhere the 8B must **generate** from exact context
details — reasoning over puzzle clues, HTML→TSV extraction, clinical records with thinking — generic maps fall **below
the 1.7B**. Training the map on the task's own 8B outputs rescues it (ZebraLogic .16 → .75), **but a size-matched
1.7B LoRA on the same traces matches it in every head-to-head so far**, and is ~4–5× cheaper. No paper in the literature
shows a map beating a fine-tuned small model either. The map's remaining candidate niches are (i) prefill-dominated,
short-output work where the map already beats the 1.7B and **the LoRA control has never been run** (decisive test,
queued tonight), (ii) answers that need the 8B's **own knowledge / decoder capacity** that a LoRA cannot learn from a few
traces, and (iii) **hand-off**, when A's cache already exists for free.

## 2. Master results (1.7B → 8B unless noted; Δ = paired vs A alone, 95% CI)

| regime | best map | A | B | map − A | cheaper control | source |
|---|---|---|---|---|---|---|
| short QA (HellaSwag/ARC/PIQA pooled) | KVLingo 16k | .571 | — | **+.075 [+.055,+.095]** | none run | 1006_hetero_kvlingo §2 |
| QuALITY (letters) | KVLingo 16k .658 | .586 | .756 | **+.072** | none run | §2 |
| BAMBOO PaperQA (letters) | KVLingo 16k .798 | .679 | .869 | **+.119** | none run | §2 |
| ContractNLI (letters) | Q-eval .686 | .482 (degenerate: one class on 492/500) | .660 | +.136 (FineWeb KVLingo) | none run | 1009_reasoning Part 2 |
| LongHealth (letters) | KVLingo .570 | .662 | .787 | −.092 | — | 1007, scratchpad |
| needle (1k–32k) | Recolor 200×16k .988 | 1.00 | 1.00 | ≤ 0 by construction | — | scratchpad |
| ZebraLogic (200, thinking) | H0 (map on 8B traces) .750 | .585 | .800 | **+.165** | **A+LoRA r3 .690 / r32 .715 → map − LoRA +.060 [+.005,+.12] / +.035 n.s.** | 1009_reasoning |
| ZebraLogic, 1000 synthetic puzzles | H0 recipe .750 | .585 | .800 | +.165 | (LoRA on 2000 synth: fit killed, −9) | today |
| LongHealth thinking (48) | best naive H0 .625 | .729 | .854 | −.104 | — | today |
| LongHealth thinking, task-trained (fold, 21 q) | .714 | .810 | .905 | −.096 | A+LoRA .810 | today |
| LongProc HTML→TSV 0.5k (row-F1) | naive ≤ .039 (n=8) | .289 | .621 | ≈ −.25 | **A+LoRA .387 (+.097 [+.002,+.202])**; task map pending | today |
| MuSiQue / HotpotQA (F1, thinking) | — | .418 / .527 | .479 / .737 | Bq .116 / **.422** | — | today |

Strictly: established wins over A = short QA, QuALITY, BAMBOO (FineWeb maps) and ZebraLogic (task maps). Established
losses = everything that must reproduce exact context detail in generation (LongHealth, LongProc, ZebraLogic with
FineWeb maps). **Every head-to-head with a cheaper control is a tie or a loss for the map.**

## 3. Mechanism (what we actually know)

| claim | evidence | strength |
|---|---|---|
| keys (addressing) are the bottleneck | copy test: native K + mapped V ≥ .996 recall; mapped K + native V .73–.89; key renorm lifts ridge .54→.90 | strong, one task |
| gist transfers, exact detail doesn't | LongHealth numeric questions at chance while non-numeric ≈ A; LongProc collapse; ZebraLogic clues dropped | strong for 1.7→8B (4B→8B carries detail) |
| task data is needed | ZebraLogic .16→.75; Q-eval +.07 on ContractNLI / LongHealth letters | established — **but the same data helps A+LoRA equally** |
| on-policy per se matters | student-trace P1 = K1; generic Q-on helps ContractNLI only | weak: it's *task* data, not *on-policy* data |
| more distinct contexts help | dev curve .45/.64/.78 (64 items), but 1000 synthetic = 460 real on 200 items | weak |

## 4. Code audit (nothing makes maps look broken; four things could still limit them)

Correct: RoPE positions, chat split (identical ids across arms), left padding, GQA softmax in fp32, layer pairing,
copy weights, key-renorm metadata. 8B→8B identity control ≈ native. Possible silent limits, cheapest first:
1. **train fp32 / infer bf16**: maps are trained and checkpoint-selected in fp32 but applied in bf16
   (`mapper.py:_apply_head_maps` casts weights to the cache dtype; RoPE strip/apply in bf16). Ridge weights at λ=0.01
   may rely on cancellation — exactly where exact recall lives. Test: fp32 application.
2. **K from K only, V from V only**: B's keys are predicted from A's keys alone — the side the copy test says is the
   bottleneck is denied A's value information. Test: joint [K;V] features.
3. **supervision covers only the first 1536 trace tokens** (68% of traces truncated); eval decodes up to 8192.
4. **loop detector may truncate legitimate repetitive TSV rows** on LongProc (check per-arm loop rate).

## 5. Economics (cost relative to running the 8B; FLOPs, H100 batch-1 wall-clock in brackets)

| regime | map | 1.7B (+LoRA) |
|---|---|---|
| C=330 ctx, O=5k thinking (ZebraLogic) | .97–1.00 (1.00) | .22 |
| C=16k, O=1 (letters) | .28 (.28) | .25 |
| C=16k, O=512 | .30 (.90) | .28 |
| C=16k, O=2k (LongProc-like) | .38 (.97) | .29 |
| C=16k, O=512, Q=8 questions/doc | .45 (.99) | .28 |

The map only replaces B's prefill; B still decodes with a full 8B cache. **For reasoning / long outputs the map saves
~nothing** and the 1.7B+LoRA is 4–5× cheaper; more questions per document make the map *less* valuable (B's own prefix
cache amortizes its prefill too). Map value requires long context **and** short output, or a cache that already exists
(hand-off: marginal cost ~2–3% of B's prefill). No 1.7B→8B timing has ever been measured.

## 6. Literature (agents read the three papers + 2024–26 work)

No paper shows a map beating a small model fine-tuned on the big model's outputs. Demonstrated value is always one of:
switch latency with an existing cache (NVIDIA, KVLingo: TTFT speedups that exclude the source prefill), agent
communication (C2C, HeteroFold, KVComm), or **decode-side capacity of the big model** — free-form grounded generation
(RepLiQA, CoQA), multilingual output (XQuAD), chat quality (MT-Bench-101), reasoning-on memory QA (LongMemEval
.383→.531 for 0.6B→8B), parametric knowledge (KV Prediction on TriviaQA). Exact retrieval / copying (RULER, needle,
GSM8K-with-transferred-everything) fails everywhere — the same failure we see.

## 7. What would show a map is valuable (tonight's plan, decisive first)

1. **LoRA control where the map already wins** (letters QuALITY / BAMBOO / ContractNLI, short QA): (a) *generic vs
   generic* — A+LoRA distilled from the 8B on the SAME FineWeb distillation docs as KVLingo; (b) *eval-specific* — A+LoRA
   on the same Q-eval data as the Q-eval maps. If the map still clearly beats A+LoRA, prefill-dominated QA is the niche.
2. **Decode-side knowledge**: HotpotQA (8B question-only .422 — the 8B's own knowledge matters, which a LoRA cannot
   learn): does any map beat max(A, Bq)? Then knowledge-stratified QA (PopQA-style rare entities) if promising.
3. **Cheap fixes before concluding "maps can't carry detail"**: fp32 map application; joint K+V features.
4. **Cost frontier from stored rows** (CPU) + one real `kvt timing` run for 1.7B→8B TTFT.
