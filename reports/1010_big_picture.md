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
| LongHealth thinking, task-trained (2-fold patient union, 48 q) | .625 | .729 | .854 | −.104 | **A+LoRA .771** (fold 1: map .714 / LoRA .810 / A .810; fold 2: .556 / .741 / .667) | today |
| LongProc HTML→TSV 0.5k (row-F1) | naive ≤ .039 (n=8); **task-trained map .104** (n=48) | .289 | .621 | task map **−.185 [−.275,−.102]** | **A+LoRA .387 (+.097 [+.002,+.202])** | today |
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

## 8. Night log (10-10 evening)

| test | A | map | B | Bq | verdict |
|---|---|---|---|---|---|
| fp32 vs bf16 map application, LongProc (16 items, paired) | — | bf16 .005 / fp32 .004 | — | — | **precision is not the cause** (audit item 1 ruled out) |
| HotpotQA (LongBench, F1, 48) FineWeb KVLingo | .527 | .564 (+.038) | .737 | .422 | tie with A (the 8-item preview .767 was luck) |
| HotpotQA, Q-on / H0 (ZebraLogic) maps | .527 | .566 / .539 | .737 | .422 | ties |
| QuALITY **with thinking** (96, round-robin over 31 docs) FineWeb KVLingo | **.708** | .646 (−.062) | .844 | .385 | the letters win (.674 vs .586) **disappears**: thinking lifts A more than the map |
| LongProc, LongHealth task-trained maps | see §2 | below A | | | LoRA wins both |

Reading: the letter-scored wins were the map beating a WEAK no-thinking 1.7B, not B reading the document well. Every
generation task so far lands map ≤ A. The map's limit is what it carries (gist, not addressable detail), so choosing
benchmarks will not fix it. Next (running): **J0 = train a LoRA on A's prefill jointly with the map through frozen B**
(KV-Prediction style; A learns to WRITE a cache B can address), one-variable vs R0 on ZebraLogic-200, against the
A+LoRA r3 / r32 controls on the same traces.

### J0: joint prefill LoRA + map (ZebraLogic-200, 8192-token thinking budget) — first map that beats the LoRA control

J0 = R0 recipe (FineWeb KVLingo base + rank-16 map adapter, 460 ZebraLogic-train puzzles × 8B traces, 240 steps) **plus
a rank-3 LoRA on A's linear layers trained jointly through the frozen 8B** (`reason_distill --prefill-lora-rank 3`;
3.3M + 3.5M trainable params). Held-out KL to the 8B: R0 .0345 → J0 .0241 (A+LoRA r3/r32 controls: .109 / .101).

| J0 (.780) minus | Δ acc [95% CI], 200 paired items |
|---|---|
| 8B native (.800) | −.020 [−.065, +.030] — **ties B** |
| 1.7B native (.585) | +.195 [+.125, +.265] |
| R0, same map without A's LoRA (.710) | +.070 [+.015, +.125] |
| A+LoRA r3, same traces (.690) | **+.090 [+.035, +.145]** |
| A+LoRA r32, same traces, 35M params (.715) | **+.065 [+.010, +.125]** |

**Decisive control: A with J0's own jointly-trained LoRA, decoding alone = .600** (≈ A native .585; J0 − it = +.180
[+.110, +.250]). The joint LoRA does NOT make the 1.7B a better reasoner — it changes the cache it WRITES; the gain is
the 8B decoding from that cache.

**J1 (rank-32 prefill LoRA, 35M + 3.5M) = .805 — equal to the 8B** (+.005 [−.045, +.055]); vs A+LoRA r32 (35M, same
traces) **+.090 [+.035, +.150]**; vs A+LoRA r3 +.115 [+.060, +.170]; vs R0 +.095; vs H0 +.055 [+.010, +.105].

J1's own prefill LoRA decoding alone = **.580** (= A .585): J1 − it = +.225. Both joint LoRAs leave the 1.7B's own reasoning unchanged; all of the gain is the 8B decoding from the cache the LoRA'd 1.7B writes.

So on ZebraLogic: 1.7B prefill + 8B decode with a jointly trained prefiller = the 8B's accuracy, and clearly above any
LoRA'd 1.7B on the same data. Caveat: ZebraLogic contexts are ~330 tokens, so the transfer saves no compute here —
the long-context replications (LongHealth, LongProc; queued) decide whether this is useful in practice.

## 9. Overnight results (10-10 → 10-11)

### 9a. Letter-scored QA: generic map vs a LoRA trained on the SAME docs/loss/steps — the map wins clearly
A+LoRA(FineWeb) = rank-3 LoRA on the 1.7B distilled from the 8B on the canonical KVLingo distillation docs
(500 FineWeb docs, 400 steps, KL on the same 128-token continuations). A+LoRA(Q-eval) = same docs as the Q-eval maps.
Paired, document-clustered 95% CIs (1.7B → 8B).

| bench | A | map | A+LoRA | B | map − A+LoRA |
|---|---|---|---|---|---|
| QuALITY (500) | .586 | .674 | .588 | .756 | **+.086 [+.050, +.120]** |
| ContractNLI (500) | .482 | .618 | .482 | .660 | **+.136 [+.020, +.267]** |
| BAMBOO (84) | .679 | .798 | .774 | .869 | +.024 [−.039, +.086] (tie) |
| LongHealth (400) | .662 | .527 | .665 | .787 | **−.138 [−.193, −.083]** |
| HellaSwag (500) | .594 | .700 | .608 | .740 | **+.092 [+.060, +.124]** |
| PIQA (500) | .740 | .780 | .746 | .792 | **+.034 [+.006, +.062]** |
| ARC-C (500) | .380 | .478 | .416 | .548 | **+.062 [+.024, +.100]** |
| QuALITY, eval-specific (Q-eval map vs Q-eval LoRA) | .586 | .680 | .628 | .756 | **+.052 [+.014, +.087]** |
| ContractNLI, eval-specific | .482 | .686 | .658 | .660 | +.028 [−.002, +.064] |

The same 500 docs that move the map by +.09–.14 barely move a LoRA'd 1.7B (+.00–.04): the map lets the 8B's own
capability answer; a LoRA cannot pour that capability into the 1.7B from 500 docs. **This is a real map niche:
single-token answers after a long context** (where transfer also saves ~70% of compute).

### 9b. With generation / thinking, generic maps lose that edge
| bench (thinking) | A | FineWeb map | best other | B |
|---|---|---|---|---|
| QuALITY-think (96) | .708 | .646 | Q-eval map .729; Q-eval LoRA .698; FineWeb LoRA .667; generic joint .698 | .844 |
| BAMBOO-think (84) | .833 | .786 | — | .881 |
| HotpotQA F1 (48) | .527 | .564 | FineWeb LoRA .509 | .737 |
| MuSiQue F1 (48) | .418 | .444 | FineWeb LoRA .326 | .479 |
| 2WikiMQA F1 (48) | .573 | .497 | — | .717 |

### 9c. Joint prefill LoRA (A learns to write the cache) — replications
| task | A | map (no joint) | **joint map** | joint LoRA alone | A+LoRA (same data) | B |
|---|---|---|---|---|---|---|
| ZebraLogic-200, J1 r32 | .585 | .710 | **.805**; seed 1: **.790** | .580 | .715 | .800 |
| LongHealth-think (2 folds, 48) r3 | .729 | .625 | .646 | .813 | .771 | .854 |
| LongProc row-F1 (48) r3, 56 steps | .289 | .104 | **.238** | .206 | .387 | .621 |
| generic joint (HotpotQA+GSM8K traces, r32) → ZebraLogic / QuALITY-think / LongHealth-think | .585 / .708 / .729 | — | .550 / .698 / .667 | — | — | |

Joint training replicates on ZebraLogic (2 seeds, both = B) and more than doubles LongProc (.104 → .238), but the
long-context joint maps are still below A, trained on far less (LongHealth: 10 patients per fold; 56 steps vs 240).
A GENERIC joint map does not transfer to new tasks. Next (running): QuALITY-think with 237 training articles, 240 steps:
map-only vs joint vs A+LoRA r32 on identical 8B traces; LongProc joint at 2× steps.

### 9d. Iteration Q: QuALITY-think with enough task data (237 non-eval articles, 480 traces, 240 steps) — 96 rows
| arm (same 96 rows, 28 stories) | acc | vs A [doc-clustered 95% CI] |
|---|---|---|
| A (1.7B) | .708 | |
| A+LoRA r32 on the same 8B traces | .729 | +.021 [−.081, +.118] |
| map only (kvfw + rank-16, same traces) | .750 | +.042 [−.054, +.130] |
| **joint map (map + prefill LoRA r32)** | **.771** | +.062 [−.022, +.147]; vs LoRA +.042 [−.073, +.144]; vs B −.073 [−.143, −.010] |
| joint prefill LoRA alone | .698 | |
| B (8B) | .844 | |

Same ordering as ZebraLogic (joint > map-only > LoRA > A), but 28 documents cannot resolve it → all 500 eval rows
queued for every arm. LongProc joint at 2× steps (112): **.361** (vs 56 steps .238: +.122 [+.057, +.196]; vs A
+.071 [−.024, +.172]; vs A+LoRA(56 steps) .387: −.026, tie) → matched LoRA at 112 / 224 steps and joint at 224 queued.
