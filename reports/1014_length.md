# 1014: Can a generic map work? Data × mapped-prefix length × supervised length (1.7B → 8B, KVLingo)

Status 2026-10-15 ~18:00 UTC. Sections 3–9 below were consolidated at ~06:30 UTC (the pod's `/workspace` then stalled
for ~9.5 h; the study moved to a fresh 4×H200 pod at ~16:30). **Rounds 2–3 (generic reasoning chat) ran 16:29–17:45 —
results in "Rounds 2–3" below**; arms that finished before the stall and still say "CI pending" were not recomputed.

## 1. Question

Is there a **generic** (not task-specific) 1.7B → 8B KVLingo map that beats the 1.7B alone on the QA / reasoning evals
and ideally approaches the task maps? The task maps are trained on each task's train questions plus 8B thinking traces.
Three knobs, one at a time:
1. **training data:** FineWeb web text vs generic chat / reasoning data (AM-Qwen3);
2. **mapped-prefix length:** fixed / mixed / natural (the chat prompt as is);
3. **supervised continuation length:** fixed 1k / 4k vs natural (the whole response).

The user's current hypothesis: "generic reasoning traces, but longer" or "generic chat, but longer" could work, because
the earlier chat attempts used only a short prefill and short supervision.

Bar: a "win" vs 1.7B = paired 95% CI excludes 0. Everything else is a tie ("winning = clearly winning").

## 2. Setup and recipe

| item | setting |
|---|---|
| pair / method | 1.7B prefills → mapped → 8B decodes; KVLingo = relative-depth ridge base (FineWeb 200 × 32k, stride 16, nu 2, uncentered, λ .01) + rank-16 adapter distilled by final-logit forward KL |
| learned stage (shared) | 1,280 train + 100 held-out docs, 160 steps × 8 docs (1 pass), lr 3e-4 constant (5% warmup), early stop (patience 4, every 5 steps), `doc_overlap allow`, seed 0 |
| FineWeb docs | docs reaching 16,384 tokens (`draw16384`), truncated to prefix P + supervised S; the same docs in every FineWeb arm |
| chat docs (AM-Qwen3) | prompt layout: mapped = `<\|im_start\|>user\n` + the prompt; supervised = assistant tail + `<think>` + the Qwen3-235B response (fixed = its first S tokens; natural = all of it, capped). Rows are 13-gram decontaminated against all evals (dc2). `amR` = math + code + science, `amC` = other + multiturn + IF |
| eval, thinking on | 4,096 new tokens; out-of-budget items retried at 8,192 (numbers are after retry) |
| eval sizes | primary: ZebraLogic 200, QuALITY-think 200, LongHealth-think 100 (10 patients). Screen: thinking on 50 (ContractNLI / BAMBOO / LongBench v2); thinking off short 50 (HellaSwag / PIQA / ARC-C), long 500 capped at eval size (QuALITY 500, ContractNLI 500, BAMBOO 84, LongHealth 200, LongBench v2 97) |
| statistics | paired on common items; 95% CI by whole-document cluster bootstrap (10,000 resamples); `*` = CI excludes 0 |
| hardware | new maps fit + evaluated on **H200**. Natives (1.7B / 8B), the 1013 generic map and the task maps were evaluated on **H100** (1013 store). This mixes GPU types (declared) |
| power | half-width of a paired map-vs-map CI: ±.055–.065 at n=200, ±.09 at n=100, **±.12–.15 at n=50**. At 50 items only ZebraLogic-sized effects (≥ .15) resolve |

## 3. What was run

Common slug: `kvlingo · fineweb n200+32 L32768 s16 scan160000 pool:rows250k-2250k · base nu2 uncentered · distill
n1280+100 … steps160 rank16 cont1024 loss:kl1 lr:constant docs:overlap-base · stop:early(p4,every5) · seed0`. Each row
lists only the part that differs. "ES" = early-stop step / best step.

### Round 0: FineWeb, prefix × supervision (done)

| arm | rc | differs from common | ES | status |
|---|---|---|---|---|
| pre512_sup1k | b1c8e2096e86 | L1536 draw16384 | cap 160 / 159 | done (Z200 Q200 LH100) |
| pre1k_sup1k | ba298e701117 | L2048 draw16384 | 160 / 154 | done (+ full screen) |
| pre4k_sup1k | 7f0e1bd3bfae | L5120 | 160 / 159 | done, **100 items** only |
| pre8k_sup1k | 9381ac006ded | L9216 | 160 / 149 | done (+ full screen) |
| pre12k_sup1k | 316c037f7a9d | L13312 | 160 / 159 | done (Z200 Q200 LH100) |
| mix1k8k_sup1k | 32ae74e6474c | L9216 prefixes1024+8192 | 160 / 159 | done (Z200 Q200 LH100) |
| mix3to1_sup1k | abede1666fe0 | L9216 prefixes1024+1024+1024+8192 | 160 / 154 | done (+ full screen) |
| pre1k/4k/8k_sup4k | 5d6bf1d36116 / dda14c1fdf2e / 69d910def335 | cont4096, L = P + 4096 | cap | done, **100 items** only |
| docs3x (1k/1k) | 56514c03f087 | n3840 steps480 (warmup 8 steps) | **190 / 170** (saw ≈ 1.06× the docs) | done (Z200 Q200 LH100) |
| lr1e-3 (1k/1k) | 2ae14443d69d | lr 1e-3 | **95 / 75** | done (Z200 Q200); LH not run |
| repeat (1k/1k) | 28bae3c6278d | cont1024:repeat (supervise a verbatim restatement of the prefix) | 160 / 140 | **evals failed**: Z 154/200, Q 3/200 |

### Round 1: on-policy FineWeb (done; supervised = 8B's own sampled 1,024-token continuation)

| arm | rc | differs from its `next` twin | loops in train continuations | ES | status |
|---|---|---|---|---|---|
| pre1k_sup1k_policy | b1ec15be90eb | cont1024:policy | 432 / 1380 (31%) | 160 / 159 | done (Z200 Q200 LH100) |
| pre8k_sup1k_policy | f31ed0cfc8b7 | cont1024:policy | 437 / 1380 (32%) | **85 / 65** | done (Z200 Q200 LH100) |
| mix3to1_sup1k_policy | 5d29e079d3b4 | cont1024:policy | 415 / 1380 (30%) | 160 / 149 | done (Z200 Q200 LH100) |

### Rounds 2–3: generic reasoning chat (run 16:29–17:45 UTC on the 4×H200 pod; H200)

Data: AM-Qwen3-Distilled (Qwen3-235B thinking-mode responses to 1.89M generic prompts; pinned rev 49844817),
`am-qwen3/reasoning` = math 818 / code 439 / science 123 rows (1,280 train + 100 held-out), prompt ≤ 8,192 tokens
(p50 80, p90 316), response ≥ 1,024 tokens (p50 3.5k), 13-gram decontaminated against every eval. Prompt layout:
1.7B prefills `<|im_start|>user\n<prompt>` (mapped), 8B is supervised on `<|im_end|>\n<|im_start|>assistant\n<think>…`.
Everything else = the common recipe. Same rows in every amR arm.

| arm | rc | supervised span | ES | ZebraLogic 200 | (OOB) | QuALITY-think 200 | LongHealth-think 100 |
|---|---|---|---|---|---|---|---|
| 1.7B / 8B (H100 refs) | — | — | — | .595 / .79 | 75 / 41 | .665 / .865 | .74 / .85 |
| task KVLingo (H100) | — | — | — | .79 | 39 | .72 | .79 |
| FineWeb 1k/1k (Round 0) | ba298e701117 | next 1,024 web tokens | 160/154 | .35 | 117 | .65 | .64 |
| FineWeb, prefix_mix = amR prompt-length quantiles (28…429) | 87dd787336c4 | next 1,024 web tokens | 160/159 | .26 | 130 | .63 | .57 |
| **amR_nat_sup1k** | 035ed1efe860 | first 1,024 tokens of 235B's response | 160/149 | .365 | 122 | .625 | .63 |
| **amR_nat_natural4k** | 3ba4e6d11ff0 | 235B's whole response, cap 4,096 (reaches `</think>` + answer) | 160/154 | **.395** | 114 | **.70** | .61 |
| **amR_nat_sup1k_policy** | 456e77983fa1 | first 1,024 tokens of **8B's own** thinking response (sampled after prompt + TAIL) | 160/159 | .36 | 125 | .64 | .65 |
| amR_nat_natural4k_policy | 0e5719c23993 | 8B's own whole response (stops at `<|im_end|>`), cap 4,096 (643 / 1,380 stopped, 737 hit the cap) | 160/134 | .33 | 126 | (running) | (running) |

Paired contrasts (95% cluster CI; `*` excludes 0):

| contrast | ZebraLogic 200 | QuALITY-think 200 |
|---|---|---|
| amR_sup1k − FineWeb at the same short prefix lengths (data effect) | **+.105 [+.035, +.175] \*** | — |
| FineWeb short prefixes − FineWeb 1k/1k (prefix effect) | **−.09 [−.16, −.02] \*** | — |
| amR_sup1k − FineWeb 1k/1k | +.015 [−.055, +.085] | — |
| amR_natural4k − amR_sup1k (supervised length) | +.03 [−.035, +.095] | +.075 [.000, +.15] (borderline) |
| amR_sup1k_policy − amR_sup1k (whose traces) | −.005 [−.08, +.07] | +.015 [−.05, +.08] |
| amR_natural4k − FineWeb 1k/1k | +.045 [−.015, +.105] | +.05 [−.01, +.11] |
| amR_natural4k − 1.7B | **−.20 [−.28, −.125] \*** | +.035 [−.02, +.095] |
| amR_sup1k − 1.7B | **−.23 [−.305, −.155] \*** | — |

Read:
- **At matched (short) prefix lengths, reasoning traces beat web text on ZebraLogic (+.105 \*)** — the first clean data
  effect. But very short prefixes hurt (−.09 \* for FineWeb), so the reasoning-chat map only gets back to the FineWeb
  1k level.
- **The task-map recipe on generic prompts does not transfer the task map's ZebraLogic gain**: on-policy 8B traces on
  generic math/code/science prompts = .36 (task map .79). Supervising longer (the whole response) is the best generic
  map so far (Z .395, Q .70) but every amR contrast is a tie, and ZebraLogic stays −.20 \* below 1.7B with the same
  failure mode (≈ 57% of puzzles run out of the 8,192-token budget; wrong answers are rare).
- Long-context QA: reasoning chat does not hurt QuALITY (.70 at natural4k, tie with 1.7B) despite never seeing long
  prefixes; LongHealth stays ≈ .61–.65 (below 1.7B .74 for every generic map).
- **Decision (user's rule): paused.** The last arm, amR_natural4k_policy (8B's own whole response), scored ZebraLogic
  .33 (126/200 out of budget) — no better than the other reasoning-chat arms and far below 1.7B (.595). Neither
  on-policy traces nor longer supervision makes generic reasoning data approach the task map (.79), so the generic
  reasoning / chat investigation is paused; general chat (`amC`) was not run (the user expects chat to be further from
  ZebraLogic than reasoning). The open generic question moves to **capacity** (§ Round 5).

### Round 5: capacity (rank 16 → 256) and data per length — done (no effect)

| map | ZebraLogic r16 | ZebraLogic r256 | QuALITY-think r16 | QuALITY-think r256 |
|---|---|---|---|---|
| FineWeb 1k/1k | .35 | .34 | .65 | .675 |
| FineWeb 8k/1k | .21 | .17 | .72 | .665 |
| 1:1 mix 1k+8k | .315 | .30 | .695 | .69 |
| 1:1 mix, 2× data (2,560 docs × 320 steps, r16) | .29 | — | .695 | — |
| 1.7B | .595 | | .665 | |

Paired (n = 200, 95% cluster CI): r256 − r16 is a tie for every map except 8k on QuALITY (−.055 [−.105, −.005] \*).
mix − mean(components): ZebraLogic +.035 (r16) / +.045 (r256), interaction +.010 [−.062, +.080]; QuALITY +.010 / +.020,
interaction +.010 [−.060, +.083]. 2×-data mix − r16 mix: −.025 / .000. mix r256 − best component: −.040 (Z, vs 1k) /
+.025 (Q, vs 8k). **Neither more capacity in the linear per-token map nor more data per length lets one mixture escape
the length trade-off**; the mixture stays at the average of its parts.

### Generation benchmarks, final (all arms scored 2026-10-15 ~22:40 UTC)

| arm | DevEval pass@1 (500 / 76 repos) | QMSum key-fact recall (274 / 34 meetings) |
|---|---|---|
| 1.7B native | .274 | .322 |
| 8B native | .380 | .395 |
| 8B without context | .156 | .110 |
| old generic ridge / HeteroFold / KVLingo | .176 / .192 / .218 | .165 / .260 / .272 |
| new generic FineWeb 1k/1k (rc-ba298e701117) | .216 | .312 |
| new generic FineWeb mix 1k×3+8k (rc-abede1666fe0) | .208 | .294 |
| new generic reasoning chat natural4k (rc-3ba4e6d11ff0) | .224 | .280 |
| task ridge / HeteroFold / KVLingo | .160 / .306 / .306 | .164 / .244 / .344 |
| 1.7B + LoRA r3 / r32 (task responses; 1.7B alone) | ≈ .264 / ≈ .258 (132 / 129 of 500, before the retry rows) | .343 / .346 |

Every generic map is below 1.7B on both (closest: FineWeb 1k/1k on QMSum .312 vs .322). Task maps reach / pass 1.7B; on
DevEval the task maps (.306) are above the matched LoRA (≈ .26), on QMSum LoRA ties the task KVLingo map. Plot:
`plots/1013_p1_accuracy.png` (generation group).

### All-eval screen of the generic candidates (2026-10-15 ~23:40 UTC; full tables: `reports/1015_generic_screen_final.md`)

Macro over each supergroup's benchmarks, paired vs 1.7B (A), stratified bootstrap 95% CI; gap closed = Σ(map − A) /
Σ(B − A). Reasoning off: short QA 50 items each, long QA 500 rows (= whole eval sets for BAMBOO / LongHealth / LongBench v2).

| supergroup | arm | Δ vs 1.7B | gap closed | W / T / L vs A |
|---|---|---|---|---|
| short context · reasoning off (HellaSwag, PIQA, ARC-C) | old generic | +.093 [+.027, +.160] \* | .45 | 1 / 2 / 0 |
| | FineWeb 1k/1k · 8k/1k · mix 3:1 | +.093 · +.087 · +.087 (all \*) | .45 · .42 · .42 | 1 / 2 / 0 each |
| | **reasoning chat natural4k** | **+.113 [+.053, +.180] \*** | **.55** | 2 / 1 / 0 |
| long context · reasoning off (QuALITY, ContractNLI, BAMBOO, LongHealth, LongBench v2) | old generic | +.046 [+.013, +.080] \* | .26 | 1 / 3 / 1 |
| | FineWeb 8k/1k | +.084 [+.049, +.119] \* | .47 | 3 / 2 / 0 |
| | **FineWeb mix 3:1** | **+.095 [+.063, +.129] \*** | **.53** | 4 / 0 / 1 |
| | reasoning chat natural4k | +.072 [+.036, +.108] \* | .40 | 2 / 2 / 1 |
| | FineWeb 1k/1k (4/5 benches) | +.065 [+.034, +.097] \* | .37 | 3 / 0 / 1 |
| long context · reasoning on (same 5, 50 items; QuALITY / LongHealth more above) | best generic (FineWeb 1k/1k) | +.028 [−.036, +.095] | — | 1 / 4 / 0 |
| | task KVLingo | +.052 [−.011, +.116] | — | 0 / 5 / 0 |
| short context · reasoning on (ZebraLogic, 50) | every generic | −.22 to −.40 \* | — | 0 / 0 / 1 |

### Overall answer (revised 2026-10-15 ~23:40 UTC)

- **Short-output QA (reasoning off): YES, a generic map beats 1.7B.** Every new generic map is significantly above 1.7B
  on both reasoning-off supergroups; the FineWeb 3:1 mix closes 53% of the 1.7B → 8B gap on long-context reading QA
  (old generic map: 26%), reasoning chat closes 55% on short QA. This is the prefill-dominated setting where transfer
  saves the most time.
- **Long-output tasks (reasoning on, code, summaries): NO.** Every generic map ties (long-context QA thinking on) or
  loses to 1.7B (ZebraLogic, DevEval, QMSum); only task-trained maps (or a task LoRA on 1.7B) reach / pass 1.7B there.
- The earlier "Overall answer" below was written before the reasoning-off screen finished; it understated the
  short-output result.

### Overall answer (as of 2026-10-15 ~20:45 UTC)

**No: within this map family (a linear, per-token, position-independent K/V map, ridge base + distilled low-rank
correction) no generic map tried beats running 1.7B alone on the reasoning / generation evals.** Tried, one knob at a
time: training data (FineWeb, generic reasoning chat), mapped-prefix length (512–12k, mixtures, natural prompts),
supervised length (1k, 4k, natural whole responses), supervision source (real text, 8B on-policy, restatement), docs,
lr, adapter rank and data per length. Best generic results: ZebraLogic .395 (1.7B .595), QuALITY-think .72 / .70 (ties
1.7B .665), LongHealth-think ≤ .67 (1.7B .74), DevEval .224 (1.7B .274, −.050 \*), QMSum .294 (1.7B .322, −.028 \*).
Generic maps do tie or beat 1.7B on reasoning-off QA (short QA +.09 \* macro; long reasoning-off QA point estimates
above 1.7B), the prefill-dominated setting where transfer saves the most time. Task-specific maps are the only maps that
match 1.7B on DevEval / QMSum and beat it on ZebraLogic (.79); the matched 1.7B + LoRA baseline (1013) ties the task map
everywhere except ZebraLogic. The remaining untested direction is a different map family (non-linear, or context-aware
across tokens), not more data / length / capacity for the linear map.

The deployed map is linear per token: for each of 36 B layers and K / V, a dense 2,048 × 1,024 matrix
W = W0 (closed-form ridge, full rank) + U V (U 2,048×r, V r×1,024, trained by KL; folded at the end). Mixtures of
prefix lengths landed at the average of their components, which is what a capacity- or data-limited fit predicts.
Design (reviewed): r 256 with the lr scaled to keep the update size (3e-4·√(16/256) = 7.5e-5) for 1k / 8k / the 1:1 mix,
plus a data-matched r16 mix (2,560 docs × 320 steps, 1,280 per length = the specialists' count); ZebraLogic 200 +
QuALITY-think 200 each. Read-out: the interaction (mix − mean of components) at r256 vs r16, and the 2×-data mix vs
the r16 mix. Configs: `kvlingo_{mix1k8k,pre1k,pre8k}_sup1k_r256lr75` (rc-6bcf1c948367 / e6249f97cc0f / da53f62ceca0),
`kvlingo_mix1k8k_sup1k_docs2x` (rc-3733e8dc5ee3).

### Generation benchmarks with the new generic maps (QMSum key-fact recall, 274 queries / 34 meetings)

| arm | recall | − 1.7B (paired, meeting-clustered 95% CI) |
|---|---|---|
| 1.7B / 8B / 8B without context | .322 / .395 / .110 | 8B − 1.7B **+.073 [+.044, +.101] \*** |
| old generic KVLingo / HeteroFold / ridge | .272 / .260 / .165 | KVLingo **−.050 [−.080, −.019] \*** |
| new generic: reasoning chat natural4k | .280 | **−.041 [−.065, −.016] \*** |
| new generic: FineWeb mix 1k×3+8k | .294 | **−.028 [−.055, −.002] \*** |
| task KVLingo (QMSum train items, 8B responses) | .344 | +.022 [−.007, +.050] (tie) |

task − reasoning chat **+.064 [+.031, +.096] \***; FineWeb mix − old generic +.022 [−.001, +.045]. Every generic map is
below 1.7B on summarization; the task map ties 1.7B.

DevEval (pass@1, 500 items / 76 repos, repo-clustered 95% CI):

| arm | pass@1 | − 1.7B |
|---|---|---|
| 1.7B / 8B / 8B without context | .274 / .380 / .156 | 8B − 1.7B **+.106 [+.064, +.146] \*** |
| old generic KVLingo / HeteroFold / ridge | .218 / .192 / .176 | KVLingo **−.056 [−.099, −.014] \*** |
| new generic: reasoning chat natural4k | .224 | **−.050 [−.097, −.006] \*** |
| new generic: FineWeb mix 1k×3+8k | .208 | **−.066 [−.109, −.024] \*** |
| task KVLingo (DevEval train repos, 8B responses) | .306 | +.032 [−.006, +.070] (tie) |

task − reasoning chat **+.082 [+.042, +.123] \***; reasoning chat − old generic +.006 (tie). On both generation
benchmarks every generic map (old or new) is significantly below running 1.7B alone; the task maps return to 1.7B level
(≈ 30% of the 8B − 1.7B gap, n.s.).

| other arms | status |
|---|---|
| amC_nat_sup1k (`am-qwen3/chat`: other 1,116 / multiturn 212 / IF 52) | parked (user: chat is further from ZebraLogic than reasoning; run only if reasoning chat works) |
| amR / mathcode transcript P1k / P8k S1k | not run |
| LongAlign (long-prompt chat) | **dropped** (answers ≈ 180–190 tokens, non-thinking) |
| 3× docs for an amR arm | only if its best checkpoint is at the step cap (user rule): sup1k best @149 → no; natural4k @154 → no; sup1k_policy @159 → qualifies (queued only if the investigation continues) |

### Controls and references

| arm | status |
|---|---|
| pre1k_sup1k seed 1 (rc-6ecd6c044845; fit-noise floor) | **blocked**: fit at step 115/160 (best KL .0569 @ 114) at the stall. Z200 / Q200 queued |
| 1.7B, 8B, 1013 generic (rc-a11b3dc31fd7, 896 prefix / 128 supervised, draw 8192), 1013 task KVLingo | existing 1013 results, H100 |
| Generation benches DevEval, QMSum | **partial**. QMSum (274 items) generations done for 1.7B, 8B, 8B-question-only, and the generic KVLingo / ridge / HeteroFold maps (rc-a11b3dc31fd7 / 9e9550b4a812 / aba17df13c7f). Judge only partly run, no scores. Task QMSum fits in progress: ridge k=4 selected, HeteroFold at statistics, KVLingo **crashed on try 1** (`TypeError: SplitObjective.source_layers() takes 2 positional arguments but 3 were given`; a code bug, so retry 2 will likely fail too). DevEval gold check nearly done |

## 4. Results

### (a) Thinking-on primary contrasts (ZebraLogic 200 / QuALITY-think 200 / LongHealth-think 100)

| map (prefix / supervised) | ZebraLogic | QuALITY-think | LongHealth-think | Z looped / OOB |
|---|---|---|---|---|
| 1.7B / 8B | .595 / .79 | .665 / .865 | .74 / .85 | 0/75 · 0/41 |
| task KVLingo | .79 | .72 | .79 | 0 / 39 |
| 1013 generic (896 / 128) | .185 | .64 | .56 | 15 / 143 |
| 512 / 1k | **.36** | .67 | .64 | 5 / 118 |
| 1k / 1k | .35 | .65 | .64 | 10 / 117 |
| 4k / 1k (100 items) | .29 | .68 | .64 | 5 / 63 |
| 8k / 1k | .21 | **.72** | .66 | 19 / 134 |
| 12k / 1k | .265 | .685 | .67 | 20 / 122 |
| mix 1k+8k (1:1) | .315 | .695 | .65 | 7 / 122 |
| mix 1k×3+8k | .315 | .705 | .66 | 12 / 120 |
| 1k / 4k · 4k / 4k · 8k / 4k (100 items) | .32 · .30 · .25 | .67 · .69 · .70 | .66 · .69 · .70 | 0 · 0 · 4 looped |
| 1k / 1k, docs3x (early-stopped 190 of 480 → ≈ 1.06× docs) | .335 | .665 | .62 | 12 / 119 |
| 1k / 1k, lr 1e-3 (stopped at 95) | .26 | .64 | — | 12 / 132 |
| 1k / 1k, supervised = verbatim repeat | .03 (n=154) | failed | — | 38 / 110 |
| **on-policy** 1k / 1k | .305 | **.73** | .61 | 12 / 125 |
| **on-policy** 8k / 1k (stopped at 85) | **.095** | .655 | .66 | **54** / 125 |
| **on-policy** mix 1k×3+8k | .26 | **.73** | .61 | 10 / 135 |

vs 1.7B (overnight report, cluster bootstrap):

| map | ZebraLogic | QuALITY-think | LongHealth-think |
|---|---|---|---|
| task KVLingo | +.195 [+.135, +.26] * | +.055 [−.015, +.125] | +.05 [−.01, +.11] |
| 1013 generic | −.41 [−.485, −.335] * | −.025 [−.10, +.045] | −.18 [−.27, −.09] * |
| 512 / 1k | −.235 [−.315, −.155] * | +.005 [−.065, +.07] | −.10 [−.17, −.02] * |
| 1k / 1k | −.245 [−.32, −.17] * | −.015 [−.07, +.045] | −.10 [−.19, −.02] * |
| 8k / 1k | −.385 [−.46, −.31] * | +.055 [−.005, +.12] | −.08 [−.16, .00] |
| 12k / 1k | −.33 [−.41, −.25] * | +.02 [−.045, +.085] | −.07 [−.14, .00] |
| mix 1k×3+8k | −.28 [−.355, −.20] * | +.04 [−.03, +.11] | −.08 [−.14, −.01] * |
| 8k / 4k (n=100) | −.38 [−.49, −.27] * | −.02 [−.11, +.07] | −.04 [−.10, +.02] |
| on-policy 1k / 1k | −.29 (CI pending) | +.065 (CI pending) | −.13 (CI pending) |
| on-policy mix | −.335 (CI pending) | +.065 (CI pending) | −.13 (CI pending) |
| on-policy 8k / 1k | −.50 (CI pending) | −.01 (CI pending) | −.08 (CI pending) |

### (b) Comprehensive sweep, every config × every eval

The two tables have the same rows. "—" = not run. Small numbers in brackets give n when it differs from the column
header. Thinking on, after retry.

**Thinking on**

| config | ZebraLogic 200 | QuALITY 200 | LongHealth 100 | ContractNLI 50 | BAMBOO 50 | LongBench v2 50 |
|---|---|---|---|---|---|---|
| 1.7B | .595 | .665 | .74 | .60 | .76 | .18 |
| 8B | .79 | .865 | .85 | .70 | .84 | .44 |
| 1013 generic | .185 | .64 | .56 | .64 | .78 | .36 |
| task KVLingo | .79 | .72 | .79 | .66 | .84 | .26 |
| FW 512/1k | .36 | .67 | .64 | — | — | — |
| FW 1k/1k | .35 | .65 | .64 | .72 | .82 | .38 |
| FW 4k/1k | .29 [100] | .68 [100] | .64 | — | — | — |
| FW 8k/1k | .21 | .72 | .66 | .66 | .78 | .30 |
| FW 12k/1k | .265 | .685 | .67 | — | — | — |
| FW mix 1k+8k | .315 | .695 | .65 | — | — | — |
| FW mix 1k×3+8k | .315 | .705 | .66 | .68 | .80 | .26 |
| FW 1k/4k | .32 [100] | .67 [100] | .66 | — | — | — |
| FW 4k/4k | .30 [100] | .69 [100] | .69 | — | — | — |
| FW 8k/4k | .25 [100] | .70 [100] | .70 | — | — | — |
| FW 1k/1k docs3x | .335 | .665 | .62 | — | — | — |
| FW 1k/1k lr 1e-3 | .26 | .64 | — | — | — | — |
| FW 1k/1k repeat | .03 [154] | fail | — | — | — | — |
| FW on-policy 1k/1k | .305 | .73 | .61 | — | — | — |
| FW on-policy 8k/1k | .095 | .655 | .66 | — | — | — |
| FW on-policy mix | .26 | .73 | .61 | — | — | — |
| FW 1k/1k seed 1 | blocked | blocked | — | — | — | — |
| amR prompt sup1k | blocked | blocked | blocked | blocked | blocked | blocked |

At 50 items, the 50-item ZebraLogic / QuALITY / LongHealth screen agrees with the 200/100-item numbers within noise (Z
1.7B .58, 8B .80, old .16, task .82, 1k .36, 8k .18, mix .26).

**Thinking off (+ generation)**

| config | HellaSwag 50 | PIQA 50 | ARC-C 50 | QuALITY 500 | ContractNLI 500 | BAMBOO 84 | LongHealth 200 | LongBench v2 97 | DevEval | QMSum |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.7B | .50 | .70 | .28 | .552 | .478 | .679 | .675 | .258 | pending | gen done, judge pending |
| 8B | .68 | .84 | .58 | .768 | .636 | .869 | .815 | .443 | pending | gen done, judge pending |
| 1013 generic | .62 | .78 | .36 | .594 | .632 | .774 | .540 | .330 | pending | gen done, judge pending |
| task KVLingo | — | — | — | — | — | — | — | — | pending | QMSum fit crashed |
| FW 1k/1k | .60 (.63 @200) | .78 (.765 @200) | .38 | .614 | .648 | .786 | .595 | .42 [50] | — | — |
| FW 8k/1k | .60 | .80 | .34 | .596 | .630 | .810 | .635 | .392 | — | — |
| FW mix 1k×3+8k | .60 | .80 | .34 | .622 | .654 | .798 | .610 | .433 | — | — |
| amR prompt sup1k | blocked | blocked | blocked | blocked | blocked | blocked | blocked | blocked | — | — |

On the same 200 items, HellaSwag / PIQA give 1.7B .53 / .725 and 8B .685 / .78. No other config was run on the
thinking-off screen.

CIs available (screen dry run; pre1k at 50 items): short reasoning-off macro vs 1.7B: FW 1k/1k +.093 [+.027, +.167] *,
FW 8k/1k +.087 [+.020, +.153] *, old generic +.093 [+.027, +.160] * (identical). Long reasoning-on macro (5 evals):
FW 1k/1k +.028 [−.036, +.095], task +.052 [−.011, +.116], old generic +.008 [−.056, +.072] (all ties). 50-item
singles vs 1.7B: LongBench v2-think 1k/1k +.20 [+.04, +.36] * (old generic +.18 *), ContractNLI-think 1k/1k
+.12 [.00, +.24]. Thinking-off 500-item map rows: **CI pending (/workspace stalled)**.

### (c) Contrasts per knob (paired; n = 200 / 200 / 100 unless noted)

| knob | contrast | ZebraLogic | QuALITY-think | LongHealth-think |
|---|---|---|---|---|
| prefix | 512 − 1k | +.01 [−.05, +.07] | +.02 [−.03, +.07] | .00 [−.06, +.07] |
| prefix | 8k − 1k | **−.14 [−.20, −.08] *** | **+.07 [+.015, +.125] *** | +.02 [−.07, +.12] |
| prefix | 12k − 8k | +.055 [−.005, +.115] | −.035 [−.08, +.01] | +.01 [−.11, +.13] |
| prefix mix | mix1k8k − chord (mean of 1k & 8k) | +.035 [−.018, +.087] | +.01 [−.04, +.062] | .00 [−.10, +.08] |
| prefix mix | mix − best single length | −.035 [−.10, +.03] | −.025 [−.08, +.03] | −.01 [−.12, +.08] |
| prefix mix | mix3to1 − 1k | −.035 [−.10, +.03] | +.055 [−.005, +.115] | +.02 [−.07, +.11] |
| sup length | 4k − 1k @ prefix 1k / 4k / 8k (n=100) | −.06 / +.01 / +.02 (all ties, ±.09) | +.05 / +.01 / −.01 (ties) | +.02 / +.05 / +.04 (ties) |
| training amount | docs3x − 1×. Really ≈ 1.06× docs: early-stopped | −.015 [−.07, +.04] | +.015 [−.05, +.08] | −.02 [−.12, +.10] |
| lr | 1e-3 − 3e-4 (also stops at 95 steps) | **−.09 [−.16, −.025] *** | −.01 [−.075, +.055] | — |
| supervision content | repeat − next (n=154) | **−.338 [−.416, −.26] *** | — | — |
| supervision source | policy − next @ 1k | −.045 (CI pending) | +.08 (CI pending) | −.03 (CI pending) |
| supervision source | policy − next @ 8k (policy stopped at 85) | −.115 (CI pending) | −.065 (CI pending) | .00 (CI pending) |
| supervision source | policy − next @ mix3to1 | −.055 (CI pending) | +.025 (CI pending) | −.05 (CI pending) |
| data (chat vs web) | amR − FineWeb short-prefix control | **not run** | | |
| sup length (natural) | amR natural4k − amR sup1k | **not run** | | |

Thinking off (point estimates): every FineWeb map is within ±.04 of the 1013 generic map, except LongHealth (+.055 to
+.095) and LongBench v2 (+.06 to +.10). The 8k − 1k
difference flips sign by eval (QuALITY −.018, BAMBOO +.024, LongHealth +.04): all ties at this power.

## 5. Conclusions so far

1. **No generic map beats 1.7B on reasoning (ZebraLogic).** The best is .36 (512/1k) vs 1.7B .595 (−.235 *); the
   task map is at .79. No FineWeb knob closes this gap: prefix 512–12k, mixtures, 4k supervision, more steps / docs,
   higher lr, on-policy supervision. The short-prefix maps (512/1k, 1k/1k) are +.17 above the 1013 generic map
   (.185; 50-item screen 1k − old +.20 [+.08, +.32] *), so 1k supervision repaired part of the damage. 8k/1k is only
   +.025 above it.
2. **Long-context QA, thinking on: generic = 1.7B (ties), not above it.** QuALITY-think ties everywhere (best 8k/1k
   +.055 [−.005, +.12]). On LongHealth-think every map is below 1.7B (−.04 to −.13; several *). The task maps
   themselves only tie 1.7B here (+.05, n.s.), so "approaching the task map" on long QA cannot be resolved at these n.
3. **Prefix length trades eval against eval: best when the training prefix ≈ the eval's context length.** 8k − 1k:
   ZebraLogic −.14 *, QuALITY +.07 *. Mixtures land between the two: "no evidence of a benefit" (±.06), not "no free
   lunch". This is the only length effect with a CI that excludes 0.
4. **Supervised length 1k vs 4k (FineWeb): no detectable effect** at ±.09 (100 items). Natural-length supervision is
   **untested**: FineWeb has no natural end, and the chat arms are blocked.
5. **Data source is untested.** Only FineWeb ran. The user's hypothesis (generic reasoning / chat data with long or
   natural supervision) has **no result yet**.
6. **On-policy FineWeb does not fix ZebraLogic** (1k: .305 vs .35; 8k: .095 vs .21). The 8k arm is confounded: it
   early-stopped at 85 and 27% of its eval items loop. Its QuALITY-think at 1k / mix (.73) is the highest of any generic
   map and equals the task map (.72), but that is +.065 vs 1.7B **with no CI yet**. Treat it as a tie until verified.
   About 31% of the policy training continuations loop, so a negative result is not clean.
7. **Thinking off: every generic map ≈ the 1013 generic map.** Short QA: +.09 * macro vs 1.7B (identical to old
   generic). Long QA at 500 (point estimates, CI pending): ContractNLI ≈ 8B (+.15–.18 over 1.7B; the old generic map
   does the same), BAMBOO +.11–.13, LongBench v2 +.13–.18, QuALITY +.04–.07, LongHealth −.04 to −.08 (below 1.7B).
   Thinking off, the new recipes add little over the old generic map: LongHealth / LongBench v2 +.06–.10, CI pending.
   Their clear gain over it is ZebraLogic.
8. **Claims with no CI yet:** every on-policy number; every thinking-off 500-item row for the new maps; every map's
   50-item thinking-on ContractNLI / BAMBOO / LongBench v2 numbers except 1k/1k; fit-to-fit noise (the seed replicate is
   blocked). Map-vs-map differences < ~.05 are ties regardless.

## 6. Design-review caveats that still matter (from `tmp/design_review.md`)

- **The prefix-length confound sinks the chat-vs-web contrast.** AM prompts are ≈ 50–180 tokens (multiturn ≈ 900),
  and on ZebraLogic, prefix length alone moves accuracy by .15. amR vs FineWeb 1k/1k is therefore not a data contrast.
  A **FineWeb short-prefix control** (prefix_mix at amR prompt quantiles, or P 128 / 256) must run alongside, and it is
  **not queued**.
- **Natural vs fixed rows:** the code now keeps the SAME rows when `min_response` and the prompt cap match
  (`reasoning_corpus` docstring). The natural4k arm must set context_len = cap + 4096 (12,288 for cap 8,192) and the
  same `min_response`, and report the fraction of docs whose supervision reaches `</think>` + answer (≈ 10% at 1k vs
  55–80% at 4k: the substance of the "longer" hypothesis).
- **R vs C is not only domain:** C prompts are longer and C responses shorter. Use the same prompt cap and report
  histograms. The transcript layout at ≥ 9k is code-heavy: use the `mathcode` 1:1 stratified domain. amC transcript
  is infeasible (≈ 0.4% of rows qualify): dropped.
- **On-policy loops:** 30–32% of the policy training continuations loop, and copy-like supervision (repeat) is
  catastrophic. Sampling is raw text with thinking-off parameters, unlike the thinking-mode eval.
- **Fit-to-fit noise is unmeasured.** GPU fits are not reproducible. docs3x vs 1k (≈ the same training) disagree on 15%
  of items. Assume ±.03–.05 until the seed replicate lands.
- **Training steps are not always matched.** Round-0 fixed-lr arms all ran to the 160 cap, still slowly improving
  (under-trained). lr 1e-3 stopped at 95, docs3x at 190 (so "3× data" ≈ 1.06×), and **on-policy 8k at 85**. Report the
  stop step per arm. Never compare held-out KL across arms.
- **GPU types are mixed:** references on H100, new maps on H200.
- **Long-QA power:** LongHealth has 10 patients (always coarse), QuALITY ±.06 at 200. "Approaching the task map" can
  only be tested on ZebraLogic (gap .44).
- The thinking-off 50-item long-QA screens (3–5 documents) were fixed: they now run at 500 for 1k / 8k / mix,
  except **1k/1k LongBench v2, still at 50**.

## 7. Needs clean re-verification

| # | claim / gap | exact rerun | n |
|---|---|---|---|
| 1 | fit-noise floor behind every "tie" | restart fit `kvlingo_pre1k_sup1k_seed1` (rc-6ecd6c044845) → ZebraLogic, QuALITY-think (+ LongHealth-think) | 200 / 200 / 100 |
| 2 | on-policy contrasts have no CI | analysis only, once /workspace returns: paired cluster CIs for rc-b1ec15be90eb / f31ed0cfc8b7 / 5d29e079d3b4 vs their `next` twins and vs 1.7B | 200 / 200 / 100 |
| 3 | on-policy QuALITY-think .73 (= task map, +.065 vs 1.7B) | `kvlingo_pre1k_sup1k_policy` and `kvlingo_mix3to1_sup1k_policy` + `kvlingo_pre1k_sup1k`, 1.7B, task map on quality_d50q10_think | full 500 (50 docs × 10) |
| 4 | on-policy 8k (ES at 85, 54 loops) | refit `kvlingo_pre8k_sup1k_policy` with seed 1 → ZebraLogic. If it stops early again, report it as a property of the arm | 200 |
| 5 | GPU-type mix | 1.7B / 8B natives + 1013 generic + task KVLingo on H200 → ZebraLogic, QuALITY-think, LongHealth-think | 200 / 200 / 100 |
| 6 | 1k/1k thinking-off LongBench v2 still at 50 | `offj longbench2_28k kvlingo_pre1k_sup1k 500` (caps at 97) | 97 |
| 7 | 8k/1k and mix3to1 give identical HellaSwag / PIQA / ARC (.60 / .80 / .34) | check that the per-item rows under rc-9381ac006ded and rc-abede1666fe0 differ (cache key), then run all three maps + old generic at 200 | 200 |
| 8 | "4k supervision does not help" rests on ±.09 | `kvlingo_pre{1k,4k,8k}_sup4k` + `kvlingo_pre4k_sup1k` → ZebraLogic, QuALITY-think (extend 100 → 200) | 200 |
| 9 | thinking-on ContractNLI-think +.12 / LongBench v2-think +.20 * for 1k/1k (50 items) | `kvlingo_pre1k_sup1k`, old generic, 1.7B on contractnli_d50q10_think, longbench2_28k_think | 200 (or the full eval set) |
| 10 | repeat arm evals failed | z200_rep / q_rep (`kvlingo_pre1k_sup1k_repeat`). Low priority: it is already catastrophic | 200 / 200 |
| 11 | lr 1e-3 missing LongHealth | `evj longhealth_test_think kvlingo_pre1k_sup1k_lr1e3 100`. Low priority | 100 |

## 8. What to try next (prioritized)

| # | arm | knob it isolates | partner |
|---|---|---|---|
| 1 | **amR prompt sup1k** (rc-035ed1efe860; restart) **+ FineWeb short-prefix control** (prefix_mix = amR prompt quantiles, sup1k, same docs / steps) | data (reasoning chat vs web) at matched prefix length | each other; FineWeb 512/1k |
| 2 | **amR prompt natural4k** (same rows and prompt cap as #1, L = cap + 4096) | supervised length: fixed 1k vs natural (through `</think>` + answer). This is the user's "reasoning traces, but longer" | #1 |
| 3 | **amR prompt on-policy natural** (8B samples its own thinking response; TAIL + `<think>` forced) | supervision source (235B vs 8B's own) on generic prompts. This is the generic analogue of the task recipe that matches 8B on ZebraLogic | #2 |
| 4 | amC prompt sup1k / natural4k (same prompt cap as amR) | domain (reasoning vs general chat); the user's "generic chat, but longer" | #1 / #2 |
| 5 | seed replicate (re-verification #1) | fit noise | 1k/1k |
| 6 | mathcode transcript P1k S1k, then P8k S1k | corpus at identical FineWeb geometry; prefix × corpus interaction | FineWeb 1k/1k, 8k/1k |
| 7 | loop-free on-policy FineWeb 1k (resample looping continuations) | on-policy vs copy-like loops | on-policy 1k |
| 8 | DevEval + QMSum for the best generic map + references | generation evals (not yet covered) | 1.7B / 8B / task |

Stop tuning FineWeb lengths (prefix / mix / sup 4k / docs / lr): all ties or opposite per-eval trade-offs. Per arm,
report: rows by category, prompt and supervised token histograms and totals, the fraction reaching `</think>`, the
early-stop / best step, loop fraction, and decontamination drops.

## 9. Blocked / infra notes

- **/workspace (geesefs) stalled at ≈ 06:15 UTC.** Reads hang in D state. All configs, mappers, per-item caches and
  CI tooling (`tools/generic_screen.py`, `analyze_ov.py`) live there. Fits in flight: `fit_s1` (step 115/160) and
  `fit_amR_nat_sup1k` (just started), plus the QMSum task fits. The 1–2 GPU-h per arm estimate stands once the mount is
  back.
- The amR fit log shows an earlier attempt failing with `KeyError: run config rc-035ed1efe860 is not registered` (from
  `kvt.reason.resolve_cfg`, before `kvt learn` had registered it). Check that the eval jobs resolve the config after the
  fit.
- QMSum task KVLingo fit: `SplitObjective.source_layers()` signature bug (code fix needed). The QMSum judge is only
  partly run. DevEval and QMSum are not yet registered in the generic screen.
- The repeat-arm evals are marked failed (z200_rep, q_rep).
- The lr 1e-3 config's slug does not show the lr value (it prints only `lr:constant`). Identify the arm by its rc hash
  (rc-2ae14443d69d).
- Queue: `/root/dcq/ov/jobs.txt` holds 115 lines (89 done, 2 failed, the rest claimed or queued behind the stalled
  fits). Several workers went idle overnight (GPU 0 from 03:11) for lack of queued work.
