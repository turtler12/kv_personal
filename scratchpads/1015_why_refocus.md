# 1015 why: refocused plan for the next pod (read-only synthesis, nothing run)

Inputs: `reports/1015_why_long_output.md` (§ refs below), `instructions/1015_why_resume.md`,
`scratchpads/1015_why_round2_review.md`, `scratchpads/1015_long_output_robustness_plan.md`, `1015_brainstorm_{A,B,C}`.

## 1. The question, what is established, what is open
**Why** does 8B decoding from a linearly mapped 1.7B cache stay close to 8B per token yet fail on long outputs with
generic maps, and **which part of training** (stage-1 reconstruction vs stage-2 supervision, and with what data) fixes it
per context type? Central hypothesis (user): *ZebraLogic only needs the context read correctly; code also needs supervision.*

Established (ZebraLogic unless noted; TF = teacher-forced on 8B's responses, 50 items):
- **Failure = exposure amplification, not cache accumulation.** Generic own-trajectory ÷ TF KL 2.2–2.7 at 1–2k tokens
  (task 1.04); re-anchoring to the native cache rescues ~100% at token ~32, 35% [22, 49] at 1,024 (§C1).
- **Not recall, not query mismatch** (§C2–C3); keys hurt more than values (K .071 vs V .040, §C4); no stop-signal
  problem, reflection markers not discriminative; context attention ÷ native .80–.94 (decays for reasoning-chat) (§7.2).
- **Linear family suffices on ZebraLogic:** in-sample oracle .785 = 8B .79 = task .79 (§C5).
- **ZebraLogic is a stage-1 story:** generic ridge base F 1.05 (no context at all), task ridge base F .099; stage 1 =
  95% of the task map's TF-KL gain. Label-free task base alone scores **.605** [.535, .670] (1.7B .595, generic .395,
  task .79): 95% of the KL gain buys only 53% of the accuracy gap, so the residual KL (.027 vs .012) still costs .185.
- **DevEval is a stage-2 story:** task base R² .67/.51 (generic .40/.18) yet F .89 = generic base .89; stage 1 share 0,
  stage 2 (trace distillation on 8B's responses) .244 → .042. Generic distillation alone already gets .092 (F .34).
  Stage 2 cuts copy-token KL 12× (1.34 → .11) vs 6× overall. Exposure ratio on DevEval is ~1.3–1.6 for generic AND
  task maps, i.e. on code the generic-vs-task gap is per-token, not compounding. pass@1: generic .224, 1.7B .274,
  task .306, 8B .380.

Open: why an in-domain ridge base is useless on code but sufficient on puzzles; what stage 2 learns that ridge cannot;
whether that needs task prompts / 8B answers or only in-domain data + a learned objective; whether compounding vanishes
once the read is good enough.

## 2. Open WHY questions, ranked by explanatory weight
**(a) Code-special or a steep R² → F threshold?** Both bases are useless below R² ≈ .7 (ZebraLogic generic .57/.39,
DevEval task .67/.51, all F ≈ .9–1.05); only the .90/.92 base works. The user's hypothesis and "ridge needs R² ≳ .9
everywhere; code's ridge just doesn't get there" predict different things. Decide this first: it fixes how (b)–(c) read.
**(b) What does stage 2 change in the cache?** K vs V, which layers, which context tokens: is fidelity reallocated to
the tokens/heads the response queries read (identifiers), at the expense of uniform R²?
**(c) Does code's stage-2 gain need task supervision?** Rungs: in-domain raw continuation (no prompts, no answers) →
8B answers to generic instructions on code (self-study) → 8B answers to the task instruction (the task map).
**(d) Does compounding disappear once the read is good?** A threshold in F, or a smooth decline?

## 3. Cheapest decisive experiments (one knob each; F = share of context info lost; gain share = (F_base − F_arm) /
(F_base − F_task))
**(a1) DevEval in-sample oracle** `rc-a196c7ba002c` (task data `deveval_evalctx` built, never fit). Knob: ridge fit on
the eval contexts themselves. Readouts: K/V R² of its stage-1 base (`kvrecon`), TF F (`tf --bases` + `tf2 --extra
oracle`), n = 100 DevEval items (≥ 10 repos; the 32/9-repo set is too wide). R² ≥ .85 with F ≤ .3 → threshold, not code.
R² ≥ .85 with F ≥ .7 → ridge's uniform MSE misses what code needs. The full oracle also gives DevEval's linear-family
ceiling (open since §C5).
**(a2) Matched-R² control on ZebraLogic, zero training:** W_α = α·W_task-base + (1−α)·W_generic-base, built offline on
CPU (check the two bases share layer choice and shapes first). Pick α so that R² ≈ .67/.51, plus α = 1; TF F on 50
puzzles. F ≥ .7 → the R²→F cliff is domain-general. F ≤ .4 → code is special at equal R². Declare that the interpolated
error is generic-shaped.
**(a0, CPU, free)** Bin the existing DevEval `tf_base` per-item F by context length (ZebraLogic contexts are ~300
tokens, DevEval 1k–28k). If F rises with length, length is the confound, not "code".
**(b1) DevEval hybrids, zero training**, 100 items, TF: {task base, task map} × K/V (KbVm, KmVb), plus task-map
weights only in layer thirds {0–11, 12–23, 24–35}. Readouts: KL share recovered per cell. Also the
**attention-weighted** K/V error (weights = native 8B response-query attention on the context; `compare_attn` /
`logit_error`) vs uniform R², and F on copy vs other tokens. Prediction under "stage 2 reallocates": task map worse in
uniform R² but better in attention-weighted error, mostly in K and on identifier tokens. If it holds, an attention-
weighted ridge (weights from 8B's own attention on unlabeled in-domain docs: label-free) is the next training test.
**(b0, CPU, free)** Per-layer Frobenius norm of the DevEval stage-2 adapter delta, K vs V.
**(c1) Stage-2 data ladder on the DevEval task base** (one knob = stage-2 data; same rank / steps / lr / stopping as
`rc-90962817986b`): S1 = KVLingo corpus continuation on `task:deveval` docs (`learned_corpus` already returns the base
corpus; confirm a natural-length task corpus works in `kvt/distill.py` with a 2-example smoke) and M3(b) = the rc-3ba4
generic chat stage 2. TF F, 100 items; pass@1 on 500 only for an arm with gain share ≥ .5. S1 gain share ≥ .75 → code
needs a learned objective on in-domain text, not labels. S1 ≈ 0 and M3(b) ≈ generic .34 → needs response-level
supervision; next is S2 (8B answers to generic instructions on the same contexts; new data builder, rule 7).
**(d1) Compounding at a good read, zero training:** `readout` on the existing 200 M3(a) ZebraLogic trajectories (task
base, F .099): late (1–2k) own ÷ TF ratio, sampler hazard, out-of-budget / loop counts. Plot the late ratio against TF
F for generic base, old, FineWeb-1k, reasoning chat, task base, task map. Ratio ≤ 1.3 → compounding is a symptom of a
poor read and has a threshold between F .22 and .10. Ratio ≥ 1.8 → it persists even at F .1, and on-policy training is
justified.
**Demoted.** M1/C run only if (d1) gives ≥ 1.8, and then initialised from the task base, not rc-3ba4 (on a read with
F ≈ .2–1.0, on-policy cannot add missing information). Temperature 0.3 and `key_renorm` (causal test of the attention
decay) fill idle GPU time only. `m3a_deveval` pass@1 is predicted to tie (TF says so) and is skipped. `m3a_qmsum`
(long non-code context) is kept as the cheap length-vs-code check if (a0) is ambiguous.

## 4. First ~6–8 GPU-h on the new pod (after the restore in `instructions/1015_why_resume.md`)
0. CPU, during setup: (a0), (b0). Rewrite `queue2.txt` in the order below.
1. (d1) M3(a) readout, ~1 h, no fit.
2. (a1) DevEval oracle fit, ~1–1.5 h; then kvrecon + TF on 100 items, ~0.5 h. In parallel on GPU 2: (a2), ~0.5 h.
3. (b1) DevEval hybrids + attention-weighted error, ~1 h.
4. (c1) S1 fit and M3(b) fit (~1 h each) + TF, ~0.5 h.
5. Fill: temperature 0.3 resume, `key_renorm`, then M1/C only if step 1 says so.

What the report section concludes:
- **Threshold outcome** (a1 F ≤ .3, a2 F ≥ .7): one mechanism everywhere. The decoder needs reconstruction above a
  steep fidelity cliff; code's in-domain ridge sits below it. Stage 2 is a way to spend limited fidelity where the
  queries read, not "code needs labels". Training: an in-domain base plus fidelity targeted at read tokens.
- **Code-special outcome** (a1 F ≥ .7 at high R², or a2 F ≤ .4): the user's hypothesis holds. Code needs supervision
  that ridge cannot provide, and (b1) names it (keys? identifier tokens? which layers). (c1) then says whether that
  supervision can be label-free (S1 / S2) or needs task prompts and 8B answers.
- **(d1):** ratio ≤ 1.3 means long-output failure is caused by the read, so fix the read and skip on-policy; ≥ 1.8
  means two separate fixes, a good read plus on-policy training.
- **Recipe line for every outcome:** stage-1 in-domain base (label-free) by default; stage-2 data chosen by the
  cheapest (c1) rung that reaches a gain share ≥ .75; small or n.s. differences are ties.
