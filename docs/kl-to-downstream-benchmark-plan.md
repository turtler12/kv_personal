# KL-to-downstream benchmark plan

## Decision

Use **GSM8K-Platinum** as the primary external benchmark. Start with a frozen,
random 250-item pilot and promote to the full 1,209-item test set only after the
pipeline is stable. Use a stratified 500-item **MMLU** sample as a cheap secondary
check of one-token decision fidelity. Keep the existing 40-case prompt-memory
suite as a transfer-specific smoke test.

Do not start with SWE-bench or the complete Open LLM Leaderboard:

- SWE-bench measures an agent, tool loop, patch generation, and repository test
  execution. It is expensive and would confound cache fidelity with scaffolding.
- The complete Open LLM Leaderboard spans six heterogeneous suites and is much
  larger than needed to answer the first correlation question.
- MMLU alone is cheap but can hide trajectory damage because its usual score is a
  single multiple-choice decision.
- GSM8K-Platinum has objective answers, multi-token reasoning, 1,209 cleaned test
  items, and no containerized software-engineering harness. It tests whether a
  small KL improvement survives autoregressive free generation.

A useful minimal suite is therefore:

| Stage | Benchmark | Items | Purpose |
|---|---|---:|---|
| Smoke | Existing `kv_transfer_functional_v1` | 40 | Cache-specific recall and instruction sanity |
| Pilot | GSM8K-Platinum | 250 frozen items | Fast estimate of KL versus free-running task success |
| Cheap check | MMLU, subject-stratified | 500 frozen items | One-token answer fidelity |
| Confirmation | GSM8K-Platinum | all 1,209 | Final paired estimate for promising techniques |

## Recall-focused companion: RULER

If the immediate question is specifically whether a cache modification preserves
facts from the prefix, run **NVIDIA RULER before GSM8K**. RULER is synthetic and
therefore less representative of end-task quality, but it is more diagnostic:
context length, number of keys, number of expected values, and query multiplicity
are controllable, while outputs remain short and objectively scored.

The frozen pilot is defined in
[`configs/kv-transfer/ruler-recall-pilot-protocol.json`](../configs/kv-transfer/ruler-recall-pilot-protocol.json).
It pins upstream RULER revision
`c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a` and selects four official tasks:
`niah_single_2`, `niah_multikey_1`, `niah_multivalue`, and `niah_multiquery`.
The pilot runs 50 examples for each task at 4K, 8K, and 16K tokens, for 600
examples per variant. This is a screen, not final evidence; retained cells must
be confirmed with at least 200 examples each.

Keep RULER's official `string_match_all` score for comparability, but do not use
it alone. It measures how many expected strings occur in the output and does not
penalize extra answers. Parse the generated numeric answer atoms and additionally
report exact set match, precision, recall, F1, hallucinated atoms, and missing
atoms. Slice every result by task, context length, and needle position. Pair these
scores with first-token KL and oracle-forced KL32 on the same generated example.

The two tracks answer different questions:

- **RULER:** did the transferred cache retain the requested information without
  inventing extra values?
- **GSM8K-Platinum:** did distributional fidelity survive multi-token reasoning
  and produce a correct downstream answer?

Neither replaces the native, no-context, shuffled-cache, latency, or memory
controls.

## Evidence behind the choice

The Red Hat AI model card for
[`NVIDIA-Nemotron-3-Ultra-550B-A55B-FP8-block`](https://huggingface.co/RedHatAI/NVIDIA-Nemotron-3-Ultra-550B-A55B-FP8-block)
uses exactly the right reporting pattern: compare the optimized model with its
BF16 oracle and report downstream score recovery. Its extended table reports
99.88% recovery on MMLU-CoT, 100.09% on GSM8K-Platinum, 99.67% on IFEval, and
99.04% on MATH-500 in instruct mode. These are useful protocol precedents, not
baselines for this project, because the architecture, prompts, decoding, and
intervention differ.

The repository already contains a warning against treating KL as the answer. In
the 4B ridge-plus-residual run, oracle-forced KL32 improved by 11.1%, but first-
token agreement did not improve and continuation agreement changed from 6.39%
to 6.31%. The small functional suite changed on only five of 40 cases. That is
precisely why the next experiment needs per-item KL and free-running task score
on the same larger held-out set.

The standard `evaluate` stage already scores deterministic HellaSwag and PIQA
samples for the oracle, reinjection, direct, and mapped paths, and preserves
per-item choice NLL, predicted choice, and correctness in its progress artifact.
It computes per-sample next-token KL on separate WikiText chunks, however, so the
current artifacts cannot support a within-item KL-versus-correctness analysis.
The lowest-engineering-cost preliminary check is to record task-boundary KL on
those existing HellaSwag and PIQA prompts. GSM8K-Platinum remains the recommended
external free-generation benchmark because it tests compounding trajectory error
rather than only multiple-choice ranking.

## What KL means here

The implementation computes

\[
D_{KL}(p\|q)=\mathbb{E}_{x\sim p}\left[\log\frac{p(x)}{q(x)}\right],
\]

where `p` is the target-native next-token distribution and `q` is the
transferred-cache distribution. It is measured in **nats**.

Practical interpretation:

- `0` means identical next-token distributions at the evaluated states.
- A KL of `0.1` nats means an average native-distribution-weighted log-probability
  penalty of `0.1`; equivalently, the candidate's geometric probability ratio is
  about `exp(-0.1) = 0.905` on tokens weighted by the native distribution.
- KL is not an accuracy percentage. A small change can flip an argmax when two
  tokens are close, while a larger change in low-probability tokens may not alter
  generation.
- The current oracle-forced KL32 tests the candidate at native trajectory states.
  Free generation visits candidate-induced states, so small local errors can
  compound. KL32 is a fidelity diagnostic, not a downstream-quality substitute.
- Because the direction is `native || candidate`, it heavily penalizes the
  candidate for underweighting tokens the native model considers likely. It does
  not symmetrically penalize all candidate-only probability mass.

Always report KL with top-1 agreement and task score. For MMLU also report the
correct-choice margin change. For GSM8K report gold-answer accuracy and, if
available, gold-continuation NLL in addition to KL32.

## Prompt boundary

Build one canonical token sequence per item and use identical token IDs in every
arm. For sibling checkpoints with a shared tokenizer:

- GSM8K prefix: frozen few-shot demonstrations plus the full test question.
- GSM8K probe: only the answer cue, such as `\nAnswer:`.
- MMLU prefix: frozen demonstrations plus the question and choices.
- MMLU probe: only the final `\nAnswer:` cue.

This makes the benchmark content reside in the transferred cache. Include these
arms for every item:

1. `target_native`: target prefills the prefix.
2. One arm for every transfer technique/configuration.
3. `direct`: unmodified source cache.
4. `no_context`: target receives only the probe.
5. Recommended: shuffled-cache negative control.

Use greedy decoding for the correlation experiment, a common output cap, exact
answer extraction, and the same token hashes, dtype, model revisions, seeds, and
stop rules across arms. Record truncation separately from wrong answers. Choose
the output cap from the native pilot and require at least 95% native completion;
otherwise a Thinking checkpoint's verbosity will be mistaken for task failure.

## Paired measurements

For each held-out item `j` and technique `t`, save one row containing:

- `kl32_native_to_candidate`
- first-token KL and top-1 agreement
- continuation-token agreement
- native and candidate task scores
- native-correct indicator
- context length, generated length, truncation, technique ID, and item ID

Compute downstream performance both absolutely and relative to native:

\[
\text{recovery}_t = \frac{\text{score}_t}{\text{score}_{native}}.
\]

This matches the recovery convention in the Red Hat AI Nemotron FP8 model card,
but also report the paired absolute difference
`score_t - score_native`. Ratios can be misleading when the native denominator is
small.

Freeze benchmark items before choosing a technique. Do not reuse the validation
prompts that selected rank, checkpoint, scale, lambda, or early stopping.

## Correlation analysis

Do not correlate a handful of aggregate technique means and call the result
conclusive. Prompt difficulty and repeated measurements make ordinary pooled
Pearson correlation misleading.

Use both levels:

1. **Technique level:** Spearman correlation between mean held-out KL32 and native-
   relative score recovery. Report a prompt-cluster bootstrap 95% interval. Treat
   this as descriptive unless there are at least roughly 8 to 10 independently
   chosen techniques/configurations.
2. **Item level:** fit a mixed-effects logistic model for exact-answer success,
   using `log(KL32 + epsilon)` as the predictor and random intercepts for item and
   technique. Report the odds-ratio change per doubling of KL. A conditional or
   cluster-robust logistic model is an acceptable fallback.
3. **Paired effect:** for every technique, bootstrap items to estimate the 95%
   interval for both mean KL change and accuracy change versus the same baseline.
4. **Failure prediction:** report AUROC/AUPRC for KL32 predicting disagreement with
   a native-correct answer. This answers the operational question, "does KL tell
   us when transfer will fail?"

Primary analysis should include all items. Also report the native-correct subset,
because preservation cannot be assessed cleanly when the oracle itself is wrong.
Do not select a KL threshold on the test set. If a deployment gate is needed,
select it on the pilot and confirm it once on the full held-out set.

## Recommended first run

1. Freeze 250 GSM8K-Platinum items with a recorded dataset revision and item IDs.
2. Run native, no-context, direct, and every existing technique with greedy
   decoding. Start with a 512-token cap, then raise it or adopt a validated
   short-answer protocol if native truncation exceeds 5%.
3. Compute first-token KL and oracle-forced KL32 on the same items before free
   generation.
4. Plot each item and technique as `KL32` versus correctness, plus technique means
   with paired bootstrap intervals.
5. If KL has a stable monotonic relationship and at least one technique changes
   accuracy, confirm on all 1,209 items. If all methods saturate, move to a harder
   math subset rather than immediately adopting SWE-bench.

The key decision criterion is not "lowest KL wins." It is whether lower held-out
KL reliably predicts higher native-relative task retention under free generation.
