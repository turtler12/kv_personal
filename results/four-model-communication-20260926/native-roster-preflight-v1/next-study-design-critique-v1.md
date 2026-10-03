# Next-study design critique after the negative native roster screen

## Evidence and decision boundary

The completed native screen is a valid negative result, not a gate to weaken. Its frozen replay contains 512/512 rows and no qualifying recipient: Granite 108/128, Phi 106/128, Qwen 103/128 and OLMo2 90/128. The dominant deficit is comparison-category exact answer plus primary EOS. The governing evidence is `main-comparison-v2.json` (SHA-256 `107cb31f95201ce0ce8776aa98afa9656ea55c2d69b0c9c12e7aaeddaf59e66e`) and `main-independent-acceptance-v2.json` (SHA-256 `baa5f3e7e7bacd3d13d02b8f6dca9a1155bd1f65c4332b4b59be0c3b02439cc9`).

The next study should not relabel these failures, lower the native gates, reuse the retired internal split, or claim that a model which failed the screen is now a qualified recipient. The existing 48-route qualification plan remains unchanged and blocked until a later, independently valid route reaches it.

## Recommendation

Run the two alternatives sequentially, with an explicit stop between them:

1. **A — fresh native prompt/probe diagnosis.** Determine whether the comparison deficit is caused by an avoidable prompt, answer-boundary or task-definition ambiguity. This is a diagnosis of the failed screen, not a replacement score.
2. **B — fresh native-relative transfer diagnostic.** If the prompt family is sufficiently unambiguous, evaluate whether source-cache transfer can reproduce each recipient's own full-context behavior using conditional NLL or logit distillation and source-sensitive controls. This is mechanism development, not route qualification.

Alternative B is the more appropriate measure of “preserve each recipient's native quality,” because its teacher is the same frozen recipient with the complete target-native context. It should start only after A either identifies and prospectively freezes a defensible prompt repair or demonstrates that the original task is unambiguous but beyond the recipients' exact-answer competence.

## A — fresh native prompt/probe diagnosis

Use a new seed and new semantic identities disjoint from all prior train, development, internal-validation and heldout identities. Keep the old 64 pairs and all old outcomes immutable. Build a small, balanced diagnosis corpus with separate task families:

- direct factual lookup with a single explicit requested field;
- relation retrieval expressed in natural prose;
- numeric comparison with all operands, tie behavior and requested output form stated explicitly;
- a non-numeric comparison control using the same response grammar.

For each family, freeze two or three prompt formulations before inference. The formulations may clarify the operation or answer format, but may not reveal the answer, change the underlying facts, sort previously unsorted inputs, or add chain-of-thought requirements. Use each model's native chat template and actual EOS behavior. Prefer answer vocabularies that are stable under each tokenizer, while retaining natural text rather than synthetic token IDs.

Use a fresh **calibration split** only to choose a prompt family. Freeze that choice and evaluate it once on a separate fresh **one-use diagnosis split**. Do not choose or drop individual cases from native outcomes. Report every formulation and every case, including failures. A prompt repair is credible only if it improves the same task family across the independently evaluated split without degrading the already strong lookup, prose and relation families. It does not rewrite the old screen or qualify a recipient.

Interpretation:

- If a prospectively frozen clarification improves comparison performance across models and the one-use split, the old screen remains negative under its original prompt, while the repaired prompt becomes a candidate for a new development protocol.
- If performance remains low, treat comparison as a recipient competence limit. Do not use exact comparison answers as the sole transfer target.
- If formulations give materially different answers because the task itself is underspecified, classify the original comparison task as unsuitable for mechanism evaluation. Preserve the old result and replace the task only in a new versioned study.

## B — fresh native-relative conditional-NLL/logit-distillation diagnostic

### Target behavior

For each recipient and each fresh factual case, compute a frozen **full-context native teacher** from that same recipient. The teacher consumes the complete natural-language context and target suffix without transferred caches. The mapped endpoint consumes the source representation plus the same target suffix. Compare answer-span distributions rather than requiring every recipient to produce the externally correct answer.

Primary transfer quantities should be token-normalized and computed on the exact answer-plus-primary-EOS span:

- KL divergence from mapped endpoint logits to the full-context native teacher logits;
- mapped answer-span NLL under the teacher's token sequence;
- paired improvement over an untrained/frozen mapper, physical source-zero and wrong-source controls.

Gold exact answer plus EOS remains a descriptive secondary measure. A model can faithfully preserve a wrong native distribution; that is mechanism evidence, not quality. Conversely, a mapped endpoint must not be credited merely for matching a gold answer when it diverges from the recipient's native teacher.

### Fresh data and isolation

Use new training and development identities and a new seed. Exclude all facts and original/counterfactual variants from prior experiments, including the retired native-roster internal split. Use natural-language factual retrieval where original and counterfactual source contexts change the queried answer while target syntax, query identity and geometry remain matched. Keep training, calibration and one-use evaluation identities disjoint.

Do not use the completed native-roster rows for training, prompt selection, threshold tuning or case filtering. They may motivate the task family only.

### Required arms

Evaluate the same frozen cases and suffixes under:

1. recipient full-context native teacher;
2. recipient native/no-transfer baseline;
3. mapped correct source;
4. mapped wrong source with matched geometry and a different answer;
5. mapped physical source-zero before the mapper;
6. frozen untrained-mapper control.

Record actual source and target token IDs, target-only decode journals, cache geometry, recipient parameter manifests, source-only hooks and physical-zero evidence. All arms must use the same frozen recipient checkpoint and suffix definition. The mapped arm must never see the target answer through its source input construction.

### Avoiding an uninformative “all models wrong” result

The primary teacher is the recipient's own full-context distribution, so transfer fidelity remains measurable even when exact gold accuracy is low. Still, a source-sensitive diagnostic is uninformative if the full-context teacher barely changes between original and counterfactual facts.

Freeze the following rule before evaluation:

- choose the **prompt family**, never individual evaluation cases, on a separate calibration corpus;
- require a minimum aggregate separation between original and counterfactual full-context teacher distributions on that calibration corpus;
- evaluate and report every one-use case without filtering;
- require the same teacher-separation floor on the complete one-use cohort as an interpretability gate. Failure means “uninformative teacher,” not “transfer failure” or permission to remove cases.

Report full-cohort continuous metrics even when exact answers are wrong. Any optional “native-answerable” stratum must be secondary, defined prospectively, and accompanied by the full-cohort result; it cannot be the sole advancement evidence.

### Native-quality preservation gate

Measure preservation on a separate fresh native/no-transfer cohort that is not used for mapper optimization or prompt selection. Compare each endpoint directly with its frozen parent recipient using paired rows. Require, per recipient and category:

- no material regression in native exact answer plus EOS under a predeclared paired tolerance;
- no material increase in token-normalized native answer NLL;
- finite logits and unchanged frozen base-recipient parameters;
- no degradation hidden by averaging a failed category with strong lookup/prose rows.

Thresholds must be frozen from design or calibration evidence before the one-use evaluation. They should be stated as paired native-relative tolerances, not chosen after seeing endpoint outcomes. Native preservation is necessary but not sufficient: an unchanged endpoint that ignores the source should fail the source-sensitivity gates.

### Source-sensitivity gates

Require all of the following prospectively:

- correct-source mapped KL/NLL is better than both wrong-source and physical-zero controls on the complete cohort and within every task category;
- original-to-counterfactual source swaps move endpoint logits toward the corresponding full-context teacher in the correct direction;
- wrong-source outputs preferentially follow the wrong factual assignment, demonstrating content sensitivity rather than generic activation;
- physical source-zero removes the mapped benefit;
- the frozen untrained mapper does not explain the improvement;
- effects are not driven solely by cases where the teacher distributions are nearly identical.

Use paired differences and uncertainty intervals descriptively. Advancement should require minimum effect sizes as well as sign consistency; statistical significance alone is insufficient.

## Preventing quality wash

Do not combine the following into one score:

- native behavior preservation;
- fidelity to the recipient-native teacher;
- external gold correctness;
- source sensitivity;
- route qualification.

They answer different questions. A valid development result must pass native preservation, teacher fidelity and source sensitivity separately. Gold correctness remains visible, and any decline blocks advancement even if teacher KL improves. No weighted aggregate may let strong lookup rows erase failed comparison or relation categories.

Do not choose the best model, prompt, checkpoint or subset using the one-use cohort. Freeze recipient order, checkpoint selection, prompt family and thresholds before that cohort. Preserve all failed arms and all cases.

## Decision outcomes

- **A finds ambiguity:** freeze a new prompt/data version, then run B on wholly fresh identities. The old negative screen remains unchanged.
- **A finds a competence limit, B passes native-relative gates:** conclude only that the transfer mechanism preserves and uses recipient-native behavior on fresh development data. This permits planning an independent heldout study, not bridge training or route qualification.
- **B preserves native behavior but fails source sensitivity:** classify it as an identity/no-op solution.
- **B is source-sensitive but regresses native quality:** reject it; source use does not excuse recipient degradation.
- **Teacher separation fails:** classify the corpus as uninformative and stop. Do not filter cases after outcomes.
- **All gates pass:** proceed to a separately frozen fresh heldout evaluation. The existing 48-route qualification plan and its thresholds remain intact.

## Scope

This document is scientific design advice only. It authorizes no data generation, model staging, training, GPU execution, route promotion or quality claim.
