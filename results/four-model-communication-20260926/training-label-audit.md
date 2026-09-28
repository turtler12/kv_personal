# Training label audit

Scope: CPU-only string and real Phi tokenizer audit. No model weights or GPU execution.

## Result

- Audited **9,504** visit views across all **512** exact cases, including visits `1..record_count` for lookup, prose, relation, and comparison.
- Found **0 question/gold, prefix, token-boundary, causal-offset, or teacher/mapped suffix mismatches**.
- Every lookup/prose/relation view selected the expected structured record, preserved the original document and rendered prefix, and used the matching value as gold.
- Every comparison gold matched the highest-scoring one of exactly eight candidate records. Comparison visits intentionally repeat the original global question.
- The mapped computation remains differentiable: adapter output feeds receiver CE/KL and cache MSE before `loss.backward`; only teacher logits and native target content are detached/frozen.

## Active-run trace snapshot

A point-in-time audit of **3,456** completed training rows through step **3,456** reconstructed each case visit in execution order. All logged `training_query_key` values and immutable case digests matched the view that `training_query(case, visit)` should have produced (**0 mismatches**). The log is still being appended, so its byte count and SHA-256 are recorded in the JSON as snapshot provenance.

## Material coverage finding

The configured 6,144 steps over 1,536 cases are exactly four complete visits per case. Lookup/prose/relation cases collectively contain **7,128** possible record-specific fact views, but the schedule can expose at most **1,536 (21.5%)** distinct views. Cases with 8/16/32 records see only 4/4/4 distinct facts. Thus `training_query` is label-correct, but the run cannot fulfill its stated “cycle through every stored fact” intent.

Comparison is separately exempted in code and repeats one global highest-candidate question for every visit; this is an augmentation asymmetry rather than a mislabeled example.

## Teacher pairing

For every audited view, the real pinned Phi tokenizer satisfied exact prefix/suffix concatenation and exact answer-boundary tokenization. Training supplies `suffix_ids + answer_ids[:-1]` to both native teacher (after the native prefix) and mapped receiver (after the translated cache), retains `len(answer_ids)` trailing logits, and supervises `answer_ids` including the configured EOS. The retained first logit is the final prompt position, so no off-by-one mismatch was found.

Full machine-readable evidence: `training-label-audit.json`.
