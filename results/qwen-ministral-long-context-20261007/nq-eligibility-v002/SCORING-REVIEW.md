# NQ scoring review before model outcomes

Primary references are the pinned official scorer in the local reference bundle
at commitfb26a3073b1fe636c97302890a27b491d6530130. Research review by
natural_benchmark_options completed2026-10-14; no model outcomes were accessed.

Use exact quote plus occurrence JSON for the current whole-visible-token text
representation. The provisional exact prompt is frozen in audit_full_documents.py.
Raw offset prediction would add a long counting task and can inflate native versus
no-context headroom simply because no-context cannot see document coordinates.

Before model inference, implement a deterministic adapter taking only the original
displayed document, token-to-character sidecar and raw model output. It must never
receive gold annotations. Enumerate exact token-boundary-aligned quote matches,
including overlapping matches, ordered from left to right; choose only the model's
zero-based occurrence. Map first/last visible token endpoints to the original
half-open NQ token span. Use byte coordinates-1 rather than confusing displayed
character offsets with original HTML byte offsets. No case folding, Unicode
normalization, fuzzy repair, gold-based occurrence selection or missing-span repair.
Emit one complete span set, sorted/deduplicated only for exact duplicate entries.

Invalid schema/JSON, unmatched quotes, invalid occurrence, output truncation and
incomplete span sets remain explicit failed/abstaining predictions in the denominator.
YES/NO and nonempty span sets cannot coexist. Host inserts original example IDs;
the model does not regenerate large integers. Every arm uses the same adapter and
original target document, including wrong-source and no-context. This document-
assisted postprocessing is not receiver context prefill, but must be disclosed and
included in end-to-end latency. Its occurrence ambiguity is a remaining baseline
confound to report, not a reason to filter failures.

Use the official short-answer exact span-set predicate with its two-annotator
answerability rule. On the prespecified cohort with at least two certified extractive
annotations, fixed-decision official recall equals exact-correct cases divided by
all cases. Declare that as the primary natural quality/headroom metric before any
native pilot; also report official precision/F1 and explicit abstention rates.
Provide constant numeric confidence1.0 and null long answers, and report short
answers only. Never choose the stock scorer's best confidence threshold using final
labels. Future final must contain at least64 fresh document-disjoint cases perbudget,
plus separate development documents;64 provisional eligible clusters is necessary
but is not by itself sufficient to establish final+development availability.

Before any pilot: freeze and test parser/projection on repeated text, multispans,
HTML gaps, Unicode and invalid outputs; review canonical/near-duplicate grouping;
recompute source/target framed lengths if the exact prompt changes; keep256answer
reserve. The cohort is a restricted whole-document NQ variant, not a claim about
performance on the complete published benchmark. Corpus eligibility, scoring
contract readiness, native headroom and mapped task quality are separate gates.

References:
- https://github.com/google-research-datasets/natural-questions/blob/fb26a3073b1fe636c97302890a27b491d6530130/nq_eval.py
- https://github.com/google-research-datasets/natural-questions/blob/fb26a3073b1fe636c97302890a27b491d6530130/eval_utils.py
