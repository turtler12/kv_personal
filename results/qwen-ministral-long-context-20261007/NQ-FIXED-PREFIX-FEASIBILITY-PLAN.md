# NQ fixed-prefix feasibility, before model outcomes

The complete whole-document audit found 79 provisional document clusters at16K
and33 at32K. Seven input errors cannot close the32K gap even under an optimistic
all-recovered bound of40. Preserve that negative result. This is a separately
named derived-input candidate; no NQ model outcomes or final split exist.

Keep the campaign's64 final documents per budget,15 percentage-point native
headroom and mapped quality at least90% of native. Keep NQ's original annotations,
official two-annotator answerability, fixed-decision short-answer scoring, exact
quote/occurrence prompt,256-token reserve,90–100% length bands and40960 source cap.
No padding, answer-directed windows, appended evidence or shifted cutoffs.

For each budget, construct an initial whole-visible-document prefix solely from
the source/target tokenizers, framing and original question. Compute each model's
document-token allowance after its exact fixed prompt and generation reserve.
If the complete document fits both, retain it. Otherwise take the minimum original
character endpoint covered by those allowances in the full-document token offsets,
then choose the last complete visible NQ token ending at or before that endpoint.
Re-encode that text with both tokenizers and the exact protocol. Shorten by one
visible NQ token until both totals fit. Never move the cutoff using gold spans.
Record this conservative deterministic algorithm; do not claim a globally longest
prefix. A resulting total below the90% band remains ineligible.

Retain the full original document, token/byte/character sidecar and annotations as
provenance. Inference and quote-to-original-span conversion may access only the
retained prefix. Keep original coordinate identity; never merge, truncate, reorder
or remove gold spans. Annotation-list order, duplicate spans and overlapping spans
have the pinned official scorer's set semantics; votes count human annotations,
not spans. Record these structures without modifying them.

Only after cutoff construction, report complete/partial/absent retention for every
short span set and its associated visible long support region, original/retained
answer positions, distance from cutoff and YES/NO support separately. Report four
cohorts without selecting among them using model quality:

- Strict support: every original positive extractive annotation retains its entire
  short span set and corresponding visible long region; at least two annotations.
- Strict short: every positive extractive annotation retains its entire short span
  set; at least two annotations. Truncated long support is explicitly a risk.
- Two supported annotations: at least two retain complete short sets and long
  regions; other original alternatives remain in scoring and may be omitted inputs.
- Two short annotations: at least two retain complete short sets; all original
  alternatives remain in scoring. This has the greatest declared support risk.

Strict support is the preferred primary candidate. No model pilot is admitted by
this metadata audit. Before adopting another cohort, record its support limitations
and freeze a reviewed protocol while outcomes remain unseen. Retained answer text
alone is never described as proof of complete supporting evidence.

Group by original full article identity/content and unresolved redirects/near
duplicates, not prefix hashes. Every question, prefix and budget variant from one
cluster stays in one partition. The first200 pilot document clusters are reserved
for development. Prove a concrete disjoint allocation for a24-document development
panel and at least64 untouched final documents per budget; report cross-budget
overlap and allocation feasibility. No split or adequacy claim before review.

Use the already hash-verified seven public NQ validation objects at revision
e8103d566bef4154c2c12b17c6095ec5275840cc. Preserve all7,830 input records/exclusions.
Use a new immutable operator and work directory with original resource caps:
pilot200 records/10min, full2h cumulative,2CPU,8GiB RSS/address-space/disk and2GiB
download. Hash-verified local object reuse is disclosed and avoids repeat download.
Review a pilot before full continuation. Model weights and GPUs are never used.

Primary references: pinned official [span-set equality and answerability](https://github.com/google-research-datasets/natural-questions/blob/fb26a3073b1fe636c97302890a27b491d6530130/eval_utils.py#L160-L189),
[short-answer scoring](https://github.com/google-research-datasets/natural-questions/blob/fb26a3073b1fe636c97302890a27b491d6530130/nq_eval.py#L170-L214),
and [annotation/support definitions](https://github.com/google-research-datasets/natural-questions/blob/fb26a3073b1fe636c97302890a27b491d6530130/README.md#L96-L135).
Training examples have one annotation and cannot silently supplement this unchanged
two-annotator cohort.
