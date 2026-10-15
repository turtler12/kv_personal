# Natural document benchmark options

Research checked 2026-10-14 UTC. This report contains no model outcomes or new
benchmark selection. The existing natural-data-v001 inputs and final remain
unchanged. Corpus counts below are published counts, not measured campaign
eligibility counts.

## Current conclusion

Natural Questions (NQ) and DocFinQA warrant model-free eligibility audits. Neither
currently has verified eligibility for 64 distinct held-out documents at each
16K/32K budget. NQ offers the most direct human evidence offsets; DocFinQA offers
the strongest documented supply of very long documents. Native headroom is
unknown for both, and the fixed 15 percentage-point development gate remains.

The preparation files are in [nq-eligibility-v001](nq-eligibility-v001/OPERATOR-DESIGN.md).
The initial preparation used no corpus body. A subsequent bounded
[HF recovery check](nq-eligibility-v001/HF-RECOVERY.md) verified a public pinned
7,830-row dev snapshot, seven Parquet footers and one complete sample row against
the unchanged official scorer. No full corpus file, model weights, GPU allocation,
or model evaluation was used. Eligible distinct-document counts remain unknown.

## Option 1: Natural Questions v1.0

NQ contains real search questions paired with complete Wikipedia pages. The
official public release has approximately 307K training examples and 7,830
development examples; those are question counts, not independent document
counts. The 7,842-example official test set is sequestered.
[Official paper overview](https://research.google/pubs/natural-questions-a-benchmark-for-question-answering-research/)

Annotations provide supporting long-answer regions and short-answer spans in
original UTF-8 byte and NQ-token coordinates. A long answer is intended to
contain the information needed to answer the question. This makes it possible
to certify retention of the human evidence, including complete lists and tables,
instead of assuming that an answer string surviving truncation is sufficient.
[Pinned official format documentation](https://github.com/google-research-datasets/natural-questions/blob/fb26a3073b1fe636c97302890a27b491d6530130/README.md#L91-L158)

Unknown: distinct page counts in the actual Qwen/Ministral length bands, source
token fit, exact evidence projection after the declared representation, and
document disjointness across campaign splits. Factual pretraining knowledge may
also reduce native-versus-no-context headroom; that must be measured on a frozen
development set, without selecting individual cases by model correctness.

**Scoring compatibility is an adoption prerequisite.** Original NQ scores exact
answer span sets, or yes/no answers, with dataset-level precision/recall/F1. It
does not use ordinary generated-string EM or token-overlap F1. A campaign adapter
must preserve the public scoring contract, or explicitly resolve a different
published task contract before any model outcomes. This report does not authorize
silently substituting string EM. The fixed 64-document, 90%-of-native, headroom,
and control requirements remain unchanged.
[Pinned official short-answer scorer](https://github.com/google-research-datasets/natural-questions/blob/fb26a3073b1fe636c97302890a27b491d6530130/nq_eval.py#L170-L214)

### Availability finding

The publisher documents `gs://natural_questions/v1.0`, with approximately 41 GB
of training data and 1 GB of development data. It also advertises a roughly 4 GB
simplified training release. These are publisher size estimates, not fresh
measurements.
[Official download page](https://ai.google.com/research/NaturalQuestions/download)

At 03:26 UTC on 2026-10-14, direct HEAD requests to five dev-shard paths, the
first train-shard path, and two simplified/combined paths returned HTTP 403.
The JSON bucket listing failed with HTTP 401. Consequently, exact object sizes,
generations, and checksums are **not verified**. An error response's
Content-Length is not a corpus size. See
[saved HEAD receipts](nq-eligibility-v001/official-object-heads.json).
These observations do not establish permanent unavailability or explain the
access policy. Do not substitute an unverified mirror silently.

Seven small upstream reference files were successfully obtained at commit
`fb26a3073b1fe636c97302890a27b491d6530130`; their checksums are in the
[reference manifest](nq-eligibility-v001/upstream-reference-manifest.json).
The illustrative toy example is documentation, not a verified real-data fixture.

## Option 2: DocFinQA

The authors report 7,437 questions from 801 unique SEC filings, with mean context
length 123,453 words. Reported question splits are 5,735 train, 780 development,
and 922 test. A large document pool exists, but independent eligible documents
per campaign split and token budget remain unmeasured.
[Official paper, Table 1 and section 3](https://aclanthology.org/2024.acl-short.42.pdf)

The public release exposes Context, Question, Program, and Answer fields rather
than evidence offsets. Original FinQA provides report-based IDs, gold supporting
facts, reasoning programs, and gold execution results. A verified join to those
facts and their positions in the complete report would therefore be necessary.
[Official DocFinQA release](https://huggingface.co/datasets/kensho/DocFinQA),
[FinQA data documentation](https://github.com/czyssrs/FinQA#dataset)

Typical reports exceed the campaign budgets. A continuous, evidence-preserving
excerpt variant would be a declared derived benchmark, not a reproduction of
full-document DocFinQA. Preserve all supporting numbers, labels, units, table
headers, and text. The authors' approximate evidence alignment should not be
treated as an exact retention certificate.
[Official paper, Chunking and Alignment](https://aclanthology.org/2024.acl-short.42.pdf)

Scoring must preserve the selected public task's numerical/program-execution
contract. Any percentage conversion or rounding convention must be fixed before
outcomes. A short numeric-answer variant cannot be labeled unchanged FinQA
program execution scoring.
[Official FinQA evaluation description](https://github.com/czyssrs/FinQA#evaluation-scripts)

## Why the other inspected options are not immediate substitutes

NarrativeQA provides full-story links, document splits and approximate word
counts, with two human answers per question. Its released QA schema does not
provide supporting evidence spans. It may support a full-document eligibility
audit, but safe 16K/32K excerpts cannot be certified from its metadata alone.
[Official NarrativeQA release](https://github.com/google-deepmind/narrativeqa)

NovelQA includes manual evidence according to its paper, but its current official
dataset access requires acceptance of repository conditions. It was not fetched
or adopted in this preparation.
[Official paper](https://openreview.net/pdf?id=uMEsKEiB7J),
[Official dataset access page](https://huggingface.co/datasets/NovelQA/NovelQA/tree/main)

## Handoff

Implement the bounded NQ metadata/evidence operator described in
[OPERATOR-DESIGN.md](nq-eligibility-v001/OPERATOR-DESIGN.md), then run a complete
dev-release CPU audit only after official object access, immutable data identity,
and resource checks succeed. The first result should be
`nq-eligibility-v001/dev-full-document-eligibility.json`, accompanied by per-record
evidence and exclusion records. It must report measured eligible document counts
and whether the release scan was complete. No successful counts are asserted now.

Freeze the scoring adapter and a document-disjoint development contract before
any new model outcomes. If the corpus has insufficient long eligible documents
or fails headroom, preserve that result and continue development without changing
the gates or inspecting prior final outcomes.
