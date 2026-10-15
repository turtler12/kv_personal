# NQ full-document CPU eligibility operator design

Status: preparation/design only. No operator implementation or corpus scan has
run. Owner scope is this directory and NATURAL-BENCHMARK-OPTIONS.md. This design
does not edit natural-data-v001 or allocate GPUs.

2026-10-14 recovery update: a public pinned HF Parquet source is now verified at
the metadata/schema and one-row scorer-compatibility levels. See
[HF-RECOVERY.md](HF-RECOVERY.md) and
[hf-pinned-dev-object-manifest.json](hf-pinned-dev-object-manifest.json). Its seven
dev files total 1,337,126,358 bytes and 7,830 rows; no full file was downloaded.
The original GCS access finding below remains a historical receipt. For the next
audit, use the pinned HF files and reversible schema mapping described in the
recovery report, then apply the same full-document/evidence/disjointness checks.

## Inputs and provenance

Use original NQ v1.0 JSONL.gz records, beginning with the complete public dev
release. Official Google instructions identify the release root:
`gs://natural_questions/v1.0`; Google's ORQA instructions identify the `dev` and
`train` shard globs. The five conventional dev object paths were probed directly,
but their existence, sizes and generations could not be authenticated because
the requests returned 403. The current probe inventory is not a release manifest.
[Official release](https://ai.google.com/research/NaturalQuestions/download),
[Google ORQA instructions](https://github.com/google-research/language/tree/master/language/orqa#getting-the-data)

Before downloading, obtain successful official object metadata: exact URI,
generation/version, bytes, MD5/CRC32C if offered, and retrieval time. Pin every
object, stream its SHA256 during download, and retain gzip files without writing
expanded JSONL copies. Do not use `gsutil cp -R` on the whole release for the dev
audit. Do not infer successful status from a shell return code when HTTP is 403.

Use the campaign's existing tokenizer-only runtime and local pinned assets:

- Qwen/Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`.
- mistralai/Ministral-3-14B-Instruct-2512-BF16 revision
  `62fe147ff09274aafff903249ac86f3e6c827a85`.

Record actual asset hashes, tokenizer classes/normalizers, package versions,
framing adapter hash, source context configuration, and declared decode reserve.
Do not load model weights. Set CUDA visibility empty. The source limit must come
from the pinned configuration; do not replace it with a recalled 32K limit.

## Record processing

1. Stream gzip records with resumable shard/line checkpoints. Preserve the raw
   record hash, NQ example ID, release split, and original annotation payload.
   Detect duplicate example IDs with inconsistent records as an audit error.
2. Validate UTF-8 decoding, NQ token/byte offset bounds, annotation intervals,
   long-answer candidate references, and source document identity. Check every
   annotation; retain all alternative answers and yes/no labels. Null evidence
   is an explicit eligibility reason, not a model failure.
3. Construct the full official simplified representation on a **deep copy**:
   the upstream function modifies annotation dictionaries while removing byte
   offsets. Retain all document tokens, including structural tags, in their
   original order. It replaces spaces inside a token with underscores and joins
   tokens with one ASCII space. Maintain a sidecar mapping every NQ token index
   to its resulting character interval. Never split using arbitrary whitespace.
   [Pinned implementation](https://github.com/google-research-datasets/natural-questions/blob/fb26a3073b1fe636c97302890a27b491d6530130/text_utils.py#L74-L144)
4. Certify that every non-null human long-answer interval and each short-answer
   interval projects completely into the full representation. Store original
   byte/token coordinates, projected character coordinates, and hashes of the
   evidence text. Record any representation normalization explicitly; fail on
   unexplained loss, malformed spans, or index mismatch. No truncation, padding,
   question expansion, or retrieval is performed in this operator.
5. Count the exact full prefix and complete framed input with both tokenizers,
   with truncation disabled. Check campaign query/decode reservations against
   target budgets 16,384 and 32,768 and the pinned source limit. Exercise the
   repaired offset/alignment path on both tokenizers; plain `encode` counts are
   insufficient. Keep original text coordinates through tokenizer normalization.
6. Report total representation length and visible-text-only length separately,
   plus structural-token counts. This exposes cases where markup contributes
   substantially to length without quietly changing the input representation.
   Record evidence positions in both tokenizer coordinate systems.

Full-document retention establishes that the annotated evidence was retained;
it does not establish that either LM can answer the question.

## Length strata and independence

Report actual per-document lengths and fixed descriptive histograms, not only
whether a document fits under a budget. A 3K document fitting under 32K is not
evidence of 32K performance.

Proposed descriptive near-budget stratum: full target prefix consumes at least
95% of its available capacity after the exact query and generation reservation,
and the complete framed input fits. This is a proposed audit stratum, not an
alteration of PLAN.md or an adopted campaign threshold. The leader should bind
the campaign's minimum-long-context definition before examining audit counts;
the operator must not lower it to produce 64 cases. Emit a clearly separate count
for all fitting records, so short records cannot inflate the near-budget count.

Group before assigning any campaign split:

- Canonical Wikipedia article identity: normalize URL encoding/underscores,
  remove fragment and revision tracking from the grouping key, and retain the
  original URL/revision as provenance. Preserve case beyond Wikipedia's first
  character rules. For `index.php?title=...` URLs, recover the article title.
- Exact document-content duplicates: join identical full text hashes even if
  URLs differ. Report title aliases and revisions; do not automatically assume
  arbitrary redirects are distinct or equivalent without evidence.
- Near duplicates: produce a model-free candidate list for review and conservatively
  keep identified duplicate/related-revision clusters within one split. Mark
  unresolved identity cases; don't certify disjointness solely from example IDs.

The eventual split manifest must assign all questions from a document cluster
to one of calibration/train, development, or held-out final. Also check these
clusters against any other corpus documents used for mapper development.
Choose cases deterministically by identity after annotation and length eligibility;
never use native accuracy, no-context accuracy, generated answers, or final
outcomes. Count unique eligible document clusters, not questions or windows.

For each budget, final eligibility requires at least 64 distinct held-out
document clusters after split assignment, with independently adequate development
and calibration pools. The same document cannot appear in development at one
budget and final at another. If counts fall short, the result is insufficient.

## Scoring and later controls: unresolved adoption prerequisite

NQ's official short-answer correctness compares an entire predicted span set
with one human span set, or a yes/no label. Its evaluation also handles answer
presence/confidence thresholds. A string-answer adapter is not automatically
equivalent, especially for repeated strings and multiple spans.
[Pinned scorer](https://github.com/google-research-datasets/natural-questions/blob/fb26a3073b1fe636c97302890a27b491d6530130/nq_eval.py#L170-L214)

The implementation handoff must resolve and freeze a compatible public scoring
contract before any GPU benchmark. Do not optimize a threshold on final labels
or silently use best-threshold final F1 as a prespecified result. This CPU operator
only certifies data and preserves the labels needed by the eventual evaluator.

Once a compatible contract is frozen, preserve native, exact split-native,
mapped, zero, wrong-source, source, and no-context arms. Donors remain deterministic
different documents from the same split and budget, selected using identity and
token fit; verify fit with the original query. Both LMs remain frozen. The existing
15pp native headroom and mapped-at-least-90%-of-native gates remain unchanged.

## Resource envelope and staged execution

Only publisher estimates are available: approximately 1 GB dev, 41 GB original
train, and 4 GB simplified train. Fresh HEAD checks failed; actual sizes and
compression expansion ratios remain unknown.
[Official download page](https://ai.google.com/research/NaturalQuestions/download)

Proposed hard bounds for the first complete dev audit:

- Download cap 2 GiB; total working-directory cap 8 GiB; RSS cap 8 GiB.
- At most two CPU worker processes, with bounded tokenizer threads; zero GPUs.
- First 200 real records: a 10-minute pilot, then estimate remaining wall time
  from measured parsing/tokenization rates. The official toy example cannot
  estimate throughput or eligibility prevalence.
- Full dev scan: initial two-hour wall-clock cap, resumable. Stop with
  `resource_limit_incomplete` if a limit is hit; retain checkpoints and report
  actual coverage. A resource stop is not an ineligibility conclusion.
- Stream records; keep compressed source, a bounded document index, per-record
  audit metadata, and only selected full-text candidates. Do not store all token
  IDs/offsets twice for every question sharing a document; recompute or deduplicate.

These are proposed execution caps, not measured runtime predictions. Network
time alone for a 1 GB release is roughly 10–100 seconds at an assumed 100–10 MB/s,
excluding latency and retries. CPU time must be established by the pilot. If dev
has insufficient documents, a separate recorded decision can expand to a fixed
train-shard inventory. A complete original train scan may require roughly
50 GB of network allowance and 64 GiB of bounded working storage, with streamed
processing; do not start it automatically from this preparation.

## Concrete next artifact

Implement `audit_nq_eligibility.py` as a tokenizer-only, resumable reader and
produce these artifacts in a new attempt subdirectory, with no overwrites:

- `dataset-object-manifest.json`: verified object metadata and content SHA256s.
- `audit-config.json`: all source, tokenizer, framing, eligibility, scoring-status,
  limits and hash-split decisions; copied before processing starts.
- `documents.jsonl`: canonical cluster identity, content hashes and token lengths.
- `evidence-audit.jsonl`: every example's annotation validation and retention proof.
- `case-eligibility.jsonl`: per-budget results and explicit exclusion reasons.
- `dev-full-document-eligibility.json`: scan coverage, distinct counts per budget,
  disjointness findings, length/evidence-position distributions, resources used,
  errors and `ready_for_model_evaluation=false` until scoring/splits are frozen.

Implementation verification must include Unicode byte/character indexing,
canonical-equivalent tokenizer normalization, multiple answer spans, null labels,
tables with space-containing tags, repeated article revisions, duplicate content
under different URLs, an over-budget full document, wrong-source query fit,
partial-shard resume, and an HTTP error mistakenly presenting a small
Content-Length. This design and the upstream copies have not implemented or run
those tests.
