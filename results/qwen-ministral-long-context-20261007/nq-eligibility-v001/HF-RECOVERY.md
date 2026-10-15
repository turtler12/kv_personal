# Natural Questions public mirror recovery

Checked 2026-10-14 UTC. Scope: public metadata, seven small Parquet footer ranges,
one predetermined sample row, and compatibility with the unchanged official
scorer. No full Parquet file, model weights, GPU allocation, model outcomes, or
frozen campaign dataset was used or changed.

## Direct answer

The public, ungated Hugging Face dataset
`google-research-datasets/natural_questions` provides a usable pinned source for
the next **CPU eligibility audit**. Revision
`e8103d566bef4154c2c12b17c6095ec5275840cc`, configuration `dev`, split `validation`,
contains seven Parquet files totaling **1,337,126,358 bytes** (about 1.245 GiB).
Fresh reads of all seven footers establish **7,830 rows** and an identical Arrow
schema. These are example counts, not distinct eligible document counts.
[Pinned file tree](https://huggingface.co/datasets/google-research-datasets/natural_questions/tree/e8103d566bef4154c2c12b17c6095ec5275840cc/dev),
[dataset API](https://huggingface.co/api/datasets/google-research-datasets/natural_questions/revision/e8103d566bef4154c2c12b17c6095ec5275840cc)

The [machine-readable manifest](hf-pinned-dev-object-manifest.json) records every
pinned resolve URL, file size, published expected content SHA256 from LFS, git
blob OID, Xet hash, footer hash, row count, and schema hash. The seven full-file
SHA256s have **not** been locally verified; verification belongs to the eventual
bounded corpus download. Each small range response was HTTP 206 and its
Content-Range total agreed with the file metadata.

## Preservation and provenance

The Parquet schema includes complete document HTML, title and URL; all original
document tokens with start/end byte offsets and HTML flags; the original example
ID represented as a decimal string; question text/tokens; long-answer candidates;
and all human annotations with annotation IDs, long-answer token/byte spans and
candidate indices, short-answer token/byte spans, and yes/no labels.
[Pinned dataset card and schema](https://huggingface.co/datasets/google-research-datasets/natural_questions/blob/e8103d566bef4154c2c12b17c6095ec5275840cc/README.md)

The HF snapshot commit is titled “Replace script with data files (#7).” Its
predecessor revision `19ba7767b174ad046a84f46af056517a3910ee57` contains builder
version 0.0.4, with explicit original GCS v1.0 train/dev shard URLs. The builder
copies raw HTML and all token offsets, converts IDs to strings, renames
`html_token` to `is_html`, and retains all annotations. It also adds a derived
short-answer text field by slicing the original HTML bytes and stripping tags;
that extra field is not a replacement for the original span coordinates.
[Pinned original release paths](https://huggingface.co/datasets/google-research-datasets/natural_questions/blob/19ba7767b174ad046a84f46af056517a3910ee57/natural_questions.py#L46-L50),
[pinned conversion code](https://huggingface.co/datasets/google-research-datasets/natural_questions/blob/19ba7767b174ad046a84f46af056517a3910ee57/natural_questions.py#L160-L214),
[snapshot history](https://huggingface.co/datasets/google-research-datasets/natural_questions/commits/e8103d566bef4154c2c12b17c6095ec5275840cc)

This is a HF-hosted conversion under the `google-research-datasets` namespace,
with conversion history crediting HF maintainers. It is not a verified
byte-identical copy of the original GCS files. The original GCS probes returned
403, so no original-record comparison or Google-issued mirror equivalence
certificate is available. Pinning and hashing establish the HF snapshot's
identity; they do not establish record equivalence to an inaccessible source.
Keep the original [403 receipts](official-object-heads.json) as historical access
evidence rather than treating them as dataset metadata.

## Small sample and unchanged scorer check

The datasets-server row endpoint was read at fixed offset 0, length 1. The
688,761-byte response carried `x-revision` equal to the pinned commit,
`partial=false`, no truncated cells, and a total of 7,830 rows. The row endpoint
itself is mutable, so the saved response plus matching revision header are the
sample's version evidence.
[Sample endpoint](https://datasets-server.huggingface.co/rows?dataset=google-research-datasets%2Fnatural_questions&config=dev&split=validation&offset=0&length=1),
[saved response metadata](hf-recovery-row-zero.meta.json),
[saved revision header](hf-recovery-row-zero.headers.txt)

For example ID `-5501481664893105662`, the sample contains 322,471 HTML characters
(323,902 UTF-8 bytes), 12,714 original document tokens, and all five human
annotations, including nulls and alternatives. Every one of its four non-null
long/short evidence spans matched its original token-boundary byte coordinates.
This sample was chosen by row index, with no model outcome or token-budget
filtering.

The record was reconstructed into the original NQ JSON shape using only these
schema reversals: decimal ID string to exact Python integer; nested document and
question fields to original field names; struct-of-array tokens, candidates and
annotations to lists; `is_html` to `html_token`; annotation `id` to
`annotation_id`; and yes/no enum `-1/0/1` to `NONE/NO/YES`. All original spans and
annotation alternatives were retained. No float conversion or answer-string
matching was involved. The sample has `NONE` labels; YES/NO enum mappings are
documented in the HF schema/source but were not exercised by a real YES/NO row.

Unmodified `eval_utils.py` and `nq_eval.py` from official NQ commit
`fb26a3073b1fe636c97302890a27b491d6530130` loaded all five reconstructed labels.
The official scorer accepted the unchanged gold short-span set and long span,
and rejected a deliberately shifted short span. This establishes sample-level
**data/scorer compatibility**, not model accuracy or tokenizer length eligibility.
[Official short-answer scorer](https://github.com/google-research-datasets/natural-questions/blob/fb26a3073b1fe636c97302890a27b491d6530130/nq_eval.py#L170-L214),
[verification receipt](hf-recovery-sample-scorer-verification.json),
[reconstructed sample](hf-recovery-roundtrip-original-shape.jsonl.gz)

The model prediction contract is still an adoption prerequisite: the original
public metric uses span-set/yes-no predictions and dataset-level precision,
recall and F1. Returning arbitrary generated strings does not automatically
satisfy that contract. Do not silently replace it with generative EM. The above
roundtrip resolves the dataset compatibility question only.

## Exact next CPU artifact

An implementation owner can now produce
`nq-eligibility-v001/dev-full-document-eligibility.json`, with per-record evidence
and canonical-document sidecars, from the seven pinned URLs in the manifest.
Use the existing [operator design](OPERATOR-DESIGN.md), substituting bounded
Parquet batch iteration and the reversible schema mapping above for GCS gzip
input. Do not expand the full dataset into one in-memory Arrow table or download
the unrelated default train configuration.

1. Download only the seven manifest files; stream and compare each SHA256 with
   its published expected content hash before processing. Preserve source split,
   file, row index and original example ID. Record observed hashes separately
   from expected ones.
2. In small CPU batches, reverse the schema, validate every record's token/byte
   offsets, candidate indices, annotation alternatives and UTF-8 boundaries,
   and certify retention of all human evidence in the declared full-document
   representation. Keep original HTML, original annotations and coordinate
   sidecars. No truncation, padding, or evidence-directed cropping.
3. Count exact framed inputs using the pinned Qwen and Ministral tokenizers
   from the operator design, with the declared query/decode reservations and
   actual pinned source-context limit. Resolve the minimum long-context band
   before looking at counts. Report raw, visible-text and framed lengths, not
   simply whether a short document fits under a maximum.
4. Group canonical Wikipedia articles, revisions and content duplicates before
   any split assignment. Emit distinct-document eligibility at 16K and 32K,
   cross-budget/split overlap checks, and every exclusion reason. Do not count
   multiple questions from the same canonical document toward 64 documents.
5. Freeze any development cohort by metadata-only rules before testing native,
   no-context, zero, wrong-source, source and mapped arms. Original campaign final
   outcomes remain unread and unavailable for selection. The 64 distinct
   held-out documents per budget and fixed natural headroom/quality gates remain.

Resource envelope: the known compressed input is 1.337 GB; retain the previous
2 GiB download and 8 GiB scratch/RSS caps, at most two CPU workers, and no model
weights or GPUs. Pilot the first 200 records with a 10-minute cap to measure
tokenizer throughput and memory, then run a resumable complete dev audit with a
2-hour wall-time cap. Those are proposed operational caps, not measured runtime
predictions. Stop/checkpoint on cap exhaustion and report incomplete coverage;
do not mark unprocessed records ineligible or relax the length band to reach 64.

Eligibility counts, native headroom, and whether this corpus ultimately supplies
64 disjoint qualifying documents at both budgets remain **unknown**.

## Scope verification

Recovery downloaded 1,205,342 HTTP body bytes and saved 27,923 header bytes,
comfortably below the 10,000,000-byte limit. This includes seven 64 KiB footer
ranges, small API/card/source responses and one complete row. Zero full Parquet
files were downloaded. The original preparation's 59,410 reference bytes also
leave the combined work below the limit. No campaign code, model outcome, GPU,
or frozen dataset was touched.
