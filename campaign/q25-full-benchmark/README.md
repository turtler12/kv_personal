# Q25 full-benchmark dataset adapters

`dataset_adapters.py` converts pinned MRCR and LoCoMo releases into canonical
JSONL cases for a generic long-context runner. It has no runtime dependency for
JSON/JSONL fixtures. Reading the official MRCR Parquet shards additionally
requires pandas with `pyarrow` or `fastparquet`.

## Pinned sources

| Dataset | Upstream | Revision | Input |
|---|---|---|---|
| MRCR | `openai/mrcr` | `f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d` | `2needle/*.parquet`, `4needle/*.parquet`, or `8needle/*.parquet` |
| LoCoMo | `snap-research/LoCoMo` | `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376` | `data/locomo10.json` |

The MRCR pin includes the upstream December 5, 2025 corrected records and their
`date_added` field. Download source files at the pinned revisions rather than
from a moving default branch.

## Canonical case schema

Every line contains `case_id`, `dataset`, `context`, `query`,
`expected_answer`, `answers`, `scorer`, `metadata`, and `provenance`.
`provenance` retains the exact original prompt/messages or LoCoMo conversation
and QA object. LoCoMo utterance text and MRCR message content are never
normalized during adaptation.

If no upstream item ID exists, IDs are stable source-coordinate IDs. `--limit`
uses a seeded SHA-256 ranking of only `case_id`, making selection deterministic
and independent of answers, model outputs, and outcome fields.

## CLI

```bash
python campaign/q25-full-benchmark/dataset_adapters.py \
  --dataset locomo --input data/locomo10.json \
  --output cases/locomo.jsonl --limit 100 --seed campaign-q25

python campaign/q25-full-benchmark/dataset_adapters.py \
  --dataset mrcr --input data/2needle_0.parquet data/4needle_0.parquet \
  --output cases/mrcr.jsonl --limit 100 --seed campaign-q25
```

Import `iter_cases`, `select_cases`, `write_jsonl`, or `score_answer` for
programmatic use. MRCR scoring follows the official required-prefix gate and
`difflib.SequenceMatcher` ratio. LoCoMo uses deterministic normalized token F1
as its primary score and also reports exact match and reference containment.
All metrics are in `[0, 1]`.
