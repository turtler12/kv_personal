# Natural scale pilot data

`cases-v1.json` freezes an outcome-blind public WikiText corpus for a prospective
one-pass scaling study. It contains 2,048 distinct TRAIN-partition cases and 64 fresh
DEV-partition cases. The first 512 TRAIN cases and schedule records are exactly the frozen
natural-coverage pilot. The remaining 1,536 TRAIN cases and all 64 DEV cases were absent
from the 1,972 article hashes found in prior research metadata at build time. All 2,112
articles are distinct. DEV is development evidence, not heldout or quality evidence.

The exact schedule has 16 blocks of 128 records with fields `{step, block, case_id}`.
Blocks 1–4 equal the prior coverage schedule. Blocks 5–16 each contain 128 fresh cases,
with 64 cases per length bucket and 16 per bucket × Phi prefix-token quartile. Each fresh
TRAIN case was selected without outcomes by nearest Phi prefix length to the same frozen
128-case anchor inventory, using seed `2026100106` and a hash tie-break. Absolute Phi
prefix-token deltas average 1.19 tokens in the approximately-256 bucket and 1.66 in the
approximately-512 bucket. DEV uses seed `2026100107` and contains 32 cases per bucket.

Every case has exactly 64 target IDs and a 65-ID decoder-seed-plus-target continuation
under the pinned Granite, OLMo2, Phi3, and Qwen3 tokenizers. Prefixes are at most 1,024
tokens and prefix plus continuation is at most 1,200 tokens. The payload binds the public
parquet files, tokenizer file closures, prior coverage artifact, exact prior schedule, and
the original 128-case matching anchors.

`wrong_source_ids` rotates articles within study split and length bucket. It is a
different-article corrupted-source control and makes no semantic-alignment claim.

The physical `cases-v1.json` SHA-256 is
`7ebc77796ef7769d5d9703480155c30ca313b244ad8899cd3f31eb2c3aa438bd`; its embedded
canonical payload SHA-256 is
`150008be17cb5c9864c94541058d3a728aeb1049e241a22fa21d0d6eb29ef06d`.
