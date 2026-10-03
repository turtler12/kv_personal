# Natural coverage pilot data

`cases-v1.json` freezes an outcome-blind WikiText corpus for a prospective one-pass
coverage study. It contains 512 TRAIN-partition cases and 32 fresh DEV-partition cases.
The TRAIN inventory reuses the prior pilot's 128 optimization cases and adds 384 public
TRAIN articles; DEV adds 32 public articles. All 544 articles are distinct, and every new
article was absent from the 1,556 article hashes found in prior research metadata at build
time. DEV is development evidence, not heldout or quality-certification evidence.

The fixed 512-update schedule has exact records `{step, block, case_id}`. Block 1 is the
prior pilot's epoch-1 order byte-for-byte. Blocks 2–4 each contain 128 distinct new cases,
aligned positionally to Block 1. Every block has 64 cases per length bucket and 16 cases
per bucket × Phi prefix-token quartile. Fresh cases were chosen without outcomes by nearest
Phi prefix-token count to their corresponding prior case, with seed `2026100104` and a
hash tie-break. Absolute token-count deltas average 1.07 tokens for the approximately-256
bucket and 1.56 for the approximately-512 bucket. DEV uses seed `2026100105` and has 16
cases per bucket.

Every case has exactly 64 target IDs and a 65-ID decoder-seed-plus-target continuation
under the pinned Granite, OLMo2, Phi3, and Qwen3 tokenizers. Prefixes are at most 1,024
tokens and prefix plus continuation is at most 1,200 tokens. The payload binds the public
parquet files, complete non-weight tokenizer file closures, prior data artifact and exact
prior epoch-1 schedule.

`wrong_source_ids` rotates articles within study split and length bucket. This defines a
different-article corrupted-source control; it does not claim semantic token alignment.

The physical `cases-v1.json` SHA-256 is
`06b1077fd2ec87f0562f8eb29c711d74ae91f1f5cd73fc79e1ae312cff32b2f0`; its embedded
canonical payload SHA-256 is
`b6990ca7766f17e8fafaf1e2f24b35c0d094e712c6b67d3eeb509c39f86e49c6`.
