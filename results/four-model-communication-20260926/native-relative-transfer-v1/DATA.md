# Native relative-transfer data

`cases-v1.json` is an outcome-blind, metadata-only natural-text corpus from the pinned public WikiText revision. All 32 articles are in the established DEV hash split and are disjoint by full article SHA-256 from every natural article identity found under `results/` at preparation time. This is not heldout or quality-certified data.

The corpus has 16 approximately-256-token prefixes and 16 approximately-512-token prefixes. Every case has exactly 64 scored continuation tokens under each of the pinned Granite, OLMo2, Phi3, and Qwen3 tokenizers; prefix and continuation counts are recorded independently for every tokenizer. Prefixes are at most 1,024 tokens and prefix plus the decoder seed and 64 targets is at most 1,200 tokens.

`wrong_source_ids` is a deterministic rotation within each prefix bucket. The control uses a different article as corrupted source content. At execution time, the donor's de-RoPE source content is linearly resampled on the token axis to the correct source token count, then passed through the correct case's existing source-to-recipient alignment plan. This produces the required target cache length but makes no semantic-alignment claim.

The two exact public parquet files, corpus pin, tokenizer-file closure, per-model token-ID hashes, source/target article hashes, and novelty summary are embedded in the payload. No model outcome was used for selection.
