# Mechanism diagnostic preparation

This directory contains CPU-only preparation helpers. `prepare.py` deterministically selects 24
training cases without outcome filtering, validates their capture-manifest metadata, maps the
queried fact and a matched fact-disjoint nonfact control to whole target-token rows, and provides a
pure K/V cache transplant that clones its inputs.

The control is explicitly `matched-nonfact-token-rows`. It excludes every fact-overlapping token,
every ID in the bound target tokenizer's `all_special_ids` even when its offset is nonzero, and all
zero-offset rows. It can include headers, instructions, or other nonfact text and is not described
as neutral filler. The caller must provide the nonempty, exact-integer special-ID list; the frozen
metadata records its sorted set.

`load_verified_inputs` hashes the raw training cases, curriculum manifest, and compressed-capture
manifest before parsing. It enforces the original v8 capture checkpoint and exact source, target,
attention, alignment, ordered-case, and geometry identity. `prepare_metadata` accepts only this
verified bundle and rehashes all three inputs before producing metadata. A future selected trained
checkpoint is a separate protocol binding and is never treated as the capture checkpoint.

The intended donor is a future, live native post-RoPE target cache. This preparation does not read
capture tensors or checkpoints, run models, train, score outcomes, or define a scientific success
threshold. A future protocol must bind the source cases, capture manifest, tokenizer, code, and
frozen metadata before any GPU execution.
