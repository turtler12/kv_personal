# Phi-to-Granite natural pilot data

`cases-v1.json` freezes 128 fresh public WikiText TRAIN cases and 32 fresh DEV cases for
the independent Phi-to-Granite pilot. Each split has equal approximately-256 and
approximately-512 buckets. All 160 articles are distinct and were absent from the 3,572
article hashes found in prior research metadata at build time. Selection used no model
outcomes. DEV is development evidence, not heldout or quality evidence.

TRAIN uses seed `2026100108`, DEV uses `2026100109`, and the one-pass 128-update order uses
`2026100110`. Each schedule record has exact fields `{step, block, case_id}` with `block=1`, and every TRAIN case
appears once. The payload identifies `phi3` as source and `granite` as target while retaining
render evidence for all four pinned roster tokenizers. Every renderer has 64 target IDs, a
65-ID continuation, a prefix no longer than 1,024 tokens, and total geometry no longer than
1,200 tokens. Phi prefix IDs and Granite prefix/continuation/target IDs are hash-bound.

The 16 initialization IDs were selected with seed `2026100103`: eight per length bucket
and two from every within-bucket Granite prefix-token quartile. The scratch case is selected
prospectively by maximum Granite prefix-plus-64 geometry, then Phi prefix length and a
deterministic hash tie-break. Its frozen geometry is 720 Granite prefix tokens, 784 Granite
prefix-plus-target tokens, and 672 Phi prefix tokens.

`wrong_source_ids` rotates cases within split and length bucket, establishing a different
article source-content control without claiming semantic alignment.

The physical `cases-v1.json` SHA-256 is
`cbc28bfdf20d7b6b39c4de42dec348c81ed1cb11a2d60d65b66a327eb81c8a3f`; its embedded
canonical payload SHA-256 is
`f864cd785990a85b25fdd2dd7ffd1a23e42d15fff96f2aa5e43aaf29eaef9e1c`.
