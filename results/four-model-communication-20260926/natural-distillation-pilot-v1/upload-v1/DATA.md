# Natural distillation pilot data

`cases-v1.json` freezes an outcome-blind WikiText corpus from the pinned public
`Salesforce/wikitext` revision. It contains 128 TRAIN-partition cases for optimization and
32 DEV-partition cases for one post-training validation pass. The two study splits are
article-disjoint from each other and from all 1,396 article hashes found in prior research
metadata when this artifact was generated. The validation cases are development evidence,
not heldout or quality-certification evidence.

TRAIN uses seed `2026100101`: 64 approximately-256 and 64 approximately-512 cases. Validation
uses seed `2026100102`: 16 per bucket. Every case has exactly 64 target IDs and a 65-ID
decoder-seed-plus-target continuation under the pinned Granite, OLMo2, Phi3, and Qwen3
tokenizers. Every prefix is at most 1,024 tokens and prefix plus continuation is at most
1,200 tokens. Per-model token-ID and rendered-text hashes are embedded with the complete
non-weight tokenizer file closure.

`training_order` is the prospective fixed 512-update schedule. Each record has exact
`step`, `epoch`, and `case_id`; each epoch contains every TRAIN ID exactly once. The order is
determined only by the frozen TRAIN seed, epoch, and case ID. No model result was available
or used during case or order selection.

`wrong_source_ids` rotates cases within the same study split and length bucket. This is a
different-article corrupted-source control. A future runtime may linearly resample donor
de-RoPE content along its token axis before the correct recipient alignment plan; the data
does not claim that donor and recipient tokens are semantically aligned.

The physical file SHA-256 is
`5e52e26f26b68112676fd335ea82e3aee2bff8fd830c972d099f0f8ba701b420`; the canonical
payload SHA-256 embedded inside it is
`f0ab078d0e766fce7d3d80d0dc35002b6e964a48e1dd9931f194244402854c8d`.
