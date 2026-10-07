# FiLM block diagnostic producer interface

`diagnose_film.py` accepts `--config protocol-gh200-v1.json --config-sha256 SHA256` and writes only metadata below the configured `output_root`. `--validate-only` performs the complete metadata prerequisite check without importing Torch or initializing CUDA.

The config schema is `qwen-granite-film-block-bypass-train-config/v1`. It retains the accepted R evaluator's exact `helpers`, `manifest`, `models`, `dimensions`, `parity`, `tensor_budget`, `cuda`, and `lock` values. It additionally binds `reference_evaluator` as a top-level code binding, `film_comparator`, the exact Stage1 TRAIN selection/result/acceptance/physical closure, the accepted J training result/acceptance/physical closure, `normalized_checkpoint`, `normalized_metadata`, and a `checkpoint_stat_identity` metadata binding whose payload is `{"file": <six-key-stat>}`. The reference evaluator is deliberately not inserted into `helpers`; this preserves its exact eleven-helper loader contract.

The frozen measurement row is:

`{case_id, article_sha256, bucket, condition, parity, arms, <five false flags>}`

`condition` is `LEARNED_FILM_BLOCK` or `FILM_BLOCK_BYPASS`. `arms` has exactly `native_cached`, `mapped_correct_source`, `physical_source_zero`, `within_bucket_wrong_source`, and `seeded_untrained`. Every arm is `{film_condition, kl, nll_delta, evidence}` and its `film_condition` equals the row condition. The same context patches both the accepted endpoint and the independently constructed normalized-route seeded control, so correct, zero, wrong-source, and seeded paths use one consistent FiLM condition.

Success contains exactly 18 files, exported by `diagnose_film.SUCCESS_FILES`: nine lifecycle/base files, two native-reference metadata files, source/checkpoint stat identities, two condition JSONL files, adapter before/after manifests, and the comparator summary. Counts are fixed at 32 TRAIN cases, 64 condition rows, 320 arm rows, 416 Granite forwards, and 102 resource rows. The producer writes no tensors, hashes no historical tensor, and keeps at most the current and within-bucket donor source payloads plus the 32-reference CPU bank resident.

Collectors should call:

`validate_outputs(config, metadata, accepted_context=..., comparator=...)`

`metadata` maps each exact `SUCCESS_FILES` relative name to raw bytes. `accepted_context` has the raw, hash-bound `stage1_selection`, `stage1_physical_closure`, `checkpoint_stat_identity`, `accepted_target_model_manifest`, and `normalized_metadata` documents. Passing the already hash-verified comparator module makes replay filesystem-free. The function validates the exact inventory, raw 64 rows, recomputed summary, lifecycle, model/adapter immutability against the accepted manifests, source/checkpoint identities, native in-memory references, cleanup, ordered 102-row resource evidence, and every result/work binding.
