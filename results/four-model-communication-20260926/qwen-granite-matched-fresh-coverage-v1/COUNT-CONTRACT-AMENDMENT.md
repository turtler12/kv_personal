# Availability audit count-contract amendment

The first reviewed availability audit stopped before candidate enumeration, tokenization, model execution, selection, or tensor access. Its exclusive failure receipt records `AuditError: ambiguous case identity list: unique_exposed_case_ids` with `output_created=false` and `selection_performed=false`.

The source field is `exposure.unique_exposed_case_ids=2260` in `learned-source-layer-routing-v1/corpus-audit-v4.json`, schema `learned-source-layer-routing-corpus-audit/v4`. It is a nonnegative aggregate count, not a case-ID list. A repository-wide metadata scan finds six other historical schema/key combinations with an ID-list-like name and integer-count meaning:

- `native-comparison-calibration/v1`: `unique_prior_case_ids`
- `four-model-native-roster-preflight-data/v1`: `unique_prior_case_ids`
- `learned-source-layer-routing-data-capture-review/v1`: `prior_unique_case_ids`
- `mesh-interim-development-review/v1`: `identical_case_ids`
- `natural-distillation-pilot-independent-launch-readiness/v1`: `training_ids`
- `natural-distillation-pilot-independent-launch-readiness/v1`: `validation_ids`

The additive parser recognizes only these seven exact schema/key pairs when the value has exact type `int` and is nonnegative. It does not add a general count heuristic. The same key under another schema, negative integers, booleans, strings, objects, unknown `_case_ids` fields, and unlisted explicit ID-list keys continue to fail. All actual ID lists retain the reviewed nonempty-string validation and contribute to the exposure union unchanged.

The full preflight also identified the explicit summary key `article_identities` as a nonnegative integer in four registry schemas: `olmo-granite-coverage-extension-exclusion-registry/v1`, `olmo-granite-next-dev-exposure-closure/v1`, `qwen-granite-coverage-960-exclusion-registry/v1`, and `qwen-granite-coverage-extension-exclusion-registry/v1`. Only those exact schema/key pairs receive the same exact-integer, nonnegative count treatment. Article identity lists under this or any other accepted list key remain fully extracted; unknown schemas and malformed values fail.

The full read-only exposure preflight then found a separate lossless schema normalization. In schema `natural-objective-ablation-descriptive-comparison/v1`, `original_strict_parity_failure_case_ids` is an object mapping three arm names to nonempty case-ID lists. The additive parser accepts only that exact schema/key pair, requires a nonempty map with nonempty string group names and nonempty lists of nonempty string IDs, and unions every ID. Empty, missing, scalar, nonstring, or malformed grouped values fail. Both identical 15,624-byte provenance files, `natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/comparison-v1.json` and `descriptive-comparison-v1.json`, are bound at SHA-256 `7a5b840a8a6d14ba7215d2fb7496da958623ae3f87b995a853e9794e66e407f0`; each contributes `wikitext-train-ca15696364a5ca41a975a63b` rather than discarding it.

The retry must bind and preserve these exact predecessors:

- `prepare_availability.py`: 35,109 bytes, SHA-256 `cd4b1144559ad8de7fd068b212066ed3beb64d8e7a6aedd08421f178124c75ff`
- `test_prepare_availability.py`: 19,537 bytes, SHA-256 `3442597d30ff21a4caf064736bc7943b22bf3393bcc809fbcb4d57c0866b5c6a`
- `availability-code-review-v1.json`: 2,470 bytes, SHA-256 `1e69e25175fd6be596fbe6b4f4d6affd16c661db709a0ceef5b09125fe1cfdd1`
- `PLAN.md`: 13,688 bytes, SHA-256 `a55bd4d7e502d457cc3c2c7d5a01cfad3ca1a4b9d0969af37204ac95f7228901`
- `IDENTITY-EXTRACTION-CLARIFICATION.md`: 3,408 bytes, SHA-256 `6f44b3b7f2da8dba1b203a59e792d2c99ad8ae67f834bf7508327b4b2d71cb1f`
- original `data-audit-v1/availability-audit-failure-v1.json`: 1,756 bytes, SHA-256 `388f6fd3224bc6544dd3e2ae8532fbf8d8e2d62635ad7ea562a831cc34495901`

Before any retry may enumerate candidates, the additive parser must complete a read-only pass over the full current exposure metadata tree. That preflight extracts identities only, rejects symlinks, malformed data, unknown identity-like fields, and all unlisted count-shaped fields, and performs no tokenization, source reads, model work, outcome-based choice, or selection. A separate independent review and retry protocol remain required before execution.
