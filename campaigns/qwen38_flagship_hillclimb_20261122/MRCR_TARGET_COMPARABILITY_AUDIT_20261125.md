# MRCR frozen-target comparability audit

Date: 2026-11-25

## Verdict

The frozen MRCR value `0.353561` is not demonstrably comparable to the executable `parity_mrcr200@off` score. The target record pins only the numeric score, benchmark label, `n = 200`, and the prose provenance `frozen expanded competitor run`. It does not pin the item population, rendered prompts, dataset revision, scorer version, or aggregation rule.

The integration path must therefore fail closed until those target-side pins are supplied and exactly match the executable contract. This is a provenance and identity failure. It does not prove that the numeric value itself is wrong.

## Frozen target evidence

`qwen38_competitor_targets_frozen_20261122.json:62-66` contains:

- score `0.353561`
- benchmark `MRCR`
- `n = 200`
- provenance `frozen expanded competitor run`

No executable comparison identity is present.

## Executable contract

### Item population and prompts

`campaigns/frozen_scoring_parity_20261122/item-lock.json` pins the ordered MRCR items and each rendered prompt checksum. The MRCR entry starts at line 12616 and ends at lines 13618-13622 with:

- `items_sha256 = 6991a26b4ab69d388d398e51e939e89bf614943dd16d49e826ea6a70c647e5ee`
- `n = 200`
- `requested_n = 200`
- `skipped = 54`

The integration code also requires schema version 2, exactly 200 unique IDs, and now derives separate ordered population and prompt-population digests.

### Dataset and selection

`kvt/evals/benches/longctx.py` pins:

- dataset repository `openai/mrcr`
- revision `f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d`
- six parquet inputs across 2, 4, and 8 needle families
- deterministic stratification by needle count and estimated length bin
- seeded within-cell ordering using salt `mrcr-v1`

### Prompt semantics

The MRCR loader is version `v2`. It represents preceding messages as real chat history and leaves the final user ask native. `configs/evals/frozen_parity_20261122.toml:189-203` fixes empty context, question `{ask}`, thinking off, and a 2048-token first-pass budget.

The comparability contract names this prompt behavior `mrcr-v2-real-chat-history-final-ask-native` and separately pins the ordered rendered-prompt digest.

### Scorer

`kvt/scoring/mrcr.py:22-26` requires the stripped reply to start with the item random prefix and then computes `SequenceMatcher` ratio after removing that prefix. The executable scorer identity is `mrcr@v1`.

### Population and aggregation

`integrate_lambda_mrcr_route.py` requires one complete canonical mapped family, exactly one first row for every locked item, and only the manifest-pinned retry rows. The final score is the arithmetic mean of the 200 locked item scores. The comparability contract names this rule `arithmetic-mean-of-locked-item-scores`.

## Enforcement change

The target loader previously accepted any finite MRCR target with `n = 200`. It now requires an exact `comparability` object containing:

- `item_population_sha256`
- `prompt_population_sha256`
- dataset repository and revision
- prompt contract
- scorer identity and version
- aggregation contract

The current frozen target intentionally remains unmodified and is rejected. Supplying a complete but mismatched contract is also rejected. Successful integration records the validated target-comparability contract in its immutable report.

## Test coverage

Focused tests cover:

- acceptance when every target-side pin exactly matches the executable contract
- rejection of the existing unpinned frozen target shape
- rejection when each required contract dimension is missing or mismatched
- preservation of the pre-existing exact-population, canonical-family, strict-win, and no-clobber behavior

This audit and implementation were performed locally without remote access or model execution.
