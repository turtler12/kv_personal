# GitHub main synchronization

This snapshot collects the current source changes, benchmark reports, figures,
protocols, manifests, and per-example evaluation records for publication to the
existing `TrustAI-Inc/kv_cache` repository's `main` branch.

## Large local artifacts

Normal Git excludes newly untracked model weights, captured tensors, generated
archives, selected downloaded dataset copies, and an oversized raw diagnostic
output. No local artifact was deleted. Existing tracked binary files remain
tracked, and existing ignore rules still apply.

- [Local bulk artifact inventory](local-bulk-artifacts.csv): paths, byte sizes,
  modification times, and reasons for remaining local.
- [Storage summary](storage-summary.json): 21,228 files totaling 37,964,933,511
  bytes (35.36 GiB) at inventory time.

The inventory is **not a backup** of those files. It covers newly untracked
bulk files visible before this synchronization's ignore rules were added;
artifacts already ignored by earlier rules are outside its scope. The inventory
can be used to select files for a later Git LFS or artifact-storage upload.

## Verification

- The project Python environment is `research/kv-transfer/.venv/bin/python`.
  The system Python lacks `transformers`, so model-related tests use the
  project's existing environment.
- Changed cross-family tests and five root-level demo tests: **63 passed,
  1 skipped**.
- New demo tests plus five new cross-family training/scale tests: **192 passed,
  2 skipped**, with 17 localhost client/server tests initially blocked by the
  sandbox's socket-binding restriction.
- Those 17 client/server tests rerun with localhost access: **17 passed,
  10 subtests passed**.
- Two experiment-operation/normalization test files changed during the snapshot.
  Their latest versions passed **23 tests**; an intermediate test-fixture failure
  disappeared after the concurrently edited fixture was corrected.
- Combined unique test outcomes: **295 passed, 3 skipped**, plus 10 subtests.
- All 78 changed/new core Python files compiled. Targeted Ruff checks
  (`E9,F63,F7,F82`) passed.
- A scan of 8,111 changed/new text files (3,625,207,102 bytes) found no matches
  for the checked private-key and provider-token patterns. This is a bounded
  pattern check, not a guarantee that arbitrary sensitive content is absent.
- No newly included file reaches 100,000,000 bytes. The staged snapshot is
  checked again for oversized blobs before pushing.

These checks validate local code and saved artifacts. No new GPU benchmark or
quality evaluation was launched during this synchronization.
