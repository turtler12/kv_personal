# Conditional preparation map for a fresh heldout experiment

Read-only mapping by `/root/length_curriculum_data`, 2026-09-29. This is
preparation guidance only. No new heldout data, protocol, implementation or
GPU experiment was created. Proceed only after the current complete
14-group development score and independent lifecycle audit pass.

Reuse the prior `long-context-curriculum-v1/heldout-v1/score_heldout.py`
unchanged. Fork the hard-coded preparer, runner and launcher into a new
directory; their old hashes, paths and failed evidence remain immutable.
Useful existing functions include `exclusion_paths`, `generate_cases`,
`validate_data`, `build_manifest`, `validate_protocol`,
`_validate_checkpoint_provenance`, `_validate_excluded_case_ids`,
`_validate_arm`, `evaluate_child`, and `_experiment`.

Bind the diversity checkpoint `fe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae`
and frozen selection `550ce3135e8ba7802c32f1de5a75ba3684d89af81e4144f865bb0e6fcb200158`.
Also bind and semantically validate the final recovery score, child and
parent completion/exit records, supervisor release, and independent
completion audit. Hash equality alone does not demonstrate that gates pass.
Preserve the original failed training run as a distinct lifecycle record.

Fix a fresh seed before generation. Exclude all discovered and protocol-bound
prior case artifacts, including curriculum heldout data-v1/v2 (especially
the failed heldout set) and diversity train/dev. Check original and swapped
fact identities and prefixes; do not filter by model outcomes. Generate
192 fresh base documents across four lengths, one question per base/length:
768 cases and eight arms, totaling 6,144 measurements.

Keep all eight arms on the same archived `mps-heldout-v3` implementation:
source BF16/SDPA, target FP16/eager, original alignment/cache construction.
Do not mix optimized and original measurements. Preserve actual input-ID,
cache-geometry, suffix-only recipient and physical source-zero evidence.

Unchanged per-bucket gates, denominator192:

- Native exact+EOS at least183; mapped at least173; native minus mapped at most9.
- Split-native exact token/termination matches192.
- Wrong-native swapped exact+EOS at least183.
- Wrong-source swapped exact+EOS at least154, original at most67.
- No-context, target-zero and source-zero original exact+EOS each at most67.

Preserve the permanent MPS lock, .75 memory fraction, 70% free-memory
admission, 30 GiB disk reserve and 21,600-second timeout. Evaluation needs
no capture decoding, optimizer, spool or checkpoint copy. Prior artifacts
were approximately7.2MB of case data and13.5MB of evaluation output; a new
explicit storage allowance and current capacity check remain necessary.

Passing this heldout would concern only the auxiliary TinyLlama-to-Qwen
experiment. It would not qualify any of the 48 requested four-model paths.
