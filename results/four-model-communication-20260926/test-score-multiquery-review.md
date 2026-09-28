# Multiquery scorer hardening verification

The scorer remains a static development-screen calculator and does not certify model quality. It now fails closed on missing scheduled evaluations, non-finite or incorrectly typed evidence, changed case inventory, receiver-prefix replay, launch/config drift, execution-source changes, and completed-checkpoint provenance mismatches.

Active runs may expose only a contiguous prefix of scheduled evaluations. Passing intermediate checkpoints remain visible under `eligible_promotion_steps`, but `promotion_candidate_step` stays null until `DONE.json` exists and the full evaluation sequence and checkpoint metadata validate. This keeps progress inspection separate from promotion.

Completed checkpoint metadata is loaded on CPU with `weights_only=True` and `mmap=True`. Periodic scoring of an active run hashes checkpoint files for evidence but avoids loading their tensor archives.

The synthetic tests cover a valid active prefix, a valid completed run, a truncated completed schedule, serialized NaN, integer correctness flags, launch-hypothesis drift, config drift, and execution-source tampering. These checks establish scorer integrity only; they make no claim about adapter quality or eventual promotion.
