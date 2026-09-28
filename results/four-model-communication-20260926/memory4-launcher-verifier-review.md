# Memory4 launcher and verifier review

## Verdict

The memory4 launcher, reused probe selection, and phase-journal verifier implement the intended bounded execution test. No correctness or readiness blocker was found in the reviewed sources.

The initial review found that contradictory certification metadata in the exit, config, or DONE records could pass. The final verifier closes that gap: exit must report zero, execution-probe mode, and uncertified status; config and DONE must also remain explicitly uncertified. Synthetic tamper regressions cover each marker.

## Launcher review

The launcher preserves the failed memory3 evidence. Before either memory4 mode it requires the recorded memory3 PID to be gone, requires the preserved memory3 exit code to be exactly one, and requires memory3 `FAILED.json`. It uses a new output directory opened exclusively and never reads a failed or probe checkpoint as a restart.

The warm start is the original `mps-qwen-phi-train-v2/best.pt`. The execution probe reuses the immutable memory3 source capture and memory-probe development capture. The full run returns to the scale-v1 captures. Both modes retain position-aware rank 256/residual rank 64, eight questions per prefix, seed 20260926, online supervision, FP16 eager receiver, learning rate and loss weights, MPS memory fraction 0.75, and empty-cache cadence one. The probe runs 212 updates with one terminal evaluation; the full run remains 6,144 updates with evaluations every 1,536.

All three changed execution sources are bound independently: adapter, architectures, and campaign hashes in the amendment must equal the repository files; the reused selection repeats those hashes; prelaunch readiness freezes the files; the resulting run config copies and hashes every `mesh_*.py` execution source. The amendment also binds the scientific hypothesis, preserved failure report, OOM diagnosis, design review, and implementation review.

The 53-case panel is an exact reuse. The memory4 selection equals the frozen memory3 selection for steps, all 212 expected schedule rows, 1,472 query objectives, 53 unique case IDs, four complete visits per case, seed, queries-per-prefix, capture metadata, and exact geometry metrics. It records the memory3 selection SHA and reuses the capture without retokenization or copying. The launcher compares every one of those fields and validates the capture metadata hashes.

The full-run branch is strict: it requires the probe PID to be gone and exit zero; reruns the verifier; requires all 212 steps, 1,472 query objectives, and 1,472 receiver-backward events; rechecks every result-bound file hash; and requires a separately hashed operational review with schema, uncertified status, an affirmative pressure assessment, rationale, and hashes for the verifier result, probe log, system samples, and summary. It also refuses to launch while another recognized model experiment is active. The guard covers the mesh campaign, cross-family prefill, the TinyLlama length sweep, and the functional/output-span diagnostics while restricting matches to Python process command lines.

## Verifier review

The verifier binds the probe launch to the exact output, launcher, prelaunch record, amendment, scientific hypothesis, and selection. It verifies the prelaunch frozen-file map, successful process exit, exact command option set without duplicates, complete default-expanded config arguments, the original V2 checkpoint path, 0.75 cap, cadence one, and copied execution-source hashes.

Process metadata is fail closed. The exit record must identify an execution probe with exit code zero and `quality_certified: false`; the run config and DONE marker must also carry `quality_certified: false`; DONE must exist and FAILED must not.

Training rows must match the complete reused schedule in order, including case ID, query count, and query keys. Loss, CE, KL, MSE, gradient norm, and elapsed time must be finite; gradient norm and elapsed time must be positive; teacher forwards must equal query count; CE/KL means and total objective must recompute; every query metric must have the correct index/key and finite CE/KL/scaled loss; and every mapped forward must use a present nonempty cache with no native prefix and zero forwarded prefix tokens.

The phase journal enforces the exact per-step sequence:

1. `query_start` for each query in index order.
2. Exactly one `prefix_mse_backward_complete`, immediately after query-zero start, with the recorded finite MSE.
3. Exactly one `receiver_backward_complete` after every query start, matching step/case/count/index and containing valid allocated/driver counters.
4. One `train` event exactly equal to the durable training row.

The final event count is checked, so missing, duplicated, reordered, or trailing relevant events fail. Development evaluation is checked at step zero and terminal step for its fixed eight-case diagnostic inventory, suffix-only mapped traces, finite natural delta, and 64 scored natural tokens. Quality scores do not affect execution success. The result remains explicitly uncertified and prohibits checkpoint promotion.

## Synthetic tests

The new synthetic test creates a complete isolated launch/config/amendment/readiness/selection/run fixture and executes the real verifier in a subprocess. The passing case verifies all three source hashes and the exact receiver phase sequence. Tamper cases cover:

- missing, duplicated, and reordered receiver-backward events;
- missing, duplicated, and reordered prefix-MSE events;
- a changed durable train row;
- wrong memory fraction in expanded config;
- duplicate command options;
- wrong prelaunch binding; and
- wrong exit mode or exit/config/DONE certification status; and
- copied adapter, architectures, or campaign source changes.

Fresh evidence: 18 tests passed in 0.92 seconds. Ruff passed and Pyright reported zero errors and warnings for the new test file.

## Reviewed hashes

- launcher: `40f86db832e7bcbfdb3c67830a15b54c7566e2a4a1cd23fcaa331f86b6744fc9`
- verifier: `705ed29e22372d6ab0e5ebc3b658cade4197a2807c7ded54d55422f9d0238a73`
- amendment: `5dea14c6883d6a3b782a521738b5bbdf7f0d107cd7978faa50cf9266f80a807b`
- reused selection: `974461fbac803798c694141b06d82be5c35b0ba703b30b3c1d899d17a3dfb04f`
- synthetic test: `2d6c45fcf05413e5dc465545accff23d8239b26df0a6fd9012460ae396682607`
- test log: `e15ee1d4bb41c8a3034d72aac403e17f7d46487af513f4faf4d541739adf9a2c`
- static log: `13e0e42521a7025e22a8b1fb2b5c21ebcebd9fbf20dd3fad23e31b5bb875dc6a`

The reviewed launcher/verifier lane is ready to be included in the frozen prelaunch file. Probe completion remains execution evidence only and does not certify quality.
