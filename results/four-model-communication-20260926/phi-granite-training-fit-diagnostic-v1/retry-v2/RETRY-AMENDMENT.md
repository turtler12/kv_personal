# TRAIN fit diagnostic retry amendment

This additive retry preserves the frozen 16-case TRAIN cohort, three objectives, 512-update schedules, optimizer settings, fixed Phi-to-Granite step-128 starting checkpoint, resource limits, controls, fit criterion, and non-qualification interpretation from the published attempt-1 plan and protocol.

Attempt 1 completed all 16 source captures and failed before its first optimizer update because `run_training_arm` passed an already arm-specific directory into `train_arm`, which appended `training/<arm>` a second time. No TRAIN update or evaluation result was produced. Retry v2 changes only that call boundary: `run_training_arm` passes the shared recipient directory, and `train_arm` remains the sole owner of deriving `recipient/training/<arm>`. The retry recaptures the same 16 fixed source cases in a fresh run; it does not rerun the historical 160-case capture, original initialization, or original 128-update training.

The retry is diagnostic only. It cannot certify quality, qualify a route, promote a checkpoint, or select a winner. Attempt 1 remains a failed execution and its evidence is retained and bound as a prerequisite to this retry.
