# Phi-to-Granite selected-layer evaluation recovery

This prospective additive run is permitted only if the
`phi-granite-selected-layer-comparison-v1` admission-retry-v1 execution
finishes both fixed training arms and then exhibits the already identified
pre-DEV control-construction failure.  The original execution must remain
failed.  This run does not synthesize an original success,
resume training, initialize an adapter, capture source tensors, select a
winner, qualify a route, or certify quality.

Before this recovery can be frozen, the original execution must have completed
both fixed 2,048-update arms and published
`ENDPOINTS-FROZEN.json` before attempting DEV.  It then failed before the first
DEV row because its evaluation path constructed a fresh nested mapped-adapter
class and passed that different class to `build_untrained_control`.  The
recovery loads the exact frozen endpoint checkpoints and passes the base
`PositionAwareAdapter` class, which is the class named by the frozen control
metadata contract.  Each evaluation directory is created before any evidence
is written.

The recovery reuses the original protocol, data, 2,112 source captures, native
model domain, two endpoint checkpoints, candidate order, 64 reserved DEV
cases, measurement arms, parity thresholds, default-control seed, and resource
contract.  It evaluates `normalized_depth` followed by `primary_monotone`, 64
rows each.  Both endpoints remain frozen before all 128 rows.  A per-case
`gc.collect`, CUDA synchronize, empty-cache, synchronize barrier and resource
observation is recorded.  The source inventory, native model manifest, and
candidate/control adapter manifests are compared before and after evaluation.

The eventual protocol must bind the original exit-1 evidence, absence of original result
and WORK-COMPLETE evidence, original RUN and FAILED records, endpoint-freeze
barrier, captures, cleanups, bundle, protocol, driver, checkpoint metadata and
physical checkpoint bindings, plus an independent physical-closure receipt.
The recovery publishes a separate result schema and WORK-COMPLETE marker.  It
never changes the original run directory.

The recovered rows use the original preregistered gates only in the composite
postprocessor.  Every recovery receipt and measurement keeps quality,
qualification, routing, promotion, and winner flags false.  The exposed DEV
cohort cannot authorize a new candidate choice or a training rerun.
