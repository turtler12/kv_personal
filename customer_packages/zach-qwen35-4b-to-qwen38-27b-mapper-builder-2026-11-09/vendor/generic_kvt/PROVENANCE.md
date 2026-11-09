# Validated generic KVT engine provenance

This directory contains the source-only generic KVT engine used by the validated Qwen3.5-4B to Qwen3.8-27B warm-start experiment.

- Upstream repository branch: `origin/lily`
- Upstream reference commit: `0ba2da6a7447005ee76fef751e288839bec55e44`
- Validated experiment source snapshot: `/home/ubuntu/qwen27b-lora-experiment/kv_lily_exp` on November 9, 2026
- Source checksum manifest: `SOURCE_SHA256SUMS`
- Manifest SHA-256: `f5cc602009110cd958d354455034c113a17cb465e27845f2f293d5c34228f291`

The customer wrapper verifies the critical engine files before copying this source into a run directory. It then applies one local planning patch so a supplied `KVT_STAGE1_MAP_OVERRIDE` skips the stage-1 statistics dependency. Slice defaults in `Gemma4ShardPlan` and `HybridShardPlan` use equivalent `default_factory` declarations so the model registry and Qwen3.5 sharding code import correctly under the image's Python 3.11 runtime. Model weights, mapper weights, calibration data, caches, and credentials are not vendored here.
