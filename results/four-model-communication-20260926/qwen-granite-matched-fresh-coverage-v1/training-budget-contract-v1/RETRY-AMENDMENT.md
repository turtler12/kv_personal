# Training tensor-budget contract retry

The first matched-fresh training attempt stopped during CPU validation before CUDA initialization because the built `tensor_budget` omitted two fields required by the reviewed producer and collector. This additive retry keeps the accepted cohort, operative TRAIN-only source manifest, starting checkpoint, optimizer, schedule, model contracts, resource caps, timeouts, schemas, and 23-file payload unchanged.

The retry adds exactly these existing approved storage bounds to the config:

- `source_serialized_bytes_maximum = 140397055533`
- `study_serialized_bytes_maximum = 172609310253`

The preserved failure is `../training-v1/training-cpu-preflight-failure-v1.json` with SHA-256 `eb099942233136eaa2945c45d72c15c061390a32b339a8718f365ee1ce3c23f5`. No tensor was loaded and no GPU work started in that failed attempt. The retry reuses `../training-v1/training-source-manifest-v1.json` exactly and does not rerun cohort preparation or source capture.
