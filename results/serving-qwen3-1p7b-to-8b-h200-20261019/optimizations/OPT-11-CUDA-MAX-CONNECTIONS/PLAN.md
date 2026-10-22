# OPT-11: CUDA maximum connections

Status: **REJECTED_UNSTABLE_NO_WIN**

## Hypothesis

Run the unchanged service with `CUDA_DEVICE_MAX_CONNECTIONS=1` to test whether
reduced CUDA work-queue concurrency improves TTFT without changing generated
outputs.

## Acceptance gate

Require exact outputs and a repeatable TTFT improvement on the primary chat
workload. Treat the 200-pair chat run as decisive over the initial 100-pair
screen. Long-prefix and 128-token decode runs are supporting evidence only.

## Safety boundary

- Environment-only candidate: `CUDA_DEVICE_MAX_CONNECTIONS=1`.
- No runtime or service source changes.
- Production baseline remains unchanged.
