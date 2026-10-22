# OPT-15: managed public-proxy latency floor

Status: **EXTERNAL_BLOCKER / NO CODE WIN**

## Goal

Determine whether the remaining public time to first token can be recovered by
runtime, kernel, service, or origin-proxy tuning, or whether it is dominated by
managed public ingress outside this repository and deployment's control.

## Hypothesis

If the managed RunPod public proxy imposes a material per-request floor, then
responses requiring no inference should show nearly the same initial latency as
streaming generation. Measuring immediate health and validation responses over
reused public connections isolates ingress overhead from model execution.

## Investigation

- Measure 30 reused public SSE requests and split latency into response headers,
  first SSE data, and first generated content.
- Measure 30 reused immediate health responses that return HTTP 200 without
  inference.
- Measure 30 reused malformed requests that return HTTP 400 without inference.
- Check whether an alternate managed hostname exposing port 8000 is available as
  a way to bypass the existing public ingress path.
- Compare the public measurements with the approximately 49–52 ms local origin
  path and confirm production remains healthy.

## Decision gate

Treat the result as a code optimization only if the evidence identifies a
runtime or service component that can recover a meaningful portion of public
TTFT. Classify it as `EXTERNAL_BLOCKER / NO CODE WIN` if immediate, inference-free
responses retain approximately the same initial public latency floor and no
alternate managed ingress is available.

No runtime change is planned unless the gate identifies a controllable origin
bottleneck. Preserve the healthy production deployment throughout the probe.
