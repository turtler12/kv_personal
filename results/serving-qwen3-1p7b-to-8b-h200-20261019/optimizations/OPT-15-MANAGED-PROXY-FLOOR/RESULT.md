# OPT-15 result: managed public-proxy latency floor

Status: **EXTERNAL_BLOCKER / NO CODE WIN**  
Date: 2026-10-21 PDT, 2026-10-22 UTC  
Runtime change: **none**

## Decision

Make no runtime, kernel, service, or deployment code change. The final
public-ingress investigation isolates an approximately **174 ms per-request
managed RunPod proxy floor** on reused connections, independent of inference.
This is outside the controllable model-serving path, so further kernel or service
tuning cannot recover most of the remaining public TTFT.

Production remains healthy. The local origin path remains approximately
**49–52 ms**, while immediate public responses spend roughly 174 ms before the
client receives headers.

## Evidence

The definitive final public TTFT measurement used 300 streaming requests over a
reused connection:

| Final public streaming TTFT | Result |
|---|---:|
| Requests | 300 |
| p50 | **280.038 ms** |
| p95 | **663.795 ms** |
| Mean | **317.966 ms** |

This larger final run confirms that public streaming TTFT remains dominated by
the managed ingress path and has a substantial variable tail. The stage and
immediate-response probes below explain why this is not primarily a recoverable
runtime or kernel cost.

The diagnostic probes below each used 30 reused requests.

| Probe | Public result | Interpretation |
|---|---:|---|
| SSE response headers | p50 189.17841697111726, p95 251.36516708880663 | Initial public ingress and origin response latency |
| SSE first data | p50 189.2227919306606, p95 251.41337513923645 | Effectively identical to headers, so SSE framing adds no material delay |
| SSE first generated content | p50 284.32991658337414, p95 398.67970789782703 | Includes managed ingress plus inference and generation |
| Immediate health, HTTP 200 | p50 173.26247901655734, p95 261.6819159593433 | No inference, but still pays the public floor |
| Immediate malformed request, HTTP 400 | p50 174.5393123710528, p95 197.04283401370049 | Validation failure without inference still pays the same floor |

The immediate HTTP 200 and HTTP 400 probes converge around 174 ms despite
performing no model inference. Their latency is therefore direct evidence of a
per-request managed ingress floor, rather than GPU execution, cache management,
model kernels, tokenization, or response streaming.

The SSE headers and first-data timestamps are separated by only about 0.04 ms at
p50 and p95. The remaining interval to first content is downstream model-serving
work, but the approximately 174 ms public floor is already incurred before that
work can be observed by the client.

## Alternate ingress check

The alternate managed hostname intended to expose port 8000 was unavailable.
There was no usable managed endpoint that bypassed the existing public proxy, so
the investigation could not move this floor into a deployment-controlled path.

## Disposition

- Classification: `EXTERNAL_BLOCKER / NO CODE WIN`.
- Runtime code: unchanged.
- Production: healthy and unchanged.
- Local origin: approximately 49–52 ms.
- Definitive reused public streaming TTFT: 300 requests, p50 280.038 ms, p95
  663.795 ms, mean 317.966 ms.
- Public ingress: approximately 174 ms per reused request even for immediate
  responses.
- Follow-up requires an infrastructure-level ingress alternative or provider
  change, not another kernel or service optimization in this repository.

## Evidence index

Readable raw samples and exact summary JSON are documented in `raw/README.md`.
