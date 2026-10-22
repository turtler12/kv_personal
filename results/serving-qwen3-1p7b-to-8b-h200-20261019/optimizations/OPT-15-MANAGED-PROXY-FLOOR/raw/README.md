# OPT-15 raw artifacts

## Definitive final public streaming TTFT

- `final-public-streaming-ttft-300.json` records the final reused-connection
  public streaming measurement.
- Across 300 requests, TTFT was p50 `280.038` ms, p95 `663.795` ms, and mean
  `317.966` ms.
- This is the definitive final public TTFT result. It confirms both the high
  public median and substantial managed-ingress tail variability.

## Public SSE stage timing

- `public_sse_stage_timing.json` is the copied readable sample evidence from
  `/Users/medha/.jcode/scratch/public_sse_stage_timing.json`.
- It contains 30 reused public SSE requests with millisecond timings for response
  headers, first line/data, and first generated content.
- The exact summary is: headers p50 `189.17841697111726`, p95
  `251.36516708880663`; first data p50 `189.2227919306606`, p95
  `251.41337513923645`; first content p50 `284.32991658337414`, p95
  `398.67970789782703`.

## Consolidated exact summary

- `public_ingress_summary.json` records the exact supplied percentile summaries
  and final disposition in machine-readable form.
- Immediate public health: 30 reused requests, p50 `173.26247901655734`, p95
  `261.6819159593433`, HTTP status 200.
- Immediate malformed request: 30 reused requests, p50 `174.5393123710528`, p95
  `197.04283401370049`, HTTP status 400.
- The alternate managed hostname for port 8000 was unavailable.

## Interpretation

The definitive 300-request streaming result is p50 280.038 ms, p95 663.795 ms,
and mean 317.966 ms. Both immediate diagnostic probes avoid inference yet take
about 174 ms at p50. Together these results show that the managed RunPod public
proxy imposes an approximately 174 ms per-request floor on reused connections
and substantial additional tail variability. The floor is independent of model
execution and already exceeds the approximately 49–52 ms local origin path, so
further kernel or service tuning cannot recover most public TTFT.

Production remained healthy and no runtime change was made. The final
classification is `EXTERNAL_BLOCKER / NO CODE WIN`.
