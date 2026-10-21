# OPT-02 result: CUDA Graph decode buckets

Status: `REJECTED_SEMANTIC_MISMATCH`
Date: 2026-10-21
Branch: `optimization/qwen3-1p7b-to-8b`
Candidate commit: `38abbcfb`
Rollback commit: `961f8e2e`
Production decision: do not promote

## Decision

Reject the bounded `StaticCache` plus CUDA Graph target-decode backend from the exact-semantics track.

The candidate was fast for eligible short-context buckets, but it changed generated tokens and final text for valid requests on the real H200 service path. The failure reproduced on the first request after a fresh candidate restart, so it was not caused by stale cache reuse across requests. A follow-up graph prototype with a mutable explicit attention mask also diverged. The candidate therefore failed the mandatory correctness gate before matched performance or soak testing could authorize promotion.

The public production service remains the verified OPT-00 eager `DynamicCache` baseline with the exact Lily mapper. The disposable candidate service was stopped after evidence collection.

## Frozen identity

The baseline and candidate used the same production identity:

- source: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- target: `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`
- mapper digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- tokenizer digest: `8f69e7e0b56b8bc284018da04d3536a7b76ed917acca2a72daebb7ff8d11a931`
- chat-template digest: `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`
- dtype: BF16
- context limit: 32,768
- GPU: one NVIDIA H200

## What worked

The feasibility probes established that CUDA Graph replay can substantially reduce the cost of the fixed-capacity `StaticCache` decode path:

- `DynamicCache` changed K/V storage pointers in all 36 target layers on every measured decode step.
- `StaticCache` held K/V pointers stable.
- Raw CUDA Graph capture and replay succeeded.
- The small direct probe produced an identical 8-token trace across DynamicCache eager, StaticCache eager, and graph replay.
- Against DynamicCache p50 of 23.48 ms per token, graph replay measured:
  - 8.29 ms at capacity 256
  - 9.97 ms at capacity 1,024
  - 16.56 ms at capacity 4,096
  - 43.23 ms at capacity 16,384
  - 77.63 ms at capacity 32,768
- The production-shaped implementation was default off, used lazy buckets through 4,096, kept eager fallback above 4,096, and passed 61 focused tests locally and again in the staged H200 environment.

These results prove kernel/runtime feasibility, not semantic equivalence to the production DynamicCache path.

## Acceptance failure

The real service comparison exercised JSON and SSE requests, output caps 1, 8, 16, 32, and 128, every eligible graph bucket, and the eager overflow fallback. Most cases matched, but two valid graph-eligible JSON requests changed generated content:

| Prompt tokens | Baseline eager content | Graph candidate content |
|---:|---|---|
| 1,713 | `It seems like you've repeated the word "zeta" many times. If` | `It seems like you've written a long string of the word "zeta"` |
| 3,814 | `It seems like you've entered a string of repeated characters: "kappa"` | `It seems like you've entered a string of repeated characters, possibly a test or` |

For both rows, HTTP status, usage counts, finish reason, model, and fingerprint still matched. The text mismatch alone is a hard failure for the exact track.

Candidate health reported zero capture failures and zero runtime failures, with one capture per initialized bucket. This shows that graph-internal validation against the same StaticCache computation was insufficient to detect divergence from the DynamicCache reference.

## Reproduction and rejected repair

### Fresh-bucket reproduction

After restarting only the candidate service, the first 1,713-token request initialized the 2,048 bucket and reproduced the same text mismatch. Candidate health showed one capture, one validation replay, and no prior bucket state. This rules out cross-request stale cache reuse as the cause.

### Mutable attention-mask prototype

A direct H200 prototype added a mutable explicit attention mask while reusing the 2,048-capacity graph. The 713-token case matched, but the 1,713-token trace diverged at token six. Replay remained fast at about 12.27 ms p50, but exactness was not restored.

The evidence indicates that the fixed-capacity StaticCache attention path changes numerical behavior enough to alter greedy token selection for some valid prompts. Prompt-specific graph recapture or prompt-length-specific graph inventories are not acceptable repairs because they violate the preregistered no-recapture and bounded-memory requirements.

## Rollback and production safety

- Reverted candidate runtime commit `38abbcfb` in `961f8e2e`.
- Removed the default-off graph runtime and its focused candidate tests from the branch.
- Stopped only the disposable port 8001 candidate service.
- Rechecked the production port 8000 service after stopping the candidate.
- Production reported `status=ready`, `busy=false`, and `failed_requests=0` with the exact frozen identity.
- The authenticated API key and public endpoint configuration were not changed or disclosed.

No ABBA promotion benchmark or 1,000-request candidate soak was run after the exact-output gate failed. Continuing those gates could not change the rejection decision.

## Evidence

- `raw/feasibility-v2.json`
- `raw/opt02_feasibility_probe.py`
- `raw/bucket-scaling.json`
- `raw/opt02_bucket_scaling.py`
- `raw/opt02-service-parity.json`
- `raw/opt02_service_parity.py`
- `raw/opt02-fresh-semantic-failure.json`
- `raw/opt02-mask-reuse.json`
- `raw/opt02_mask_reuse_probe.py`

## Routing

Do not revisit this exact bounded StaticCache graph design without a new numerical-equivalence hypothesis and a preregistered DynamicCache reference check across bucket lengths.

Continue with:

1. `OPT-03` for exact incremental text streaming if CPU and SSE overhead are measurable.
2. `OPT-04` for a decode-specialized attention backend that can preserve the production cache semantics while reducing target decode cost.
3. `OPT-09` for long-context source-prefill latency.
