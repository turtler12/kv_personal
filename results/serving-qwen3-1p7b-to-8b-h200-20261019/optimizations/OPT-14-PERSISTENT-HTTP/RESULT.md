# OPT-14 result: persistent HTTP transport

Status: **PROMOTED**, with nginx upstream keepalive **ROLLED BACK**  
Date: 2026-10-21 PDT, 2026-10-22 UTC  
Acceptance hardware: NVIDIA H200

## Decision

Promote the origin-server persistent HTTP implementation. JSON and SSE outputs
remained exact, same-socket persistence passed, and `TCP_NODELAY` removed a severe
localhost delayed-ACK penalty. Public acceptance passed.

Do not claim a current public TTFT improvement. Reused requests through the
managed public proxy remained around 270–280 ms. The independent nginx upstream
keepalive canary was rolled back because its local nginx improvement did not
survive public ABBA.

## Implementation commits

| Commit | Change |
|---|---|
| `c37bb9fc` | Enable HTTP/1.1 persistence: JSON uses `Content-Length`; SSE uses chunked transfer framing and a terminating zero-length chunk. |
| `cf1ffa8a` | Coalesce each SSE chunk header, event payload, and trailing CRLF into one atomic `wfile.write`. |
| `5e9ca921` | Set `TCP_NODELAY` on every accepted server socket. |

The transport changes do not alter model execution, token generation, mapper
behavior, or response schemas.

## H200 acceptance

All three H200 acceptance artifacts report:

- exact JSON responses: `json_equal: true`
- exact streaming responses: `stream_equal: true`
- 10 persistent JSON requests on one socket
- 10 persistent streaming requests on one socket
- `single_socket: true`
- preserved 400 responses for malformed requests and wrong models

The initial and coalesced implementations exposed the same localhost transport
pathology: reused p50 was approximately 42–43 ms. With `TCP_NODELAY`, reused p50
fell to **1.64 ms**, versus **3.54 ms** for fresh candidate connections.

| H200 stage | Fresh candidate p50 | Reused candidate p50 | Result |
|---|---:|---:|---|
| initial persistence | 4.18 ms | 43.26 ms | delayed-ACK regression |
| atomic chunk write | 3.56 ms | 42.05 ms | regression remained |
| plus `TCP_NODELAY` | 3.54 ms | **1.64 ms** | persistence behaves as intended |

The direct canary on port 8004 could not be measured externally because that
port was unreachable through the RunPod firewall.

## Public managed-proxy measurements

Repeated post-promotion and clean-proxy measurements showed that a public
connection could remain reusable, but reused TTFT p50 stayed in the existing
approximately 270–280 ms range. The collected run-level reused p50 values span
267.47–297.18 ms, with most runs near 270–273 ms. This is correctness and
transport acceptance, not evidence of a public latency win.

## Nginx upstream keepalive canary

Adding nginx upstream keepalive improved the local-nginx measurement from
**77.09 ms to 49.80 ms**. The public ABBA result went the other direction:

| Public ABBA arm | Pooled reused TTFT median |
|---|---:|
| baseline nginx | **273.49 ms** |
| upstream-keepalive candidate | 280.11 ms |

The nginx configuration change was therefore rolled back. The origin transport
implementation remained promoted.

## Production disposition

Production includes commits `c37bb9fc`, `cf1ffa8a`, and `5e9ca921`. The final
public API acceptance passed authenticated JSON and SSE requests, expected auth
and validation failures, prompt-length checks, and concurrency checks. Only the
nginx upstream keepalive canary was reverted.

## Evidence

The copied artifacts and their roles are indexed in `raw/README.md`.
