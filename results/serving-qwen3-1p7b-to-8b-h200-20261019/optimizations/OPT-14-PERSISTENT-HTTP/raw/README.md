# OPT-14 raw artifacts

## H200 origin acceptance

- `keepalive-h200-acceptance.json`: first persistent HTTP implementation;
  exact JSON/SSE and same-socket gates passed, but reused localhost p50 was
  43.26 ms.
- `keepalive-h200-acceptance-coalesced.json`: atomic SSE chunk-write build;
  correctness gates passed, but reused localhost p50 remained 42.05 ms.
- `keepalive-h200-acceptance-nodelay.json`: final `TCP_NODELAY` build;
  correctness gates passed and reused localhost p50 was 1.64 ms versus 3.54 ms
  fresh.

These three files were copied from `/opt/` on the H200 acceptance host.

## Public persistent-connection measurements

- `public_keepalive_ttft_post_1.json` through
  `public_keepalive_ttft_post_3.json`: repeated public post-promotion checks.
- `public_keepalive_ttft_proxy_clean_1.json` through
  `public_keepalive_ttft_proxy_clean_3.json`: repeated checks after returning to
  the clean managed-proxy path.

The reused p50 values remain around 270–280 ms overall, so they do not establish
a public TTFT improvement.

## Nginx upstream keepalive ABBA

- `proxy_abba_old_a1.json`, `proxy_abba_old_a2.json`: baseline nginx arms.
- `proxy_abba_new_b1.json`, `proxy_abba_new_b2.json`: nginx upstream-keepalive
  canary arms.

The pooled public medians were 273.49 ms baseline and 280.11 ms candidate. The
nginx change was rolled back.

## Final public acceptance

- `kvt_api_acceptance_final_threads1.json`: final production public API
  acceptance, including health, authentication, non-streaming JSON, streaming
  SSE, validation failures, prompt-length checks, and concurrency.
