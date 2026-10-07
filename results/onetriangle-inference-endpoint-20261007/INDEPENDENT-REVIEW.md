# Independent endpoint review

The endpoint_api agent performed read-only code and raw-artifact reviews.
No material blocker remained.

- 1,024 quality rows cover all 512 frozen questions once per mode.
- Exact answer and EOS: native 494/512; mapped 498/512. Both correct 485,
  native-only 9, mapped-only 13, both wrong 5.
- All 534 successful mapped responses across quality, controls, warmups and
  timing had valid prefix/suffix token accounting and target-forward traces,
  the V4 context profile, and the approved mapper SHA-256.
- All 20 controls passed. Initial/final sessions and session-cache bytes were zero.
- Recomputed median internal first-token speedups: 2.162x, 2.440x, 2.777x at
  3,904 / 8,000 / 15,808 actual prompt tokens. All 18 measured responses correct.
- Full-response speedups: 1.422x, 1.754x, 2.219x, on a client on the GPU host.
- All seven deployed runtime/benchmark source hashes matched local files.
- The separate transport artifact supports real 200/429 overlap, 400 for missing
  context and the 18,271-token oversized request, native recovery returning 4,
  mapped recovery returning rev-7197.744, and zero retained sessions/cache bytes.
- The documented short example returned Ari Cho with mapped boundary 10+22=32.

Limits: synthetic trained-schema quality, four-document causal controls, and
three sequential timing repetitions per length using one padded test example.
No general-language equivalence, throughput, cost, or public-hosting claim.

Audited primary evidence SHA-256:
`e3533e6182bf10adfeecfd62c6e56c5dae56f346f1c7e8710c37d5725ce421b7`.
