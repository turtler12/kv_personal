# Frozen MuSiQue multi-hop result

**Decision: `native-gate-failed-no-mapped`.** Native 32B minus native 8B is **-21.5 Answer F1 points**. This fails the preregistered 5-point native headroom gate, so no mapped arm is reported or authorized.

**Interpretation caveat:** the frozen concise-answer metric penalizes verbosity. Native 8B's median parsed final answer was 2 normalized tokens, versus 29 for native 32B. This native preflight does not establish blanket reasoning inferiority; it shows that 32B under this fixed sampled prompt and answer format scored worse on this concise-answer metric.

## Answer quality

| Arm | F1 | EM | EOS | Length stops | Parse failures | Median generated tokens | Rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native 8B | 47.9 | 40.6 | 61 | 3 | 3 | 940 | 64 |
| Native 32B | 26.4 | 14.1 | 64 | 0 | 0 | 690 | 64 |
| Native 32B · no passages | 14.0 | 3.1 | 64 | 0 | 0 | 707 | 64 |

### Quality by hop count

| Arm | Hops | F1 | EM | Rows |
| --- | ---: | ---: | ---: | ---: |
| Native 8B | 2 | 51.9 | 50.0 | 22 |
| Native 8B | 3 | 51.9 | 42.9 | 21 |
| Native 8B | 4 | 39.6 | 28.6 | 21 |
| Native 32B | 2 | 32.5 | 13.6 | 22 |
| Native 32B | 3 | 18.1 | 9.5 | 21 |
| Native 32B | 4 | 28.5 | 19.0 | 21 |
| Native 32B · no passages | 2 | 15.8 | 0.0 | 22 |
| Native 32B · no passages | 3 | 3.0 | 0.0 | 21 |
| Native 32B · no passages | 4 | 23.0 | 9.5 | 21 |

Native 32B with the frozen passages exceeds the same model without passages by **+12.4 F1 points**. This paired control describes document gain beyond model prior knowledge; it has no acceptance threshold.

![Answer quality](musique-answer-quality.png)

![Paired quality](musique-paired-quality.png)

![Completion](musique-completion.png)

![First-token timing](musique-first-token-timing.png)

First-token values are descriptive measurements only. The no-passage control ran on a separate single GPU while the with-passage 32B receiver was sharded, so these values support no cross-arm speed, throughput, cost, or isolated-latency claim.

## Integrity and scope

- Exact frozen coverage: 64 development cases × 3 arm(s), with 22 two-hop, 21 three-hop, and 21 four-hop cases.
- Frozen selection semantic SHA-256: `bcfa22ab6042fcf2f2a313e5aa6f4ef1249f792c9e3af20960c8a2e8162b441d`.
- Native artifact SHA-256: `89baa21fe53fba0be9930b9e098a4fbd5b891f7bc8bb306bf6ae45d396042ac0`.
- Mapped artifact SHA-256: `not run`.
- No-passage control SHA-256: `d4dccbaabd7fcec73694335dec7bbdfec195715e7383e87c739ca13faa1eae09`.
- Every stored answer was independently rescored from the parsed final answer and frozen references. Prefix, suffix, sampling, model, mapper, forward-position, and preparation evidence was checked before plotting.
- This is a small frozen MuSiQue development diagnostic. It does not access sealed test data, establish broad usefulness, or support a product-quality claim.
