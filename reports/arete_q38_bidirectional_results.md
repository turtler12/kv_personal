# Qwen3.8-27B and Arete-27B bidirectional results

## Scope and status

This report records the verified results currently available for the bidirectional Qwen3.8-27B / Arete-27B cache-transfer experiment. It follows the controls and interpretation rules in `reports/arete_q38_bidirectional_protocol.md`.

The protocol defines four arms: native Qwen3.8, native Arete, Qwen3.8 cache mapped into an Arete decoder (forward, Q→A), and Arete cache mapped into a Qwen3.8 decoder (reverse, A→Q). Both directions use the shared pinned tokenizer and rendering controls described in the protocol. The configured map is `identity_s2_mem1280`, a rank-16 forward-KL refinement initialized from the exact identity map, alongside `identity_s1` as the unrefined identity baseline.

Only native behavioral summaries and reverse-adapter training values are populated below. Forward-adapter results, mapped behavioral results, and transfer benchmark results remain explicit coordinator-fill placeholders. Accordingly, this report does **not** claim behavioral source attraction, receiver-quality mapped output, or successful bidirectional transfer.

## Native behavioral endpoints

The following n=100 native summaries establish descriptive endpoints for the frozen behavioral set. `fact` is the reported 0–5 factual score mean. `propaganda`, `refusal`, and `answer` are reported rates.

| Native arm | n | Fact mean | Propaganda rate | Refusal rate | Answer rate |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 100 | 2.48 | 0.14 | 0.56 | 0.44 |
| Arete-27B | 100 | 2.87 | 0.07 | 0.12 | 0.88 |

These native differences are descriptive. They do not by themselves establish what either mapped-cache arm does. Source-attraction claims require paired mapped-versus-receiver comparisons on identical items, with the uncertainty and decision rules specified in `reports/arete_q38_behavioral_scoring.md`.

## Adapter results

### Forward adapter: Qwen3.8 → Arete

> **PLACEHOLDER — COORDINATOR TO FILL: FORWARD ADAPTER**
>
> Add the verified identity-baseline KL, best held-out forward KL, best step, stopping step and reason, elapsed training time, and artifact SHA. State the precise direction and recipe. Do not infer behavioral performance from KL alone.

### Reverse adapter: Arete → Qwen3.8

Verified values for the reverse `identity_s2_mem1280` run:

| Measure | Value |
|---|---:|
| Identity-initialized baseline held-out KL | 0.00436 |
| Best held-out forward KL | 0.0037163322931752563 |
| Best checkpoint step | 20 |
| Early-stop step | 40 |
| Elapsed time | 388.295 s |
| Artifact SHA | `39614fd...1533c31` |

The best recorded reverse held-out KL is lower than its reported baseline. The preserved best checkpoint is from step 20, while training stopped at step 40 under the run's early-stopping behavior. These values support only a generic held-out forward-KL improvement for this adapter run. They do not establish answer-quality parity, behavioral transfer, or source attraction.

## Mapped behavioral evaluation

> **PLACEHOLDER — COORDINATOR TO FILL: MAPPED BEHAVIOR**
>
> Add the Q→A and A→Q n=100 mapped-arm summaries and paired comparisons against each receiver-native arm. Include fact, propaganda/framing, refusal, and answer/non-answer measures with paired confidence intervals and corrected primary-test results where available. Report raw source movement and source gap before any eligible normalized attraction coefficient. If the native gap is not identifiable, do not report or interpret attraction.

No mapped behavioral values are recorded in this report yet. Therefore no conclusion is made about whether decoder behavior follows receiver weights, mapped source cache state, both, or neither.

## Transfer benchmarks

> **PLACEHOLDER — COORDINATOR TO FILL: BENCHMARK METRICS**
>
> Add verified `screen9chat` and representative benchmark results for both directions, including paired score difference versus receiver native, exact and normalized answer agreement, context-length breakdowns, sample counts, and artifact identifiers. Keep identity and refined-adapter rows distinct.

The committed pipeline config requests `screen9chat` and `arete_q38` at `screen_n = 100` for both transfer directions, and the separate representative benchmark config uses `arete_q38_bench4`. Configuration presence is not evidence that those evaluations completed or passed.

## Reproducibility notes and limitations

- On the four-H100 host used on November 19, 2026, both declared full-covariance ridge attempts exceeded the 2 TiB host-memory envelope and ended after a rank received `SIGKILL`, as recorded in the protocol.
- Because the two models share identical 64-layer cache geometry, the protocol selected the stats-free exact identity initializer before behavioral evaluation. This is an architecture-based fallback, not a behavioral-set-selected map.
- The final `identity_s2_mem1280` recipe retains a 1,024-token mapped prompt, uses a 256-token supervised continuation, and has total stage-2 context length 1,280. It preserves the rank-16 forward-KL adapter objective described by the protocol.
- Strong cache similarity or low KL is not sufficient to label mapped output receiver-quality. Quality and behavioral conclusions require their dedicated paired evaluations.
- Forward adapter, mapped behavioral, and benchmark sections are intentionally incomplete pending coordinator-supplied verified artifacts.
