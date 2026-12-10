# Compact-grid speed: measured reference path

These measurements use the original token IDs, a deterministic opening plus the last eight tokens of every 64-token document block, and a fixed 1,024-token native document tail. The remaining generation-boundary token also runs natively. No content selector is used. The retained Small tokens occupy consecutive physical positions.

## Measured results

DeepSeek, eight H100s, three distinct matched prompts per length. Every native control recomputes its entire input; prefix caching is disabled. The transfer clock includes grid construction, buffers, model calls, copies, mapping, and the first target token. Model startup and the prompt-independent vocabulary table are excluded.

| Route | 65,536 tokens | 131,072 tokens |
|---|---:|---:|
| Tuned native Small, fresh controls | 1.8848 s | 4.6683 s |
| Compact Small, no learned correction | 0.4039 s | 0.7267 s |
| True Mini features + learned V correction | 2.4000 s | 4.5328 s |
| True Mini features + query-trained K/V correction | 2.6263 s | 4.3355 s |
| Distilled vocabulary features + learned V correction | 0.9418 s | 1.9162 s |

The distilled route is **2.00× / 2.44×** faster than those fresh native controls. It executes zero live Mini transformer layers and is a separate quality candidate. The true-Mini routes have not reached 3×. This report makes no answer-quality claim.

At 262,144 tokens, a single distilled request completed in **3.5829 s**, versus **12.0809 s** for the exact-input native control: **3.37×, n=1 feasibility**. This is not a repeated median. The first full-native attempt failed before loading a model because its input fixture used `uid` instead of `id`; the unchanged-token correction subsequently completed in a separate bounded lease. First-use grid/control measurements are retained separately, including compilation/allocation costs. Native runtime receives a 128-token warmup; the distilled arm follows the compact controls, so these single-trial initialization conditions are not identical.

## Validation and next implementation

- Raw Mini feature capture matches a complete six-visit Mini forward at all original positions for 2,049, 16,385, and 65,535 tokens, including a one-token final chunk. Only global-5 K/V and paired normalized input embeddings are consumed; global-5 attention/FFN is skipped.
- Each of the three learned routes matches all **2,304 receiver tensors on each of two frozen QuALITY prompts**, including local and convolution states. Vocabulary lookup also matches native paired embeddings.
- Exact checkpoint index prefixes: true V-only `72412f99`, query-true `1a483ad9`, distilled `1e2b69f8`, projection student `33d10fd8`. Full hashes and model/runtime identities are in the raw JSON.
- True Mini is currently slowed by concurrent model execution, large GPU-to-CPU feature copies, CPU projection, and CPU corrections. Distilled features remove the Mini pass but still pay CPU correction and a second receiver request.
- Separate, unpromoted helpers now provide request-bound FP32 feature pools, streamed GPU projection, and rank-sharded GPU correction. GPU arithmetic must pass its own tensor/answer gates; CPU-reference quality is not assumed to transfer.

## Artifacts

Graph: [compact-grid-speed.html](inkling/figures/compact-grid-speed.html). The adjacent JSON contains individual timings, phase breakdowns, prompt hashes, checkpoint identities, and audit results; PNG/SVG are also available.

Local raw root: `/Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb-speed/compact-grid`.

Remote raw root: `/home/ubuntu/inkling-grid-speed-20261210` on DeepSeek. R2 prefix: `onetriangle-research/inkling-2/mini-to-small/inkling-grid-speed-20261210`. Initial complete read-back verification: **2026-12-10 13:25:09 UTC**, all six archive parts passed. Later experiments require their own receipts.
