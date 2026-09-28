# Receiver adaptation for source-only cross-family cache / latent transfer

## Recommendation

**Yes, as a distinct protocol variant:** a per-route receiver adapter can legitimately consume a donor-derived state while the receiver's *raw-text/token* input contains only the query/suffix. It is a plausible next experiment if the frozen receiver cache mapper fails. But the closest evidence, **Interlat**, is **not** a suffix-only receiver forward: it inserts processed sender hidden vectors into `inputs_embeds`, then calls the receiver base model over the complete `[receiver tokens before insertion | latent vectors | receiver tokens after insertion]` sequence. The receiver therefore computes its own K/V for every received latent slot.

This is **not** evidence that a direct donor-KV-to-target-KV map becomes faithful merely by adding LoRA. It changes the claim from *frozen-receiver cache transport* to *route-trained, source-only latent communication*. That claim remains compatible with the user's stated cache/latent communication goal, but results must be reported separately from the frozen-receiver gate.

For the present Phi bottleneck, a gated cross-attention/attention-plus-projection receiver sidecar is the better-supported first ablation. A query-side LoRA is a smaller useful ablation, but it can only change how suffix queries read the supplied state; it has no direct mechanism to repair incorrect donor-derived keys or values. Neither paper establishes the requested near-native continuation-NLL threshold for Qwen/Phi/OLMo/Granite.

## Two distinct boundaries (do not conflate them)

### A. No raw-text target prefill — Interlat satisfies this

At runtime, the donor emits a derived latent sequence; the receiver does not tokenize or embed the donor's raw source text. It may nevertheless run its transformer over those derived vectors as prefix positions and thereby generate a receiver-native cache for them. This is legitimate source-only latent communication, but it is a **latent-prefix prefill** protocol.

### B. No target transformer prefix computation — the cache-prefill objective

For the stricter objective, the donor alone encodes the source prefix and emits its cache or another derived memory. The receiver must execute transformer blocks only for query/suffix positions, using the derived memory as external K/V in a route-specific cross-attention/sidecar; it must not insert that memory as `inputs_embeds` or run its decoder blocks across it. This is the required boundary for an actual source-only foreign-KV prefill replacement.

Both variants exclude a disguised target-prefix baseline: do not construct target prefix KV offline and feed it to the module at evaluation, do not provide canonical source text/token IDs to the target, and do not make a target forward pass over the raw source prefix. Native target-prefix states may be used only as *offline training supervision* and must never be an inference input.

## Primary evidence

### Interlat: cross-family, no-raw-text latent-prefix prefill (not suffix-only foreign-KV use)

- [Interlat paper, v5 (13 Jul 2026)](https://arxiv.org/html/2511.09149) defines the receiver input as its token embeddings with transmitted sender last-layer hidden states inserted between boundary markers. The received states are processed by a **trainable lightweight self-attention and projection adapter** ([§3.1](https://arxiv.org/html/2511.09149#S3.SS1)).
- The [official implementation](https://raw.githubusercontent.com/XiaoDu-flying/Interlat/refs/heads/main/core_training/hidden_model/custom_model.py) confirms the execution boundary: it concatenates `before + marked_hidden_state + after` into `inputs_embeds` (lines 362–418), then invokes `base_model(..., inputs_embeds=inputs_embeds)` (lines 426–437). Interlat therefore makes a full receiver decoder pass over all received latent positions. It provides **no direct evidence** for a receiver that processes only suffix tokens against precomputed foreign K/V.
- The paper's cross-family condition sends Qwen2.5-7B-Instruct latents to a LLaMA3.1-8B-Base actor “without sharing parameters or tokenizer vocabularies” ([Appendix B.1](https://arxiv.org/html/2511.09149#A2.SS1.SSS1.Px7)). On ALFWorld it reports 70.95% seen / 71.39% unseen success for that Qwen-to-LLaMA condition ([Table 1](https://arxiv.org/html/2511.09149#S5.T1)). This is the closest published proof that a learned receiver can interpret a foreign-family latent channel.
- Its training objectives are useful controls: suffix/task cross-entropy, matched-versus-mismatched latent distribution separation, and output alignment to a language-plan teacher ([§3.2](https://arxiv.org/html/2511.09149#S3.SS2)). It reports a token-to-latent curriculum because direct latent interpretation is unstable.
- The paper updates the actor model with AdamW, rather than demonstrating an adapter-only frozen receiver; the official code is runnable but its README's standard example trains an integrated model. Thus it supports the *protocol feasibility*, not a guarantee that a LoRA-only Phi receiver is sufficient. [Official repository](https://github.com/XiaoDu-flying/Interlat).

### DiffMAS: LoRA can adapt a frozen backbone to a latent KV communication path, but not cross-family mapping

- [DiffMAS](https://arxiv.org/html/2604.21794) states that the language-model backbone remains frozen while lightweight LoRA adapters are optimized over a latent-KV multi-agent context, with suffix teacher-forced NLL ([Appendix C](https://arxiv.org/html/2604.21794#A3)). It uses rank-8 LoRA in its reported configuration and small task-specific datasets ([training setup](https://arxiv.org/html/2604.21794#S4.SS2)).
- This is evidence that receiver-side LoRA can learn to consume a non-text latent cache channel without changing base weights. It is **not** proof for separately pretrained families or suffix-only foreign-KV execution: the paper does not establish donor-KV translation between incompatible Qwen/Phi/OLMo/Granite cache geometries, and its downstream latent context is prefilled through the receiver computation.

## Recommended experimental boundary and controls

Treat the route adapter as an added, route-specific model component; retain a separate frozen-mapper scorecard.

1. **Adapter shape.** To preserve the strict cache-prefill objective, use explicit gated cross-attention over donor latent/KV slots, emitting a residual into each receiver **suffix** layer; do not concatenate donor vectors with `inputs_embeds`. Keep query-only LoRA as a cheaper control. Gate initialization should preserve the unconditioned/native receiver behavior at step zero.
2. **Training signal.** Optimize suffix cross-entropy and/or logit KL to a native target-prefix teacher *offline*. Include matched-vs-permuted-donor negatives, as Interlat does, so the adapter cannot win by ignoring the donor channel. Do not feed target-prefix cache/text as an adapter input during any source-only evaluation.
3. **Required ablations.** Report: frozen current mapper; sidecar with zero donor state; donor permutation/mismatched source; sidecar disabled on native receiver inputs; and native receiver with no adapter active. The last must retain its baseline quality, establishing that the normal path is unchanged.
4. **Acceptance measurement.** Evaluate source-only suffix NLL against the target's true native-prefix run on held-out natural continuations, separately from task accuracy. The existing `<= 0.02 nats` gate is far stricter than the cited task-success evidence; do not relax it based on this literature.

## Interpretation

**Plausibility: moderate for a no-raw-text latent-prefix branch; low for strict suffix-only foreign-KV prefill; evidence for the exact quality gate: low.** Interlat provides real cross-family/no-shared-tokenizer evidence for learned receiver interpretation, but explicitly does so by running the receiver over transmitted latent prefix positions. DiffMAS provides frozen-backbone LoRA evidence for latent-KV consumption. Neither source demonstrates all of: (a) receiver processing only suffix tokens against foreign precomputed K/V, (b) direct translated K/V injection, (c) a LoRA-only frozen receiver, (d) Qwen/Phi/OLMo/Granite, and (e) near-identical natural-continuation NLL. A failed larger-data frozen-mapper run would therefore justify the strict sidecar protocol only as a clearly labeled new research branch, not as literature-supported cache-prefill evidence.
