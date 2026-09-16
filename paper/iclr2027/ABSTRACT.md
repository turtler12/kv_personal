# ICLR 2027 Abstract Draft

## Working title

**Cross-Model KV-Cache Transfer: When Representation Alignment Fails to Preserve Generation**

## Abstract

Transferring key-value (KV) caches between language models could avoid repeated prefill when a serving system switches models mid-context. Yet it is unclear whether caches produced by one model contain a sufficiently compatible state for another model to continue generation faithfully, or whether favorable one-step similarity metrics predict useful end-to-end behavior. We conduct a controlled study of cross-model KV-cache transfer across Qwen3 model scales and closely related checkpoints, combining exact reinjection controls, learned linear and low-rank mappings, hidden-state restart points, causal layer interventions, rollout-aware training, task evaluation, and measured multi-GPU serving performance. Static mappings preserve substantial task accuracy and can achieve high representation cosine similarity, but these signals systematically overstate generative fidelity: for Qwen3-1.7B to 4B, the strongest static mapper reaches 0.65 next-token agreement while free generations share only 2.45 initial tokens on average. An exact hidden-state oracle recovers 89.1% of the KL gap at an early restart boundary, whereas a learned bridge with approximately 0.99 held-out cosine similarity worsens rollout fidelity, isolating the bridge objective rather than cache plumbing as the bottleneck. At larger scale, mapped-cache speculative proposals show strong approximate-verifier acceptance but do not yield an end-to-end latency improvement; an exact same-geometry 8K setting is likewise slower than native inference. In contrast, a conventional 8B-to-32B speculative-decoding control preserves exact outputs and achieves a 1.217x geometric-mean speedup, establishing that the serving stack can realize gains when proposal quality and runtime integration align. These results identify rollout fidelity, native-target acceptance, and end-to-end latency as necessary evaluation axes, establish causal diagnostics for separating representation, objective, and systems failures, and define the conditions under which cross-model cache reuse remains promising.

## Claim boundaries to preserve

- Do not claim that KV transfer improves end-to-end latency.
- Distinguish approximate mapped-verifier acceptance from native-target acceptance.
- Present conventional speculative decoding only as a systems control, not as the proposed KV-transfer method.
- Treat 0.99 cosine as evidence that representation similarity is an insufficient selection objective.
- Report the exact model/checkpoint and quantization configuration beside every speedup.
