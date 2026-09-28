# Upstream source-only cross-family check (2026-09-26)

## Result

No qualifying upstream public implementation or checkpoint was found **in the inspected sources** that establishes the required path: source model builds a prefix cache, a separately pretrained receiver consumes a complete translated receiver cache plus suffix/query tokens, and no receiver prefix prefill/replay occurs.  The inspected released checkpoints do not cover Qwen3, Phi3, OLMo2, and Granite, or a proven pair from that roster.

## Released runnable code / checkpoints examined

### C2C (`thu-nics/C2C`): runnable, but disqualified as source-only baseline

- Official repository: <https://github.com/thu-nics/C2C>
- Published fusers: <https://huggingface.co/nics-efc/C2C_Fuser>
- The repository has a runnable inference example and published fusers only for Qwen3 receivers with Qwen2.5, Llama-3.2, or Qwen3 sharers.  It has no Phi3, OLMo2, or Granite checkpoint.
- Its `RosettaModel` runs the same `input_ids` through the receiver and source and **fuses with the receiver cache**.  The upstream README describes the projector as `forward(source_kv, target_kv)` and feeds `input_ids` into `generate`; it therefore cannot be used as a no-receiver-prefix-prefill comparison.
- It is a legitimate remote-GPU reproducibility baseline only on its public model pairs and public prompts.  It would test C2C-style cache enrichment, not the project acceptance criterion.  A private prefix must not be sent to any remote runner.

### AVP / "Rosetta Stone" (`VectorArc/avp-python`): public source-only *latent-message* demo, not a cache translator

- Repository: <https://github.com/VectorArc/avp-python>
- Cross-model example: Qwen2.5-7B -> Llama-3.2-3B, with a short receiver prompt and `cross_model=True`; it claims no training.
- The implementation does not translate source K/V tensors to a receiver K/V cache.  Its cross-family path takes a source hidden state, scores only shared vocabulary tokens, and produces one target **input embedding** (`vocab_overlap_projection`), using at least 100 shared tokenizer strings.  See source: <https://raw.githubusercontent.com/VectorArc/avp-python/main/src/avp/rosetta/project.py> and <https://raw.githubusercontent.com/VectorArc/avp-python/main/src/avp/rosetta/calibrate.py>.
- The project’s own quality gate says the single-embedding route degrades substantially after 300 source tokens: <https://raw.githubusercontent.com/VectorArc/avp-python/main/src/avp/rosetta/quality.py>.  It has no pretrained learned translators, no reported continuation-NLL reconstruction, and no public Phi3/OLMo2/Granite result.
- It is runnable without uploading private source only with public/synthetic prompts.  It could be an exploratory latent-message baseline, but is not an independent baseline for prefix-KV transfer or the `NLL delta <= 0.02` gate.

## Not released for this purpose

- MoT (<https://arxiv.org/html/2607.28979>) has no linked upstream implementation/checkpoint in the paper record.  More importantly, its published method requires target-side context replay: Appendix C.4 explicitly passes context through the target again, and uses native target cache outside the translated layers.  It violates the no-target-prefix-replay condition.
- LCF (<https://arxiv.org/html/2605.22863>) is a receiver-cache residual fuser; the paper says it requires the receiver to process the shared prompt.  No public implementation/checkpoint for a source-only translated target cache was found.

## Reusable decision

Within this focused inspection, there is no legitimate external drop-in baseline for the current source-only acceptance claim.  C2C is the only maintained upstream code plus learned checkpoints worth reproducing, but label any such run **receiver-prefill cache fusion** and keep it outside the primary acceptance table.  AVP is the only public runnable code located that omits the receiver's source prefix, but it transfers a compressed vocabulary-mediated hidden-state message rather than a K/V cache and has no qualifying roster evidence.
