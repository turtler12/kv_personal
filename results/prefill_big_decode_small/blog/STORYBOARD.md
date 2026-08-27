# Blog storyboard: large prefill, small decode

## Thesis

The positive, evidence-grounded story is that the serving architecture worked on its core systems objective: a Qwen3-32B prefill could hand off to Qwen3-8B decoding, retain 8B-class decode throughput, use less active GPU compute than staying on 32B, and recover most of the 8B-to-32B multiple-choice quality gap under the unified residual-v2 scorer.

## Recommended narrative order

1. **Open with the intuition.** Use the 32B model once for a richer representation of the prefix, translate its KV cache, then let 8B generate every continuation token at small-model speed.
2. **Show the three wins together.** `combined_outcomes.png` presents the paired quality lift over native 8B alongside the 16K decode-speed and active-compute advantages over native 32B.
3. **Provide the requested quality overview.** Use `quality_accuracy.png` as an illustrative orientation, while retaining its visible note that the native-8B bar comes from the original scorer and the other bars come from the residual-v2 scorer.
4. **Show the full serving curves.** `decode_throughput.png` shows 46.8–48.0 tokens/s after handoff, and `active_compute.png` shows 14–35% lower active GPU-seconds than native 32B across 1K–16K prefixes.
5. **Explain why the transfer works at all.** `tensor_distances.png` shows that ridge mapping reduced key NRMSE by 72.6% and raised key cosine from approximately zero to 0.941, while also materially improving values.
6. **Show what the residual learned differently.** The paired slope view in `residual_teacher_kl.png` makes the consistent 21–26% teacher-KL reduction visible as four downward-moving frozen windows, including two 1,024-token confirmations.
7. **Close with potential applications and boundaries.** Point to long-context copilots, retrieval synthesis, agents, report/code generation, and disaggregated inference without claiming that long-context fidelity is solved.

## Claim language to use

- “The method preserved 8B-class decode speed after a 32B prefill.”
- “The method used less active GPU compute than native 32B for the measured requests.”
- “Under the unified residual-v2 multiple-choice scorer, ridge transfer recovered 75–88% of the native 8B-to-32B quality gap.”
- “The learned map strongly aligned keys, and the residual consistently improved teacher KL.”

## Claim language to avoid

- Do not say the method beat native 8B on end-to-end latency, because cold TTFT was slower.
- Do not present `quality_accuracy.png` as a paired comparison, because it intentionally combines two scoring pipelines.
- Do not claim general long-context quality was solved, because mapped-cache RULER retrieval failed and the full acceptance campaign did not pass.
- Do not claim the residual improved direct tensor reconstruction materially, because its key and value NRMSE changes were about 0.01%.

The strongest defensible framing is: **the systems architecture and key-space mapping worked, the paired multiple-choice results were promising, and the remaining challenge is value-space and long-context behavioral fidelity.**
