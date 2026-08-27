# Blog storyboard: large prefill, small decode

## Thesis

The positive, evidence-grounded story is that the serving architecture worked on its core systems objective: a Qwen3-32B prefill could hand off to Qwen3-8B decoding, retain 8B-class decode throughput, use less active GPU compute than staying on 32B, and recover most of the 8B-to-32B multiple-choice quality gap under the unified residual-v2 scorer.

## Recommended narrative order

1. **Open with the requested quality visual.** Use `quality_accuracy.png` as an illustrative overview, while retaining its visible note that the native-8B bar comes from the original scorer and the other bars come from the residual-v2 scorer.
2. **Ground the quality claim in one paired scorer.** `quality_gap_recovery.png` shows that ridge transfer recovered 88.2% of the HellaSwag gap and 75.0% of the PIQA gap between native 8B and native 32B, reaching 86.2% and 90.6% accuracy with gains over native 8B of +4.5 points (95% CI +2.2 to +6.8) and +3.3 points (95% CI +1.1 to +5.6), respectively.
3. **Show the main serving win.** `decode_throughput.png` shows 46.8–48.0 tokens/s after handoff, essentially native-8B speed and 68–94% faster than native 32B.
4. **Show the compute win.** `active_compute.png` shows 14–35% lower active GPU-seconds than native 32B across 1K–16K prefixes.
5. **Combine both systems benefits in one headline.** `performance_frontier_16k.png` shows that at 16K the mapped path delivered 1.94× native-32B decode throughput with 14% less active compute.
6. **Explain why the transfer works at all.** `tensor_distances.png` shows that ridge mapping reduced key NRMSE by 72.6% and raised key cosine from approximately zero to 0.941, while also materially improving values.
7. **Show what the residual learned.** `residual_teacher_kl.png` shows a consistent 21–26% teacher-KL reduction on frozen windows, including two 1,024-token confirmations.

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
