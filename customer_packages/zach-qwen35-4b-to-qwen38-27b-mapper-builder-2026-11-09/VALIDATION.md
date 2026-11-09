# Warm-start validation

Controlled experiment run on November 9, 2026 using a rank-8 LoRA fine-tune of Qwen3.8-27B and an independent 64-example evaluation set:

| Arm | Correct | Accuracy |
|---|---:|---:|
| Native fine-tuned Qwen3.8-27B | 64/64 | 100.0% |
| Unchanged validated general mapper | 42/64 | 65.625% |
| Warm-start then target-specific refinement | 50/64 | 78.125% |
| Matched scratch mapper | 1/64 | 1.5625% |

Warm-start beat the unchanged general mapper on 12 examples, lost on 4, and tied on 48. The small warm refinement used 64 training examples, 32 held-out examples, 20 steps, and two H100 GPUs. It completed in 315.131 seconds. The matched scratch workflow required 581.987 seconds for stage 1 plus 318.402 seconds for stage 2, about 900.4 seconds total.

These results validate the workflow and initializer choice for the controlled target. They do not guarantee the same accuracy or duration on a different fine-tune. The generated mapper must be validated against Zach's actual checkpoint and representative prompts before customer deployment.

## Customer-boundary Docker acceptance

The packaged `qwen-generic-warm-start` interface was also exercised end to end on November 9, 2026 with the real materialized fine-tuned Qwen3.8-27B target, the validated general initializer, a frozen 64-train/32-held-out marker task, and only GPUs 2 and 3. The generated plan contained exactly two weight steps, two target-trace steps, and one fit step. It contained no stage-1 stats node and reported zero paid OpenRouter rows.

The fit runner completed in 261 seconds. The full customer wrapper completed in 434.7 seconds including validation and copying the 30.75 GB stable mapper artifact. It produced `mapper.safetensors`, `mapper-record.json`, and `mapper-manifest.json`; the mapper SHA-256 was `2bcbf867e75bdcc6be62ff3500a80ea8f0abee12cd9429e94d4fd6a925bf7448`. For this deliberately short two-step smoke run, held-out selection retained the general initializer, so this acceptance validates packaging and execution rather than a quality improvement claim. GPUs 0 and 1 remained assigned to their pre-existing workloads, while GPUs 2 and 3 returned idle after completion.
