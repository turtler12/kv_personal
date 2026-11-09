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
