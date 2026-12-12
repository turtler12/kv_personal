# Mapper checkpoints

| Model pair | Where to restore the trained weights |
| --- | --- |
| Inkling Mini → Small | The [baseline](https://github.com/turtler12/kv_personal/releases/tag/inkling-baseline-checkpoints-20261211) contains all 288 original maps and their indices. The [GPU variants](https://github.com/turtler12/kv_personal/releases/tag/inkling-variant-checkpoints-20261211) include lexical, attention, auxiliary, depth, and early-handoff runs. |
| GLM-4.7-Flash → GLM-5.3 | [Local checkpoint release](https://github.com/turtler12/kv_personal/releases/tag/local-mapper-checkpoints-20261211), under `glm-n1000-2026-11-06/staging/map`. |
| Llama 3.1 8B Instruct → Qwen2.5 72B Instruct | [Local checkpoint release](https://github.com/turtler12/kv_personal/releases/tag/local-mapper-checkpoints-20261211), file `llama8b-to-qwen72b-step512.pt`. |
| TinyLlama 1.1B Chat → Qwen3 4B Instruct-2507 | [Local checkpoint release](https://github.com/turtler12/kv_personal/releases/tag/local-mapper-checkpoints-20261211), under `cross-family-20260925`. |
| Qwen3 4B Instruct-2507 → Phi-3.5 Mini Instruct | [Local checkpoint release](https://github.com/turtler12/kv_personal/releases/tag/local-mapper-checkpoints-20261211), under `four-model-communication-20260926`. |
| Qwen3 1.7B → 8B | [Exact Git archive](https://github.com/turtler12/kv_personal/releases/tag/kv-recovery-archive-v1), `G2n8sup1k.safetensors` on `recovery/qwen-customer-delivery-20261108`. |
| Qwen3 8B → 32B | [Exact Git archive](https://github.com/turtler12/kv_personal/releases/tag/kv-recovery-archive-v1), `onetriangle-qwen-studio-20261003/training-v4/best.pt`. |
| Qwen3 4B → Ministral-3 14B | [Exact Git archive](https://github.com/turtler12/kv_personal/releases/tag/kv-recovery-archive-v1), `heterofold-folded.pt`. |
| Qwen3 0.6B → 1.7B | Three KV-Lingo seed checkpoints in the [exact Git archive](https://github.com/turtler12/kv_personal/releases/tag/kv-recovery-archive-v1). Earlier ridge maps are in the [GPU variants](https://github.com/turtler12/kv_personal/releases/tag/inkling-variant-checkpoints-20261211). |
| Minitron 4B → Llama 3.1 8B | [Exact Git archive](https://github.com/turtler12/kv_personal/releases/tag/kv-recovery-archive-v1), ridge k1/k2/k4 and residual checkpoints. |

Each release includes its own restore instructions. The local release manifest uses paths relative to the original `Desktop/yc` folder and accepts a filename pattern. The GPU manifests retain paths relative to the original GPU user’s home directory and accept path prefixes. The variants restore helper downloads shared baseline objects as needed. The [Plato key fits](https://github.com/turtler12/kv_personal/releases/tag/inkling-plato-key-fits-20261208) are also available separately. Restoring this run produces a tar containing all eight fitted weights and nine JSON files. The [large Git file index](large-files.tsv) identifies individual original Git objects.

The Ultravox 70B → 8B residual survives. Its required ridge mapper and full checkpoints for the Gemma → 31B, Qwen3.5 4B → Qwen3.8 27B, DeepSeek V4 Flash → Pro, and the older Llama 8B → Qwen 14B experiments were unverified in the available stores. Evaluation records and upstream base models do not establish availability of those trained mappers.

[Backup settings and instructions for new runs](BACKUPS.md)
