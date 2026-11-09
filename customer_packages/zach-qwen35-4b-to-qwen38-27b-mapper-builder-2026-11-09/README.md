# Qwen3.5 4B to customer Qwen3.8 27B mapper builder

This on-prem CLI validates and dynamically registers a pinned `Qwen/Qwen3.5-4B` source and a local fine-tuned Qwen3.8-27B-geometry target. It runs the repository's structured hybrid-cache stage 1 fitter, frozen receiver-policy KL stage 2 refiner, and real mapped-cache smoke validation. Stage 2 is enabled by default for `fit` and `all`.

```bash
python -m mapper_builder.cli \
  --repo-root /path/to/kv_cache \
  --target-checkpoint /models/customer-qwen38-27b \
  --canonical-tokenizer-dir /models/qwen38-pinned-tokenizer \
  --output-dir /secure/output preflight

python -m mapper_builder.cli \
  --repo-root /path/to/kv_cache \
  --target-checkpoint /models/customer-qwen38-27b \
  --canonical-tokenizer-dir /models/qwen38-pinned-tokenizer \
  --output-dir /secure/output all \
  --profile production \
  --device cuda:0 \
  --stage2-source-device cuda:0 --stage2-target-device cuda:1 \
  --source-device cuda:0 --target-device cuda:1
```

For a PEFT LoRA, pass `--adapter /models/customer-adapter` and point `--target-checkpoint` at its local/base Qwen3.8-27B checkpoint. The adapter is merged in memory and the generated mapper is fingerprint-bound to that adapter. Always pass `--canonical-tokenizer-dir` containing the pinned Qwen3.8-27B tokenizer files. Their hard-coded SHA-256 digests are verified and any target tokenizer mismatch fails closed.

Outputs are hashes, metadata, logs, the mapper safetensors, and validation results. Checkpoint tensors are never copied into reports. Put global options before the command name. Use `--offline` when all pinned source/tokenizer assets are already cached.
