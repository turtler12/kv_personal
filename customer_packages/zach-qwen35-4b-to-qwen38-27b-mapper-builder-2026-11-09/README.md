# Qwen3.5 4B to customer Qwen3.8 27B mapper builder

This thin on-prem CLI validates and dynamically registers a pinned `Qwen/Qwen3.5-4B` source and a local Qwen3.8-27B-geometry target, then executes the repository's canonical `tools/fit_qwen35_stage1.py` and `tools/qwen35_smoke.py` paths.

```bash
python -m mapper_builder.cli \
  --repo-root /path/to/kv_cache \
  --target-checkpoint /models/customer-qwen38-27b \
  --output-dir /secure/output preflight

python -m mapper_builder.cli \
  --repo-root /path/to/kv_cache \
  --target-checkpoint /models/customer-qwen38-27b \
  --output-dir /secure/output all \
  --device cuda:0 --source-device cuda:0 --target-device cuda:1
```

For a PEFT LoRA, pass `--adapter /models/customer-adapter` and point `--target-checkpoint` at its local/base Qwen3.8-27B checkpoint. If the target directory contains tokenizer files, pass `--canonical-tokenizer-dir` containing the pinned Qwen3.8-27B tokenizer files. A mismatch fails closed.

Outputs are hashes, metadata, logs, the mapper safetensors, and validation results. Checkpoint tensors are never copied into reports. Put global options before the command name. Use `--offline` when all pinned source/tokenizer assets are already cached.
