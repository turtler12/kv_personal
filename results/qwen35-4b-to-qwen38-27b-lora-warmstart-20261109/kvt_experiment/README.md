# Real KVT SlotMap warm-start experiment

This directory contains the isolated configuration and patch used to test a real
Qwen3.5-4B -> task-fine-tuned Qwen3.8-27B mapper with the production Lily KVT
`kvt-slotmap-v1` implementation.

The experiment compares:

1. the deployed general mapper unchanged,
2. the deployed general mapper refined by KVT stage 2 on target-specific traces,
3. a mapper fitted from scratch with the same recipe and optimization budget.

Production services and `/home/ubuntu/kv_lily` are not modified. The patch is
applied only to `/home/ubuntu/qwen27b-lora-experiment/kv_lily_exp`.
