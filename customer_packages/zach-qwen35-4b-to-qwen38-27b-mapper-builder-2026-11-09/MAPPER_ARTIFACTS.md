# Mapper artifacts

## Required production initializer

The recommended `generic-warm-start` profile warm-starts from the validated general Qwen3.5-4B to Qwen3.8-27B SlotMap.

- Filename: `map.safetensors`
- Size: `30,750,624,168` bytes
- SHA-256: `18f40f9e35d49b1bcc26e418a4306a49067639d58341c04140232628efcc2c28`
- KVT format: `kvt-slotmap-v1`
- KVT digest: `3b5ecb09a147fd9b`
- R2 object: `onetriangle-research/customer-delivery/zach-qwen35-4b-to-qwen38-27b/2026-11-09/general-initializer/map.safetensors`
- Customer mount: set `SLOTMAP_DIR` to the directory containing the file

Verify it before use:

```bash
echo "18f40f9e35d49b1bcc26e418a4306a49067639d58341c04140232628efcc2c28  ${SLOTMAP_DIR}/map.safetensors" | sha256sum -c -
```

## Validated refined demonstration mapper

The release also records the mapper refined against our synthetic rank-8 LoRA test target.

- Size: `30,750,624,144` bytes
- SHA-256: `2abdfdc788d2d80dedbb6f5bab35bc7fe5aeece8b02f13652326b354a4e8922d`
- KVT digest: `fff2194e5d28bfe0`
- R2 object: `onetriangle-research/customer-delivery/zach-qwen35-4b-to-qwen38-27b/2026-11-09/validated-lora-demo/map.safetensors`

This demonstration mapper proves the warm-start workflow, but it is bound to that test target. Do not use it as the final mapper for an unrelated customer checkpoint. Zach should warm-start from the general mapper and refine against his own base-plus-LoRA or materialized fine-tuned target.

The R2 paths are delivery objects, not public URLs. Use an authorized S3/R2 client or a time-limited presigned URL. Do not put permanent R2 credentials in `.env`, the container image, or Git.
