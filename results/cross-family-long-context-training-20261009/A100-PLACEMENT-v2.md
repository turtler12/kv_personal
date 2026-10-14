# Prospective A100 receiver placement amendment

This is a runtime memory repair for the new training-length comparison. It is
fixed before scientific training, development or final outcomes. The original
A100 plan and every failed source/output remain unchanged.

GPU0 continues to hold Llama3.1-8B and the mapper. Qwen2.5-72B uses GPUs1–7
with contiguous layer counts10/12/12/12/12/11/11 instead of12/12/12/11/11/11/11.
Layer ranges are0–9,10–21,22–33,34–45,46–57,58–68 and69–79. Embeddings stay
onGPU1; final norm and LM head stay onGPU7. All future training arms, untouched
parent reference, transfer paths, native baselines and controls must use this
same map. Transfer occupies8A100s; native Qwen occupies7A100s.

The allocator-only public diagnostic passed all four48K native captures and
failed64K on the embedding GPU. The failed allocation requested3.61GiB with
3.48GiB free and325MiB reserved but unused. Moving two layers away from that
GPU reduces its weights plus64K KV by approximately3.77GiB. This arithmetic is
a capacity hypothesis; only actual full-model captures and backward/AdamW
measurements establish fit.

No model operation, weight, loss, optimizer, token budget, fact distribution or
YaRN configuration changes. Qwen uses its original MLP forward. BF16 reduced
precision reductions retain the original True setting. The expandable allocator
is enabled before CUDA. The two attempted MLP-chunk numerical qualifications
failed and do not admit any scientific run; neither wrapper is in this runtime.

Runtime-v5 SHA256:
`9e75c38d270d1cad68598181f56c5fefc2f7b98772d8d9706aea630e930244ba`.
Public native probe source manifest:
`3d3a330d7f441c215a40cd717fa19176252d1532242e3cd3fb20f49549ef2cdb`.
Read the latest CONTINUATION.md for actual process and completion evidence.
A native-capture pass alone is insufficient; the complete five-budget capacity
ladder with resident AdamW moments is still required before training.
