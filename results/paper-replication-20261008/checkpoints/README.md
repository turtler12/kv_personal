# Trained translator checkpoints

`heterofold-folded.pt` is the selected epoch-4 HeteroFold inference checkpoint for Qwen3-4B → Ministral-3-14B-Instruct-2512-BF16. It contains 40 key maps and 40 value maps, with rank-16 corrections folded into fixed affine transforms. Model weights and optimizer state are not included. Its file SHA-256 is `7312f6b3ae69139260d345536e36d423439c088d76c3bcf868d0ed0a5d126c0c` (1,007,414,813 bytes).

The local copy exactly matches the completed remote checkpoint. All map tensors were loaded on CPU and verified finite and detached. `heterofold-folded.manifest.json` records geometry, dtype, model provenance, and verification. The source model revision is `1cfa9a7208912126459214e8b04321603b3df60c`; the receiver revision is `62fe147ff09274aafff903249ac86f3e6c827a85`.

The master checkpoint stores FP32 parameters. `benchmark_qa.py run --map-runtime receiver-bf16` casts them once to BF16 on the receiver GPU through `benchmark_latency.FoldedBatchMapper`. The timing harness uses the same mapper implementation. The FP32 reference quality runner remains separately available.

Benchmark identity checks include the original model paths and file metadata. The verified runs use the pinned model snapshots on `ubuntu@68.209.73.165`; retain their frozen specifications and runtime when resuming. The local checkpoint preserves its original training identity. The larger optimizer and capture artifacts remain on the experiment host.

## KV-Lingo

`kvlingo-seed42.pt`, `kvlingo-seed43.pt`, and `kvlingo-seed44.pt` contain the completed 5,000-update Qwen3-0.6B → Qwen3-1.7B translators and optimizer/RNG/stream state. All three copies match the checkpoint identities used in their complete ARC evaluations.

- Seed 42: SHA-256 `ff63a5e8957eab15582d180b55c974acb5f2cf664be1dcff60619f2495c2fef9`; 704,755,451 bytes.
- Seed 43: SHA-256 `a0d86a492ac4c79b2352e7149ea0ad9c070532e6079df4cc28f5beb371066b3c`; 704,755,515 bytes.
- Seed 44: SHA-256 `23776d6da6635508e94e3ca7e43ec91baa64839e547b26bec728415f6ce5055b`; 704,755,515 bytes.

Use `research/paper_replication/kvlingo.py` at the recorded immutable identity to load the translator. The source revision is `c1899de289a04d12100db370d81485cdf75e47ca`; the receiver revision is `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. The native model weights are separate pinned public downloads. Each seed directory contains a `local-verification.json` binding its checkpoint to the frozen training data, 64-example validation/held-out controls, and all 1,172 ARC predictions. All three checkpoints and the aggregate were independently verified; the final collection receipt is `../kvlingo-completion-v001/receipt.json`.
