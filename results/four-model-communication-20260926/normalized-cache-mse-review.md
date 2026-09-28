# Normalized cache MSE review

Recorded: 2026-09-26T10:42:00Z

## Verdict

No blocker found for the actual training contract. `_NormalizedCacheMSE` is mathematically equivalent to the previous `((predicted - target) / adapter.y_scale).square().mean()` objective and its integration leaves the CE, KL, MSE weights, token labels, and optimizer path unchanged.

## Findings

- **Math:** Forward accumulates `sum(((predicted-target)/scale)^2)` one layer at a time and divides by the total element count. Backward returns `grad_output * 2 * (predicted-target) / (N * scale^2)` for `predicted`, which is the exact derivative of the prior expression.
- **Gradient ownership:** The function rejects trainable `target` or `scale`, returns `None` for both gradients, and returns the sole tensor gradient for `predicted`. This matches the frozen target model and fixed adapter normalization-buffer contract.
- **Dtype/device:** Shape, floating dtype, exact dtype equality, and device equality are checked before computation. In `train_adapter`, adapter output, captured/online target, and `y_scale` are float32; online target supervision deliberately quantizes native content to model dtype and converts it back to float32, matching stored capture behavior.
- **Memory:** Forward owns only one `[tokens,width]` work tensor instead of materializing a full normalized-error activation for autograd. It saves `predicted`, `target`, and broadcast `scale` for first-order backward; `predicted` is already part of the receiver/cache graph and `target` is already live through the training step. Backward necessarily materializes one full predicted-gradient tensor.
- **Lifetime:** Resume checkpoint payload `saved` is deleted after all required parent mode, migration, identity, and seen-set provenance is extracted. `load_state_dict` has already copied checkpoint tensors into the adapter, so this does not invalidate model parameters. Per-step tensors, including the MSE graph, target, predicted cache, and receiver output, are deleted after backward/optimizer/record extraction.
- **Objective continuity:** A prior frozen execution copy uses the direct normalized-MSE expression at `mps-qwen-phi-train-v3/execution-mesh_campaign.py:641`; the new call at `mesh_campaign.py:1046` computes the same scalar and gradient. Layer-wise reduction can differ by normal float32 summation-order rounding, but does not change the objective.

## Verification

- `pytest -q research/tests/real_kv_transfer/test_mesh_campaign.py -k 'normalized_cache_mse'` -> `3 passed, 16 deselected`.
- A `saved_tensors_hooks` probe observed exactly three saved tensors: float32 `predicted [3,5,7]`, frozen float32 `target [3,5,7]`, and frozen float32 `scale [3,1,7]`. Backward produced a finite predicted gradient and no target/scale gradients.
- Existing focused tests compare float32/float64 values and gradients to the direct reference formula and run `torch.autograd.gradcheck`.

## Non-blocking limit

The custom backward is designed for ordinary first-order training. Higher-order differentiation is outside this campaign's training contract and is not covered by the implementation or tests.
