# Memory3 autograd separation design review

## Recommendation

Use a **two-graph, two-backward first-query schedule**. On query zero, run the existing online teacher once, build one adapter graph solely for normalized cache MSE, backpropagate `mse_weight * mse`, destroy the MSE prediction, target, and graph, then rebuild `map_content` and perform the unchanged recipient CE/KL forward and backward. Queries one through seven retain their current recipient-only behavior. Keep one optimizer zero, one gradient clip, and one optimizer step per prefix.

This is the smallest change that directly separates the two full-width backward paths implicated by the failure. It changes training orchestration only. It does not change `DirectedAdapter`, cache geometry, source-only inference, receiver forwarding, transport, protocol v2, model weights, data, query schedule, objective weights, or promotion gates. A custom decoder backward or token-chunked decoder is not justified before this bounded schedule is tested on the failed-shape probe.

The reviewed implementation follows this recommendation without a material deviation. Campaign SHA256 `c9dfb8e74fd0d99c6e340918e82acf3003cc4e42c9160aeee74a6a7be64a496f` adds only a short-lived `backward_prefix_mse` graph, loop reordering, and compact phase diagnostics. It materializes the detached MSE scalar on the host immediately after the split backward, which establishes MPS completion before native-target aliases are cleared and the recipient graph is queued. `query_start` and `prefix_mse_backward_complete` events make a future failure's query and phase observable. Test SHA256 `e317fcb79619d5299cf85a4ee810715960f52451e70e170161c8eb454cef67e0` compares all PositionAwareAdapter gradients, the global clip norm, and post-AdamW parameters against the old joint graph for one and three queries through a real tiny receiver. It also proves the target alias dies before recipient graph construction and rejects nonfinite MSE before backward. No correctness blocker was found.

The failed memory2 run remains failed evidence. It completed 973 optimizer updates and then wrote [`FAILED.json`](mps-qwen-phi-train-multiquery-v1-memory2/FAILED.json); it must not provide a restart checkpoint or quality evidence. Any memory3 probe and full run must restart from the original frozen warm start in a new output directory and retain the failure file and log unchanged.

## Why the current graph peaks

The archived execution sources are the relevant implementation: campaign SHA256 `603190a237ee9040e7541bbd1222a3b02b55486579083b1743c36f0426d80c47` and adapter SHA256 `35accbea3d1d27eba1dd5c710c60a5de76845d5a06688e2846e4c0ebec674070`.

On the first query, [`mesh_campaign.py`](mps-qwen-phi-train-multiquery-v1-memory2/execution-mesh_campaign.py) currently creates one `predicted = map_content(...)`, feeds it into the frozen recipient through `content_to_cache`, and also supplies it to `normalized_cache_mse`. The combined `query_loss.backward()` therefore traverses both branches while the native FP32 target is saved by `_NormalizedCacheMSE` and the recipient graph is live.

The custom MSE already streams its forward arithmetic one layer at a time, but its backward necessarily returns one full prediction-shaped gradient. The rejected 966.75 MiB allocation is exactly one float32 tensor of shape `[32, 1289, 6144]`. The Python traceback identifies only `query_loss.backward()` and does not record the query index or exact autograd operator. The split therefore targets a specific, plausible first-query peak: if the failure occurred on query zero, it separates the MSE gradient/target lifetime from the recipient branch and avoids their shared-node accumulation. Later queries already had no MSE target or branch, so a later-query failure would not benefit materially. The bound probe and new phase events must localize this rather than treating the allocation size alone as proof.

The in-place decoder repair remains useful and should stay frozen. It removes avoidable forward destinations, but it cannot prevent backward from materializing a gradient for the full cache supplied to the recipient.

## Minimal equivalent schedule

For query zero:

1. Run `online_target_supervision` exactly once, producing detached teacher logits and detached quantized FP32 native prefix content as today.
2. Compute `mse_predicted = map_content(adapter, source, plan)`.
3. Compute the existing `normalized_cache_mse(mse_predicted, native_target, adapter.y_scale)` and call `(mse_weight * mse).backward()` without `retain_graph`.
4. Save only detached scalar metrics. Delete every GPU alias of `mse_predicted`, `mse`, the weighted MSE scalar, `native_target`, `query_target`, and `captured_target`. Do this before constructing the recipient graph. An allocator cache flush is not part of the mathematical fix and should not be required between phases.
5. Recompute `predicted = map_content(adapter, source, plan)`, construct the mapped cache, run the same suffix-only recipient forward, and backpropagate `(ce + kl_weight * kl) / query_count`.
6. Record the first query's displayed scaled loss as the detached recipient scalar plus `mse_weight * detached_mse`; this preserves existing log semantics without reconnecting the graphs.

For later queries, retain the current recomputed recipient graph and `(ce + kl_weight * kl) / query_count` backward. After all queries, perform the existing single finite-gradient check/clip and optimizer step.

The MSE term must not be divided by query count. CE and KL must remain equally averaged across queries. No parameter update, clipping, scheduler action, or `zero_grad` may occur between the MSE and recipient phases. The adapter has no dropout or mutable forward statistics, and its parameters are unchanged between the two evaluations, so recomputation evaluates the same function.

## Objective and gradient equivalence

Let `θ` be the adapter parameters, `M(θ)` the normalized prefix MSE, and `Q_i(θ)` each recipient CE/KL term. The existing step differentiates

`mse_weight * M(θ) + (1 / n) * Σ_i Q_i(θ)`.

PyTorch parameter gradients accumulate additively. Backpropagating the MSE graph first and each independently rebuilt query graph afterward produces

`mse_weight * ∇M(θ) + (1 / n) * Σ_i ∇Q_i(θ)`,

which is the same gradient in real arithmetic. The current tests already establish the relevant foundations: normalized MSE value/gradient agreement and gradcheck, equal-query microbackward equivalence, real tiny-receiver gradient and optimizer-step equivalence, and decoder output/all-parameter-gradient equivalence.

The implementation will not be bitwise identical. Rebuilding the adapter graph and changing gradient accumulation order can change low-order float32 rounding. Tests should use tight numerical tolerances and compare the resulting optimizer step, rather than require byte equality. Teacher logits, labels, query ordering, and mapped recipient forwards remain unchanged. The only added compute is one extra adapter forward on the first query; there is no extra target-model teacher or recipient forward.

One tradeoff deserves explicit measurement: after MSE backward, adapter parameter gradients remain resident during recipient backward. They are far smaller than a `[32, tokens, 6144]` cache tensor, but they reduce the theoretical saving. On query zero, the recipient phase definitively no longer retains the 966.75 MiB native target, and the MSE phase no longer retains recipient activations. It also avoids combining the two prediction-gradient branches at one shared `predicted` node. Peak reduction and the failed query phase must be established by the bound MPS probe rather than inferred from allocator size or counters alone.

## Why not custom decoder backward or chunking first

A custom decoder backward does not eliminate the full gradient entering from the recipient cache. It would add manual derivatives for decoder, residual, normalization, alignment, and FiLM paths while leaving the principal receiver boundary unchanged. It creates substantially more correctness surface than changing the training schedule.

Token-chunked adapter decoding also does not directly solve the recipient path: the frozen receiver consumes a complete cache, and concatenating chunks recreates a full cache output and a full incoming cache gradient. Making chunking materially effective would require a custom cache/autograd boundary or receiver recomputation scheme. That is a separate, higher-risk intervention and could touch inference-shared adapter code.

If the two-graph probe still fails, the next bounded step should be to stage the already-computed MSE parameter gradients off device before the recipient phase, clear their device buffers, and add them back parameter-by-parameter after recipient backpropagation but before clipping. That preserves the objective while reducing persistent gradient residency, at the cost of CPU transfers and another numerical accumulation order. It should be evidence-triggered. Custom decoder backward and receiver/cache chunking come after that option.

## Test contract and reviewed evidence

1. **Full objective equivalence:** satisfied for a nontrivial position-aware adapter with nonzero residual, FiLM, bias, means, and nonuniform scales. The Q1/Q3 real-receiver test compares every adapter parameter gradient, global gradient norm, and one AdamW step within tight float tolerances.
2. **Detached metric semantics:** satisfied by returning `mse.detach()` after the weighted MSE backward and passing that scalar to `scaled_query_loss`. The first logged query loss retains `CE/Q + KL/Q + mse_weight*MSE`, while its second backward follows only the recipient graph. The helper applies the MSE weight exactly once; it is not divided by query count.
3. **Lifetime proof:** satisfied in the unit test by a weak reference and in the training loop by clearing both `query_target` and `captured_target` immediately after the helper returns and before the second `map_content` call. The helper frame owns the first prediction and weighted loss, so those references end on return. Neither backward uses `retain_graph`.
4. **Training invariants:** the existing outer loop still performs one `zero_grad`, one global clip, and one optimizer step per prefix. Teacher and recipient forwards remain once per query. Query zero adds exactly one adapter-only recomputation.
5. **Protocol regression:** adapter inference, transport, evaluation, protocol code, and the existing suffix-only mapped-forward assertions are unchanged.
6. **Bound failure-shape probe:** still required. It must include the preserved failed-shape workload and natural 64-token cases under the same MPS fraction and empty-cache cadence, starting from the original warm start. Require all queries and the optimizer step to complete with finite losses/gradients, followed by a favorable sustained-operational-pressure assessment from the separately sampled process/system evidence. Incidental paging is allowed. Phase-specific allocated/driver values are useful observations but are not peak guarantees.

Fresh independent verification ran the scorer, campaign, and adapter suites together: 55 tests passed. Ruff and Pyright passed on the changed campaign/test and scorer/test surfaces. The final adjacent campaign/adapter/mixer suite also passed 45 tests with Ruff and Pyright after the host materialization and phase events were added. The memory3 scorer is additionally bound to both amendment source hashes: scorer SHA256 `d9bf75557ef57a199c5ef96e1f0eb2c2d9572f4d6af5f29039ece37f99f9497a` requires the run config and copied execution files to match frozen campaign `c9dfb8e74fd0d99c6e340918e82acf3003cc4e42c9160aeee74a6a7be64a496f` and adapter `35accbea3d1d27eba1dd5c710c60a5de76845d5a06688e2846e4c0ebec674070`. Test SHA256 `d94f0606ce3136d935ba18cba88d6b40e6d53122329047744b304dde2758aeb1` covers amendment, config, and copied-campaign tampering and records both hashes on success.

## Evidence binding and stop condition

Bind the memory3 amendment and probe to the archived memory2 campaign/adapter hashes above, [`FAILED.json`](mps-qwen-phi-train-multiquery-v1-memory2/FAILED.json) SHA256 `cde1ebcc44d9c4cd65eb7b33f69c1af7d9d19ee774b7adf809330f6bac71d36a`, training log SHA256 `935e5a7e2875386ba74a736892ee55484d200c7938456d07c7d284b40ccf8c5c`, and config SHA256 `058fcc8c0a450eb00c07395ee37aeb5d94c87272a7ef702479374140a25e7ebf`.

The implementation is ready for a full restart only after CPU equivalence tests pass, the bound MPS probe completes the failed-shape step without OOM, and the separate operational review finds sustained pressure acceptable. Probe completion is execution evidence only and does not certify model quality.
