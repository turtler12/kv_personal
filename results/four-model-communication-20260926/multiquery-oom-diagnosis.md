# Multi-query step-500 OOM diagnosis

The failure is reproducible from immutable CPU-side evidence and is tied to the target decoder workspace. The seeded schedule selects `mesh-relation-32-d7f7bca41690130e492545e4` at step 500, visit 1. Replaying the schedule matches every one of the 499 completed training rows. Its eight query keys are recorded in the companion JSON.

Phi renders the frozen prefix to 1,321 tokens for all eight queries. This is the longest Phi prefix in the 1,536-case training set. The Qwen source prefix is 1,251 tokens, which ranks second. The execution probe instead included `mesh-relation-32-325b9d72d133c921cc7a505f` because it has the longest Qwen prefix at 1,257 tokens; its Phi target is 1,309 tokens. The source-oriented probe therefore missed the target-side maximum by 12 tokens.

The allocation arithmetic precisely matches the failure. A full fp32 decoded Phi content tensor has:

`32 layers * 1,321 tokens * 6,144 width * 4 bytes = 1,038,876,672 bytes = 990.75 MiB`.

One such tensor occupies exactly 990.75 MiB, the requested allocation reported by MPS. The traceback points to the `output + residual` expression in `DirectedAdapter.decode`. This exact numerical match identifies a full-width decoder allocation as the immediate trigger, but it cannot distinguish allocation of the residual `bmm` result from allocation of the subsequent out-of-place sum. It does not reveal undocumented allocator internals or prove that fragmentation and retained framework allocations made no contribution to the available headroom.

The smallest objective-preserving reduction is to keep the existing decoder output, compute the residual branch unchanged, add the residual into that output in place, then apply `y_scale` and `y_mean` in place. This leaves the adapter, normalization, CE/KL/MSE loss, equal-query reduction, clipping, and optimizer step unchanged. It removes the later 990.75 MiB out-of-place sum result at this prefix length. It still requires a full 990.75 MiB residual `bmm` result, so it may not address the exact failed request. Forward values and gradients must be compared with the frozen implementation, including nonuniform scale and nonzero mean; mathematical equivalence does not imply bitwise identity or guarantee MPS allocator behavior. If the bounded probe still fails, chunking the residual computation by target layer or token while accumulating into the output is the next exact-algebra reduction.

The next bounded memory probe should select the deterministic union of two extrema:

- maximum Qwen source prefix: `mesh-relation-32-325b9d72d133c921cc7a505f` (source 1,257; target 1,309 tokens)
- maximum predicted Phi decoder workspace: `mesh-relation-32-d7f7bca41690130e492545e4` (source 1,251; target 1,321 tokens)

For the frozen decoder, rank target tensor stress by `target_layers * target_prefix_tokens * target_width * 4`; this reduces to target prefix length because the other dimensions are fixed. The prepared follow-up subset also includes deterministic extrema for `P + maxQ` and `maxQ * (P + maxQ)`, with `maxQ` taken over all stored factual queries across visits 1 through 4, natural `Q=64`, and the original comparison query. Exercise selected cases after optimizer state is materialized and verify their rendered target lengths. Passing a source-only extremum does not bound target decoder memory.

This diagnosis used the tokenizer on CPU and loaded no model weights. It makes no quality, convergence, or retry-success claim. Full hashes and machine-readable reconstruction details are in `multiquery-oom-diagnosis.json`.
