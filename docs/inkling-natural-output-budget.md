# Natural LongBench2 output-budget diagnostic

This is a separate six-document diagnostic of **original linked3072**, its identical-passage control, native Mini and compiled native Small. It cannot release confirmation or prospective validation. The8192-evidence experiment remains separate.

The repository's thinking-off LongBench2 specification is `configs/evals/long.toml`, `[longbench2_chat.off]`: first budget2048, retry4096, letter scorer. This diagnostic uses **2048 only**, with no retry. Original generation is128 tokens, temperature0, seed42; original input IDs, thinking-off prompt, model revisions, linked selector and ridge weights remain fixed.

After all original six cases are scored and privately archived, an immutable request manifest selects only arm/case pairs whose actual finish is `length` and whose raw output contains exactly128 tokens. Every cleanly stopped answer is reused, even if wrong. No score or answer content selects a rerun. At most24 new answers and zero new timing probes are allowed. Each request has an exclusive intent; interrupted requests are not repeated automatically.

Before any new answer, original model/input/physical rank receipts and saved official scores are revalidated. New answers preserve raw tokens and are scored with the same official letter extractor; capped or looped completions remain failures. Their first128 tokens are compared exactly with the original completion. Divergences remain visible and weaken attribution to budget alone; they do not trigger another request.

Native Small uses the original compiled TP8 deployment, Mini the original eager TP4 deployment, both batch1 and without prefix caching. The required native engine capacity is `max(original_window+1, actual_input_tokens+2048)`; an original64K prompt may require a slightly larger allocation, which is reported. Linked and control receiver capacity stays8192. Prompt content is unchanged. Native Small records actual end-to-end answer time, streamed token milestones and partial frames if its600-second per-answer allowance is exceeded. Startup and GPU phase time are separate; no completion time is called TTFT.

The detached runner waits for original3072 six-case completion, rank16/full-KL and natural8192 priorities without holding the GPU lease. It acquires the shared lease per phase and stops only containers it created. Source outputs remain immutable. Private R2 archives contain the registration, source receipt, exact request/reuse manifest, both caps' four-arm Q/A, raw receipts, prefix flags and native full-credit retained/lost denominators, including a zero denominator.

Entrypoint: `python -m scripts.inkling_natural_budget --config config.json`.
