# Length sweep v1 design and measurement review

## Verdict

No launch-blocking design or measurement defect remains for the bounded GPU diagnostic. The final implementation is bound to `run.py` SHA256 `21bc76dd7299fb21d759c3f902c0adeb9459ff192bc971adf5b1b261d7c5a89b`, `test_run.py` SHA256 `4af9fcacb0d93751468ab3bc21c6f6b61a08baef27004b084d27ff745c538b5a`, `protocol.json` SHA256 `989aa5cc7f45990b31fb851e477b690eab3904d9bfa43560f02901075391cf4f`, and `README.md` SHA256 `1c4820148e8d0271336569b7601bd7fc9f15a9268cfd5db3171d0eb73000676e`.

This verdict authorizes only the predeclared 64-case, six-arm measurement from the frozen step-512 v8 checkpoint. It is not a quality certificate, a new checkpoint evaluation gate, or evidence about 128-record retrieval, arbitrary prompts, other model pairs, or universal cross-family cache transfer.

## Frozen scientific object

The protocol verifies the original v8 checkpoint SHA256 `9abcc5dec735d82cff0f226833657272daddda35acecb28b24d8164b488455ad` and step 512. It also verifies the raw v8 train, development, and selection artifacts, the archived heldout-v3 implementation files used for inference, and the local source/target configuration and tokenizer artifacts. Training is disabled. The mapper, TinyLlama sender, and Qwen receiver are switched to evaluation mode, all parameters have `requires_grad=False`, and every warmup and measured arm runs under `torch.inference_mode()` with a runtime guard against enabled autograd.

There are 16 base fact/question pairs repeated at each of four lengths. Pair identity preserves facts, queried record, and answer across lengths. Each bucket balances all eight queried record indices exactly twice, balances filler placement to within one case, and block-balances arm position. Arm order is deterministic but randomized from the frozen seed. Four separate shape warmups, one per bucket and including every arm, are excluded from rows and summaries.

The tokenizer audit uses the actual frozen tokenizers and rejects target prefix/question boundary changes, counterfactual geometry changes under either tokenizer, non-single-token target answers, and TinyLlama inputs beyond 2,048 tokens. Observed target-prefix ranges are 89–93, 252–259, 508–515, and 1,020–1,027 tokens. The largest source prefix-plus-suffix input is 1,581 tokens. These are approximate length buckets rather than exact fixed lengths.

## Arm isolation and quality measurement

Native performs one fused Qwen forward over target prefix plus suffix, matching the original native evaluation semantics. Mapped performs TinyLlama prefix prefill, overlap alignment, the frozen translator, target-cache construction, and a Qwen suffix-only first forward. Mapped, target-zero, source-zero, and wrong-source assert exact target cache length and verify that the receiver's first input contains only suffix tokens.

Source-zero clears aligned sender features immediately before the mapper. Target-zero clears mapped target content before cache construction. Wrong-source swaps two existing record colors while preserving source and target prefix lengths and the exact suffix, then records original and counterfactual correctness separately. This wrong-source arm is a controlled counterfactual, not a claim about arbitrary unrelated documents.

No-context intentionally uses the original system-plus-question rendering rather than the cache arms' suffix fragment. It is a useful context-absence quality control, but its input length and rendering differ. The implementation correctly marks its pipeline latency non-comparable and excludes it from paired latency conclusions.

Answers use one frozen question boundary, an eight-token generation limit, and the receiver's full EOS set. Exact normalized color correctness additionally requires EOS. Report both accuracy and EOS termination rate; a length-dependent termination change must not be hidden inside an accuracy aggregate.

## Latency fairness

Model and checkpoint loading, disk access, and network access are excluded, and both model weights remain resident. Native's primary latency uses its original fused prefix-plus-suffix target forward. Mapped's primary latency includes tokenization/alignment construction, source prefill, inverse-RoPE and dense pooling, mapping plus target-cache construction, and receiver suffix first forward.

Every named accelerator stage synchronizes before and after measurement. `instrumented_stage_sum_ms` is a diagnostic decomposition. The primary `pipeline_to_first_token_ms` is a separate synchronized outer wall clock that starts before tokenization and ends after first-logit synchronization, so it includes Python, validation, and gaps between stages. Paired mapped-minus-native and mapped/native ratios are computed from per-case outer measurements; they do not sum medians.

These timings measure this deliberately synchronous Python implementation with both models resident. Synchronization prevents hidden asynchronous carryover but also removes possible overlap. Dense overlap alignment and cache conversion costs belong to this implementation. The results are not directly comparable to historical TTFT numbers, split-native timings, serving systems, unloaded-model latency, or an optimized transfer runtime.

## Remaining interpretation limits

The repeated neutral filler is a controlled length intervention, not representative natural long context. Repeating one filler sentence can itself introduce distribution shift. The 16 bases are paired repeated probes, so 64 length instances are not 64 independent semantic samples. Summaries should retain per-case rows and emphasize paired changes rather than attach population-level confidence claims.

The sweep can answer whether the frozen eight-record translator retains its narrow behavior as benign prefix length increases and how this implementation's resident synchronous latency scales. A failure can localize a length sensitivity; a success cannot establish broad long-context quality, larger retrieval capacity, or transfer across other architectural families.

## Verification evidence

Fresh CPU-only verification completed without loading model weights:

- tokenizer audit: 68 rows including excluded warmups; balanced 16/16/16/16 measured buckets; maximum TinyLlama total length 1,581;
- tests: 6 passed;
- Ruff: clean;
- Pyright: 0 errors, 0 warnings;
- Python compilation: passed.

The GPU run must use a fresh exclusive output directory and preserve the frozen protocol and execution source beside raw rows. Completion remains descriptive evidence only; no outcome may promote or retrain the v8 checkpoint.
