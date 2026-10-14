# Paired fact-supervision development results

Verified October14,2026. Both fixed step128 endpoints completed the preregistered fresh development panel (24cases per length, eight each lookup/composition/prose). Each trained128fresh updates from the same original checkpoint on identical cases. No final model outcomes were read.

**Result: the fact-focused cache-loss treatment did not meet its advancement gate.** Both arms have identical per-case correctness on all48cases. Mapped greedy IDs and text match on44/48; differences on the other four change no correctness. The paired accuracy difference is0 at each budget (empirical paired bootstrap95% interval[0,0] on this small panel). This is not proof of equivalence outside these cases.

At 16384 tokens, both variants score mapped 13/24 (54.2%), native/split-native 24/24, reconstructed-source 19/24, wrong-source factual following 6/24, and zero/no-context0/24. Mapped lookup/composition/prose: 4/8, 1/8, 8/8.

At 32768 tokens, both variants score mapped 9/24 (37.5%), native/split-native 23/24, reconstructed-source 18/24, wrong-source factual following 2/24, and zero/no-context0/24. Mapped lookup/composition/prose: 0/8, 1/8, 8/8.

Completion integrity and native reconstruction pass separately. Both LMs have zero trainable parameters; all mapped receiver traces are query suffix plus one-token decoding with no receiver context prefill. Native/split-native greedy IDs and EOS agree on all96evaluated arm-cases, and original cosine/max-absolute-error checks pass. This says nothing about mapped task correctness; mapped accuracy and wrong-source following remain far below the fixed95%/90%gates.

The source control reconstructs augmented pre-key-normalization/pre-RoPE Qwen caches; it is not a separate direct full-prompt native-Qwen baseline.

Latency uses source+mapperGPU0 and receiverGPU1 on Lily; language-model/transfer KV BF16, mapperFP32. Local CUDA Tensor.to transport is included in translation. Eightcases perbudget have three retained paired first-token repeats; full-answer statistics use all24cases.

uniform, 16384: mean warm first token 805.6ms versus native 1097.7ms (1.36x); derived source-inclusive 1491.1ms, slower than native. Mean full answer: warm 1052.7ms, native 1351.5ms, derived source-inclusive 1741.0ms. Peak allocated source/receiver 23.16/31.22GiB.

uniform, 32768: mean warm first token 1525.1ms versus native 2656.1ms (1.74x); derived source-inclusive 3328.2ms, slower than native. Mean full answer: warm 1792.4ms, native 2923.3ms, derived source-inclusive 3604.1ms. Peak allocated source/receiver 30.08/36.47GiB.

fact-mixed, 16384: mean warm first token 819.3ms versus native 1101.2ms (1.34x); derived source-inclusive 1504.7ms, slower than native. Mean full answer: warm 1060.3ms, native 1351.1ms, derived source-inclusive 1748.7ms. Peak allocated source/receiver 23.16/31.22GiB.

fact-mixed, 32768: mean warm first token 1546.0ms versus native 2661.6ms (1.72x); derived source-inclusive 3353.1ms, slower than native. Mean full answer: warm 1814.4ms, native 2921.5ms, derived source-inclusive 3627.5ms. Peak allocated source/receiver 30.08/36.47GiB.

Source-inclusive times add one measured source prefill percase; they are not repeated cold end-to-end trials. Tokenization/alignment, translation/transport and query/decode boundaries are retained in the raw evidence. Some evaluations overlapped bounded CPU metadata/preflight work; these development timings are not controlled final systems certification. Device peak values do not prove leak-free cleanup. All outputs, nontermination and outliers remain retained in the snapshots.

Next: retain uniform supervision as the default because this ablation did not support the treatment; run the separately preregistered native-cache diagnostic before proposing any production cache fix. Natural benchmark feasibility/scoring work continues independently. No checkpoint is promoted to the frozen final on this evidence.

Evidence: paired-v007-completion-audit.json SHA745e433ed306a7aa3556dae207b9a0178215b36521e754bb92b3cbe312e116b7; paired-v007-independent-verification.json; FACT-SUPERVISION-ABLATION-PLAN.md. The audit contains original raw-file and four snapshot hash bindings, Wilson intervals, paired latency intervals, task counts and termination records.
