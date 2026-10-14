# Cache-transfer improvement round 1

Frozen before candidate measurements, 2026-10-11.

Objective: improve answer quality and handoff latency over the previous HeteroFold Qwen3-4B -> Ministral-3-14B run. The harder target is native-receiver quality with lower latency; no improvement is assumed. Existing paper-replication artifacts remain immutable. KV-Lingo remains a later lane while this round targets the measured cross-family bottleneck.

## Development and confirmation

Use 32 unused training questions per task (Qasper and HotpotQA) for development, then 64 different questions per task for confirmation. Qasper uses distinct articles across both splits. Exclude exact normalized context overlap and source IDs from the original 2,064 calibration/development/diagnostic rows and 400 LongBench test cases. Pin public sources, hash the selected cases, and finish selection before candidate generation. These splits are newly held out from translator fitting. Exact exclusions do not establish absence of paraphrase or pretraining overlap.

Use the existing BF16 folded checkpoint, SDPA, native prompt templates, paper sampling (temperature .6, top-p .95, top-k 20), generation seed 17, and task generation caps 128/32. No prompt, parser, model, or decoding changes. Candidate variants: unchanged transfer; exact first 32 tokens; exact first 128 tokens; replay final 64 tokens; replay final 256 tokens; exact first 32 plus replay final 64. Include a paired native receiver baseline. Repair arms explicitly report receiver context tokens processed; they are hybrid methods, not zero-prefill transfer.

Select the highest macro-average task F1 on development; ties prefer fewer recomputed tokens. The unchanged variant is eligible, so no improvement yields no quality promotion. Freeze one candidate before viewing confirmation. Confirm it against unchanged transfer and native on all 128 confirmation questions, reporting both task scores and paired bootstrap intervals. This pilot has limited precision; a positive point estimate is not automatically a statistically established gain. Repeated future rounds must disclose reuse or introduce fresh confirmation data.

## Latency

Compare original implementation, optimized zero-repair transfer, selected repair, and native on the same host, checkpoint, text fixtures and loaded attention backend. Use 4K/16K/32K, batch 2, two leased H100 80GB GPUs over NVLink, FlashAttention-2, immediate warm-ups, rotated order, and median of three repetitions. Include source-to-target copy, target tokenization/alignment, map/cache construction, anchor/replay and suffix through first logits. Also measure fresh-source total separately.

Correct the native baseline to tokenize only the receiver. Optimized transfer retains source token IDs/offsets as explicitly charged source-cache metadata; receiver tokenization stays inside handoff timing. Report these boundary differences and newly measured absolute times. Never divide new transfer timing by the old inflated native baseline. Exact numerical checks compare every K/V cache tensor for zero repair and native reconstruction. Changed repair caches receive fresh downstream quality evaluation.

Success is reported in levels: numerical equivalence for runtime-only changes; observed quality/latency gains; uncertainty-supported gains; native-quality parity. Do not conflate them or claim the full papers are reproduced.

## Backend confirmation addendum

Before reading confirmation outcomes, also commit to replaying the same locked candidate and unchanged/native controls on the 128 confirmation questions under FlashAttention-2, the timed backend. This is a backend-conformance check, not a second candidate selection. Keep the primary SDPA confirmation and report any difference. The source snapshot, questions, checkpoint, generation protocol and selection remain fixed; new output identity explicitly records FA2.
