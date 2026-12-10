# Half-tail quality / timing linkage audit

The December 10 `tail-2-value` development case and the measured genuine Mini
64K half-tail route use the same V-only checkpoint index:
`72412f99919bd610d1e2ad0d932de7076c72f04d131a27617b92747e1fe7f4a5`.
Both use deterministic periodic8 memory, original Mini contextual features, a
half-document native suffix, CPU correction, and TP8 Small with 2K chunks.
The measured timing median is 2.241336s versus 1.884750s native (0.84×).

This is not yet a strict numerical quality-speed join. The development producer
projects the longer frozen Mini capture, then slices the projected rows to the
half-prefix. The live timer projects only that half-prefix. The final 512-row
CPU BF16 GEMM can therefore have a different row count. Existing full target
cache gates covered fixed 1024-tail prompts, not the half-tail policy. Development
decoding is also batch 8, while the timed request is batch 1.

Report these as the same checkpoint and architecture, with fraction-specific
state/continuation parity still pending. Do not attach the development score to
that timing as an exact validated serving recipe.

Evidence: DeepSeek
`/home/ubuntu/inkling-joint-qa-20261210/payload/queue/case-08/tail-2-value/variant.json`
and its `mapping.json`; local raw timing
`/Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb-speed/compact-true-streamed/results/length-65536-tail-2/`.
The development recipe's mapper digest is
`e2f127b6eb6564ed950e267369a022674b77a06abfaf7c389283f8c32bd33edd`.
