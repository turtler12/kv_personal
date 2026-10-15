# Natural Questions prompt v002: development result

The fixed prompt-only development variant failed the native prerequisites.
No mapped or FINAL arm was evaluated, and no campaign gate changed.

At 16K, full native and split-native each scored 3/24 exact (12.5%), versus
0/24 without context. The native advantage was 12.5 percentage points, below
the fixed 15-point requirement; paired bootstrap 95% interval [0, 29.17] points.
All 24 reconstruction comparisons passed.

At 32K, full native and split-native each scored 6/24 exact (25%), versus 0/24
without context. The 25-point native advantage passed the headroom requirement;
paired bootstrap interval [8.33, 41.67] points. Reconstruction failed on
`nq-dev-b32768-8095609166102020574`: native emitted bare JSON while split-native
emitted fenced JSON, differing at the first generated token. Both terminated
with EOS and both answers scored incorrect. First-logit cosine and maximum
absolute error passed, but identical greedy IDs remain mandatory.

The original strict scorer was applied to all outputs without stripping fences,
repairing quotes, or changing denominators. Native failures at 16K comprised
12 fenced JSON responses, one quote-boundary failure, seven valid but incorrect
answers, and one abstention. At 32K there were five fenced responses, three
quote-boundary failures, nine valid but incorrect answers, and one abstention.
All 48 original documents, questions, annotations and prefix bytes were retained.
The new prompt reduced formatting failures but did not establish prerequisites
at both context lengths.

Independent audit reproduced all 144 strict scores, verified all 144 retained
float32 logit vectors against hashes, shape, finiteness and argmax, verified
144 recorded position-trace gates and 48 frozen-before/after evidence pairs.
Position receipts retain observed summaries and hashes, rather than complete
position arrays. Frozen evidence verifies evaluation mode, zero trainable
parameters and metadata consistency; it is not a full post-run weight checksum.
CPU cosine values differed from GPU receipts by 1.71e-5–2.77e-5, with no gate
disagreement; all maximum-absolute-error values agreed exactly. The failed
32K pair had recorded cosine 0.9996498823, CPU cosine 0.9996223450, and maximum
absolute error 0.140625. Numerical agreement does not override its token failure.

The target-only run used Lily CUDA1, frozen BF16 Ministral and SDPA. Qwen was
used only for CPU tokenization. The supervisor completed exit 0 in 492.894
seconds with 28,886,441,984 bytes peak process-group RSS, under all four existing
campaign and GPU locks. This duration includes setup and evaluation; it is not
a warm-handoff or source-inclusive latency measurement.

Evidence, relative to this campaign directory:

- `nq-native-prompt-v002/transport-v002/status-20261014T182326193292Z/`:
  exact terminal receipts and all 343 JSON artifacts for attempt
  `nq-prompt-v002-lily-gpu-20261014T181056385496Z`.
- `nq-native-prompt-v002/transport-v002/actual-first-logit-vectors/`:
  144 independently collected vectors; archive SHA256
  `abf665180070a48555673ffa004d9ee67fb2563fc0c7c797e85b06eab6142490`.
- `nq-native-prompt-v002/completion-independent-audit.json`: audit SHA256
  `7fcb4551b432f9e60331752e7e47bde0f8371025436c497786031a1c1f8dba20`.
- `nq-native-prompt-v002/completion-independent-audit-summary.json`: concise
  verification, exact failing outputs and platform numerical differences.

The earlier launcher failure and original prompt-v001 results remain intact.
Further natural-task development and mapper development remain necessary;
these results cannot support transfer success or checkpoint promotion.
