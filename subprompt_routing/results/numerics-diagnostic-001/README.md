# MPS attention diagnostic

The native worker in `ledger-evidence-route-smoke-001` returned one correct
answer and one unfinished answer. The latter emitted 1,667 consecutive token-0
predictions after 381 coherent tokens. Its prefix had 600 tokens and its suffix
43; the first repeated prediction coincided with total KV length 1,024.

Only that local benchmark process was stopped. Its completed row, failed
answer, frozen protocol and incomplete report are retained. No remote process
was accessed or stopped for this diagnostic.

`reproduce.py` replays the same recorded worker tokens using native target KV.
It loads both models, matching their residency in the original experiment.
The token trace is teacher-forced, so this is a numerical diagnostic and has
no answer-quality or comparative-latency interpretation. Both replays used the
v3 routing implementation preserved in `execution-source-ledger-v3-20260923.zip`;
the diagnostic script and input hashes are recorded in each JSON output.

- `sdpa.json`: all 420 checked forwards had finite final-position logits. Its
  first argmax disagreement with the retained failed trace was prediction 381,
  exactly at KV length 1,024. It predicted token 19 instead of token 0.
- `eager.json`: all 420 checked forwards had finite final-position logits.
  Its first argmax disagreement was earlier, at prediction 38. Different
  attention implementations do not imply identical BF16 greedy generations.

**This did not reproduce NaNs or prove the original failure's cause.** The
boundary and nondeterminism are consistent with the upstream MPS SDPA issue,
which is the reason for choosing eager attention for the subsequent control.

PyTorch [issue #174861](https://github.com/pytorch/pytorch/issues/174861) documents
incorrect MPS two-pass SDPA results at key length >=1,024. Its
[fix #174945](https://github.com/pytorch/pytorch/pull/174945) addresses BF16/FP16
GQA accumulation corruption and is assigned to PyTorch 2.11. The installed
version is 2.9.1. Transformers documents
[`eager` and `sdpa` attention selection](https://huggingface.co/docs/transformers/main_classes/model).
No dependency was upgraded or replaced.

The next implementation records an explicit attention backend and checks
final-position logits on every forward, failing before nonfinite values can
be converted into arbitrary output tokens. Finite wrong predictions remain
possible; this guard alone does not repair an attention kernel.
