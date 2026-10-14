# Native reconstruction diagnostic results

Seven cases were tested twice: six preserved natural-development failures and one
synthetic control. All 14 comparisons and 56 saved vector files completed; the exact
remote vector bytes were independently hashed and their actual argmax IDs checked
on CPU. This was a frozen BF16 target-only run on Lily CUDA1, with no source model.

All 40 layers match bitwise for full-prompt prefix versus native prefix capture,
native cache versus reconstruction from that same capture, and the two capture
modes. Genuine split cache execution and both reconstructed paths produce exactly
the same logits at all 316 forced-history positions across both repeats. Every
saved leg repeats bitwise. The evidence localizes differences to full-prompt versus
split-forward execution in these inputs; no reconstruction defect is established.

The actual full/split argmax mismatches reproduce at positions44,20,21,62 and4
in the five selected greedy-failure cases, identically in both repeats. The selected
32K first-logit cosine failure also persists at approximately0.9982066, below the
unchanged0.999 threshold; the largest first-logit absolute error across all seven cases is0.375.
Argmax was computed from retained vectors, because top-k ordering is ambiguous
when logits tie. No new model execution was needed for that check.

These are forced-history diagnostics, not new free generations or task-quality
scores. The original natural-development failures remain failures. No acceptance
gate has changed. See completion-and-causal-audit.json for exact case-level evidence
and vector-byte-verification-20261014T070914342056Z.json for independent hashes.
