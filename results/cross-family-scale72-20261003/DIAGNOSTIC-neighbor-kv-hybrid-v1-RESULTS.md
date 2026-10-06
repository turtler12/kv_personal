# Native/mapped K/V diagnostic — development only

The 2,048-request diagnostic passed independent validation. Replacing either
mapped channel with Qwen's native channel rescues some failures but introduces
more new failures. This does not isolate a unique key or value defect.

Across 512 original/swapped case-context pairs:

- Native K + native V: **506/512** correct.
- Mapped K + mapped V: **490/512** correct.
- Native K + mapped V: **481/512**; 15 mapped failures rescued, 24 mapped successes lost.
- Mapped K + native V: **429/512**; 10 mapped failures rescued, 71 mapped successes lost.

At 8K on original contexts, these counts are 64, 58, 60 and 51 of 64,
respectively. Native keys help that subgroup, but 60/64 remains below the fixed
95% accuracy requirement. The native and mapped channels are jointly adapted;
hybrid sensitivity is not a clean causal separation of their errors.

All arms used the selected neighbor-margin step-64 checkpoint, sparse BF16
mapping with eight-layer cache chunks, and the same Llama/Qwen placement.
Fresh cloned prefix caches were used for each suffix. Both unmixed anchors
matched the preceding evaluation's saved answer IDs and termination exactly.
The new diagnostic additionally records the observed terminal EOS ID (151645).

Independent checks covered all 256 cases × two contexts × four arms, active
context answer labels, uniqueness, complete anchors, exact decoding and EOS,
80-layer cache geometry, precision/placement, checkpoint and artifact hashes,
source manifests and terminal receipts. The original-host CPU audit completed
with CUDA uninitialized. Its first wrapper failed before running the auditor;
that evidence was preserved and the repaired wrapper passed without a GPU rerun.
The local validator's v2 changes only type annotations after runtime guards;
its output matches v1 except for its own source hash.

This is adaptive synthetic eight-record recall, with eight shared factsets per
length and all 1K–8K lengths represented during training. These 512 pairs are
not 512 independent factsets. No final data was used. Native-cache hybrid arms
require native Qwen prefill, so this diagnostic makes no serving-speed claim.

The next prospective candidate adds native attention-response supervision to
the training objective; see [the frozen plan](dev-next-iteration-analysis-v11.md).
It does not relax the existing 79 development gates or unlock final evaluation.

Evidence:

- `remote-evidence/neighbor-kv-hybrid-v1/independent-validation.json`: SHA256 `2700a4c730e037079c3405f6b99e354b7f12ff56d9f57b658fcfa63b95d2d185`.
- `remote-evidence/neighbor-kv-hybrid-v1/rows.jsonl`: SHA256 `af55052b36b10b85c0329053a5eb3071dc74638bd773e1ae7e9e81cfa109bc70`.
- `remote-evidence/neighbor-kv-hybrid-v1/audits-v2/cpu-decode-audit.json`: SHA256 `127b0a46e45ac4f813a37b46759b91260b8a63deff6a9e20ca7886d09af12064`.

The latest translator's quality/latency figures and scientific rejection remain
reported in [RESULTS.md](RESULTS.md).
