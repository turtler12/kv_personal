# Development tokenizer alignment diagnosis

CPU-only inspection of the pinned real tokenizers and already-deployed v003 alignment. No model or final outcomes were used in this diagnostic.

Budget 2048: 90/1829 target positions reuse a donor token; 1/13 answer-overlapping tokens have a lagging source boundary.

- Target ' N' uses source ' is'; target end is 2 characters later.

Budget 16384: 722/16182 target positions reuse a donor token; 1/13 answer-overlapping tokens have a lagging source boundary.

- Target ' N' uses source ' is'; target end is 2 characters later.

Budget 32768: 1474/32561 target positions reuse a donor token; 2/13 answer-overlapping tokens have a lagging source boundary.

- Target ' N' uses source ' is'; target end is 2 characters later.

- Target 'D' uses source 'PR'; target end is 1 characters later.


The 32K nonce character D maps to the preceding source token PR, while the following W maps to source DW. This is a concrete local information mismatch under the preceding-shared-boundary rule. The 16K nonce characters after the fixed NONCE prefix align exactly, yet the model still miscopies them. Therefore tokenizer boundary lag alone does not explain the long-context failures.


A future overlap/covering-token alignment ablation would need a separately calibrated mapper, recorded alignment mode, and unchanged dev/final gates. It has not been implemented or tested; do not claim the boundary rule is the proven cause or silently apply a new rule to existing checkpoints.
