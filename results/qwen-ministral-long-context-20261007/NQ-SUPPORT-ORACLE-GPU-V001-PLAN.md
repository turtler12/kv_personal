# Fixed NQ support-oracle development evaluation

This is a gold-assisted diagnostic using all 48 already fixed DEV identities. It
cannot certify 16K/32K quality, natural headroom, mapper quality, or FINAL success.
The original budget labels are provenance only. Original campaign gates remain
unchanged. No case is filtered on model output.

Use the exact completed CPU preparation and rederive its transformations and
all tokenizer receipts before model execution. Each excerpt contains every
positive annotation's complete retained visible long-support region and short
spans, with intervening text unchanged. Questions, all original annotations,
NQ token indices, v002 prompt, strict quote/occurrence scorer and scoring rules
remain fixed. The excerpt selection is explicitly gold-assisted.

Run native full input, genuine split-native context cache plus suffix, and
no-context on the frozen BF16 Ministral receiver using the existing SDPA runtime
on Lily CUDA1. Both LMs remain frozen; no Qwen weights or mapper are loaded.
Decode unconstrained greedy for at most 256 new tokens with the existing EOS
contract. Preserve every failure, generation token IDs, EOS, first logits,
position traces, frozen-parameter evidence, and arm timing. Do not repair output
format or change the prompt after looking at results.

Report strict exact scores and paired changes against the original prompt-v002
48-case panel, whose native scores were 3/24 and 6/24 by provenance group.
A gain of at least 4/24 exact answers is the fixed descriptive threshold for
sensitivity to reduced document burden. This intervention changes length,
position and distractors together; it does not identify retrieval alone.
Separate formatting/projection failures from valid but incorrect predictions.
Report native versus split greedy/logit checks honestly; this diagnostic cannot
repair the full-context native gate. Report no-context formatting failures as
such, not proof that the model lacks factual knowledge.

Acquire all four existing Lily campaign/GPU locks and verify the exact idle
GPU UUIDs before any GPU work. No queue, duplicate launch or unrelated-process
interruption. Single fixed panel, 2700-second wall limit, 64-GiB group RSS,
65-GiB peak allocated CUDA memory and 1-GiB retained artifacts. Reuse existing
admission and frozen runtime bindings. Stop after the panel; future changes
require a fresh recorded design. No training, FINAL access or benchmark promotion.
