# Local preparation and CPU diagnosis

The complete local campaign suite passes83 tests; one real Ministral fixture is
skipped by the local Transformers4 runtime. Compilation passes. This is not
GPU validation of v004; no v004 source has been exported or patched remotely.

The joint-prefix generator fix retains complete original/counterfactual facts
and removes identical whole distractors until both tokenize within budget.
Adversarial regression reproduces the counterfactual-only overflow shape.

A separate train-only --training-budgets option now permits a declared16K/32K
synthetic curriculum. Defaults preserve the original eight-step cycle. Existing
--budgets is evaluation-only; fixed development and final gates are unchanged.
StageConfig forwards and validates the optional training cycle. Its manifest
records the effective schedule. This option is not available on remote v003.

CPU weakref probes used the actual remote Torch2.7/Transformers5 runtime, with
no GPUs or remote file changes. Six tiny native and six prepopulated-cache
Ministral calls left zero cache objects alive even with automatic GC disabled.
Six exact v003 mapped capture/translate/decode calls similarly left zero tracked
raw tensors alive; the split-native and native paths also showed no retention.
These bounded CPU probes do not reproduce the observed long-context CUDA leak.
Thus a generic Python cache cycle remains unproven, and local explicit GC must
still be treated as an unverified mitigation. Fresh GPU allocated/reserved
traces after authorized deployment are required before any performance claim.

A real-tokenizer development probe identified a32K D->PR lagging boundary, but
16K nonce characters align exactly despite failed retrieval. Token alignment is
a candidate contributor, not a proven complete cause. Raw diagnostics and the
separate token-alignment note preserve this distinction.
