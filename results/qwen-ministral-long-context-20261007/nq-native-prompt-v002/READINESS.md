# Prompt v002 local preparation

The library validates the exact original DEV48 manifest with the unchanged v001
contracts, then derives only query-dependent hashes and lengths. It never rewrites
or exports replacement original cases. Each receipt binds the entire original case,
its derived in-memory value, both prefix/suffix token streams, the frozen v002 plan
and prompt, and the unchanged source/scorer/core implementations. The original
bundle, including grouping reviews and DEV/FINAL reservations, is validated again
after all cases are processed.

`cpu_runtime(source_directory, scoring_directory, source_tokenizer,
target_tokenizer)` constructs the CPU runtime from externally supplied tokenizers.
The later operator must load both exact hash-bound local snapshots, including the
reviewed Mistral tekken-path/bytes identity check before annotating empty metadata.
The library checks revision metadata, exact implementation identities and actual
chat framing; it does not substitute those checks for tokenizer asset admission.
It contains no tokenizer/model loader, remote transport, deployment or GPU operator.

Call `derive_manifest(original_manifest_path, original_runtime, fresh_output_dir)`
first. It writes `derivation.json`; any failed case makes its status failed and
raises, preserving the complete original ID list and per-case failures. Successful
cases in a failed receipt are not an admitted subset. Every case must retain the
source cap 40960 and target 90–100% band including the 256-token reserve. No
truncation, normalization, support-position selection or outcome filtering occurs.

For a separately admitted frozen target, call
`run_manifest(original_manifest_path, derivation_path, derivation_sha256,
original_runtime, frozen_lm, fresh_output_dir)`. The original runtime should come
from the existing reviewed `harness.bind_loaded_runtime`. The runner recomputes
and compares the complete CPU receipt before model evaluation, checks the exact
FrozenLM class and frozen BF16 CUDA1 placement, and calls the actual unchanged
`harness.evaluate_case`. Existing arm outputs, first-logit tensors and receipts,
case rows, summary and terminal/failure artifacts are retained under fresh paths.
`harness.summarize` remains authoritative for all raw reconstruction, position,
headroom and paired-bootstrap gates. A completed run can fail every scientific
gate; completion is not success. Only DEV is evaluated.

Local verification: 25 variant tests plus 38 original harness tests passed (63
combined). Tests include actual original manifest validation, all48 preservation
using explicitly synthetic token counts, data/provenance mutation, runtime/scorer
substitution, failed-panel evidence, actual CPU evaluator calls, unchanged EOS/raw
logit/position failure gates, and retained vector receipt hashes. No model weights,
CUDA, remote operation or FINAL outcomes were used in this slice.

Real pinned-tokenizer preparation for all48 is outstanding. Synthetic token counts
are not evidence of real prompt length fit. Independent review, asset admission,
real CPU receipt and root's existing external GPU admission remain prerequisites.
The original strict v001 failures and separate non-promotable fence diagnostic
remain unchanged. Root owns subsequent comparison/reporting against the full v001
panel and all deployment/admission decisions.

Independent review repair: both failure handlers now use the original harness
best-effort receipt-write pattern and re-raise the original exception. Three
receipt-I/O regression cases failed before repair and passed afterward, including
a terminal receipt write failure. The pre-review source, tests, readiness and
receipt bytes are retained under `pre-review-v001/`. This repair does not change
any input, runtime, scoring or scientific gate.
