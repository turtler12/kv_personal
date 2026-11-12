# Retrospective verification

Run after campaign completion to apply the final feedback loops to the entire result, including work performed before those loops were fully specified.

## Monitoring loop result

- Raw full-run data contains 100 unique domain/task observations.
- The original run contained exactly 13 infrastructure exclusions: airline task 21 and retail tasks 30, 32, 50, 52, 53, 56, 58, 59, 63, 64, 65, and 66.
- The repair contains exactly those 12 retail task IDs, all with numeric rewards, normal termination, and no infrastructure errors.
- Replacement semantics preserve the frozen N=100 sample. Final combined data contains 100 observations, 99 scored rows, 69 passes, and one remaining airline infrastructure exclusion.
- No tau2 benchmark client or session SSH tunnel remained after cleanup. Shared model services were not stopped.

## Reporting loop result

- `analyze_tau2.py`, `glm/analyze_fresh.py`, and `build_metrics.py` were rerun over the full packaged inputs.
- Their generated `qwen_tau2_progress.json`, `glm/fresh_metrics.json`, and `metrics.json` were byte-identical to the canonical final artifacts.
- The report and JSON agree on Qwen 69/99, GLM mapped 866/988, GLM source 691/991, paired wins/losses 198/22, latency speedups, and documented negative controls.
- Missing-input tests for each analyzer fail nonzero with a clear path-specific error.
- The package is self-contained, approximately 820 KB, and contains minimal tau2 aggregation fields rather than conversations.
- A targeted credential and conversation-content scan found no secret markers, email fixtures, tool calls, or user scenarios.

## Interpretations and limits rechecked

- “27 billion Qwen 3.8” was interpreted as the repository-backed `qwen3.5-4b__qwen3.8-27b` mapper pair.
- Fresh tau2 N=100 was interpreted as one stratified 100-task suite, not 100 tasks for each of its three domains.
- The historical roster contained 20 H100s. At campaign start, 16 were reachable and occupied; two 2-GPU hosts were unreachable. Existing requested-model services were used without evicting unrelated workloads.
- Native comparisons primarily use recovered source-native artifacts and active source snapshots. A new OpenRouter arm was not rerun for every benchmark.
- Mapper weights were identified through run keys, digests, repository metadata, and live service provenance. Full R2 weights were not redundantly downloaded after provenance matched.
