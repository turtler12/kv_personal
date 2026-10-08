# Archived code (kept for provenance; not imported or run by anything current)

Moved here in the 2026-10-08/09 cleanup. Results these produced stay where they are (and are indexed by
`python -m kvt.index build`); only the code is retired. Git history has the full context.

| file | what it was | why archived |
|---|---|---|
| tools/lambda.sh | Lambda Labs node helper (ssh, setup, queue) | Lambda retired 2026-10-08; RunPod is the platform (docs/runpod-setup.md) |
| tools/q1006_runner.sh | single-GPU line-by-line queue runner (Lambda) | replaced by tools/qmulti.py (one worker per GPU, deps, claims) |
| tools/q1006_wait.sh | waiter for the Lambda queue | Lambda queue retired |
| tools/kvt_plot.sh | old plot wrapper | replaced by tools/refresh_plots.sh / tools/summary_1008.py |
| tools/needle_plot.py | early needle-vs-length plot | superseded by tools/sweep1006.py final_needle / matched_plot |
| tools/ntrain_sweep.py | fixed-step learned-stage docs sweep (passes/doc shrank with docs) | design superseded (sweeps keep passes/doc fixed: kvt/sweeps.py) |
| tools/pos_drift.py | positional-drift diagnostic | one-off diagnostic, no current use |
| kvt/cache_capture.py | early KV capture helper | no importers; kvt/calibration.py capture_content_cache is the one used |
