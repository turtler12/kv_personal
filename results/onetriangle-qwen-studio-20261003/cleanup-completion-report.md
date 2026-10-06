# AI Slop Cleanup Report

## Scope

- `demos/onetriangle-transfer/**`
- `tests/test_benchmark_results.py`
- `tests/test_compositional_probe.py`
- `tests/test_plot_thinking.py`
- `tests/test_thinking_probe.py`
- `tests/test_train_mapper.py`

Immutable benchmark data, model checkpoints, generated figures, GPU services, and unrelated workspace changes were excluded from cleanup edits.

## Behavior lock

Before the cleanup review, the full focused suite passed: **77 tests in 12.37 seconds**. The initial sandboxed attempt could not bind ephemeral loopback ports; rerunning the same command with loopback socket access passed without code changes.

## Cleanup plan

1. Inventory fallback-like code and classify every broad exception or silent-looking branch.
2. Check for dead code, debug leftovers, duplicate execution paths, needless wrappers, and boundary leaks.
3. Review error handling and names for failures that could be made more explicit without changing the experimental contracts.
4. Review the browser UI for context-sensitive design slop against the supplied OneTriangle visual reference.
5. Make only evidence-backed, behavior-preserving edits; otherwise retain the independently approved implementation unchanged.
6. Repeat tests, lint, bytecode compilation, and inline JavaScript parsing.

## Findings and classifications

### Fallback-like code

- Probe and benchmark cleanup handlers collect deletion errors, record or preserve the first cause, then fail closed. Classification: **grounded fail-safe handling**.
- Probe and benchmark top-level handlers persist a failed status and error evidence, then re-raise. Classification: **grounded failure-evidence boundary**.
- The server's broad request boundary converts exceptions to explicit HTTP error responses. It does not retry, default, or replace a failed transfer with native prefill. Classification: **grounded protocol boundary**.
- Model loading caches the original failure string and re-raises; later requests fail explicitly. Classification: **grounded fail-fast state**.
- The hybrid diagnostic catches only its private `_StopForward` exception, which is intentional bounded control flow for partial-layer execution. Classification: **grounded control-flow boundary**.
- The server catches `KeyboardInterrupt` only to close its listening socket in `finally`. Classification: **grounded shutdown handling**.

No masking fallback, swallowed operational error, silent default, compatibility bypass, or untested alternate inference path was found. No escalation was needed.

### Dead code and duplication

Ruff found no unused imports, undefined names, or other actionable static issues. The repeated probe cleanup shapes belong to separate standalone experiment scripts and retain different artifact contracts; consolidating them would broaden coupling without improving behavior. No source edit was justified.

### Error handling and boundaries

Errors remain explicit at the SDK, HTTP, model-load, benchmark, and cache-cleanup boundaries. Mapped transfer does not silently invoke native target prefill. No source edit was justified.

### UI/design review

The UI uses the supplied OneTriangle-inspired black, off-white, gray, green, and red system. It avoids gradients, decorative shadows, emoji badges, and reflexive uniform card grids. Small 11–12 px text is limited to labels, metadata, code, and captions rather than body copy. The two-column workspace, sticky execution panel, and responsive single-column layout have task-specific hierarchy. No design cleanup was justified.

## Passes completed

- Fallback resolution gate: all findings classified as grounded boundaries; no masking fallback remained.
- Pass 1, dead code: no actionable dead code or debug leftovers found.
- Pass 2, duplication: no safe, high-signal consolidation found.
- Pass 3, naming and error handling: current explicit failures and provenance boundaries retained.
- Pass 4, test reinforcement: existing coverage already locks the reviewed contracts; no implementation-mirroring test was added.

## Changes

No source or test file changed. This report is the only cleanup artifact added.

## Quality gates

- Focused regression suite: **PASS — 77 passed in 12.32 seconds**.
- Ruff: **PASS — all checks passed** across the complete scoped file list.
- Python compilation: **PASS** with bytecode redirected to `/tmp/onetriangle-cleanup-pyc`.
- Inline browser JavaScript parse: **PASS** using Node `new Function` over the single inline script.
- Typecheck: **N/A** — the scoped prototype has no configured static typechecker.
- Dedicated security scanner: **N/A** — security-relevant loopback, origin, traversal, request-size, and error-response behavior remains covered by the focused tests.

## Remaining limits

- The implementation intentionally keeps separate experiment entry points and some broad boundary catches so failed runs can persist evidence and clean up cache handles before re-raising.
- This pass did not change benchmark claims, model behavior, checkpoints, GPU services, or generated evidence.
