# Qwen native-small vs mapped-27B coding campaign

Campaign date: 2026-11-13

## Arms

- **Native small:** `Qwen/Qwen3.5-4B`, served as `qwen3.5-4b-native`.
- **Mapped:** Qwen3.5-4B prefill/KV mapped into Qwen3.8-27B, served as `qwen3.8-27b-kvt-mapped`.

The mapped arm is not a native 27B control. It is the production mapper path requested for comparison against its native small source model.

## Benchmarks

### Canonical coding suites

Each arm generates exactly 100 rows per suite:

- HumanEval
- MBPP
- BigCodeBench

HumanEval and MBPP are executed by their canonical scorers. BigCodeBench is scored in the pinned benchmark environment with isolated worker processes.

### Terminal-Bench 2.0

Terminal-Bench 2.0 contains 89 unique tasks. The campaign runs the full 89-task population for each arm, then runs 11 matched repeat trials to produce exactly 100 trials per arm. Reports keep both counts explicit: **100 trials, 89 unique tasks**.

Terminal-Bench uses Harbor, the official task containers and verifiers, and Jcode as the terminal agent. Both model arms receive the same Jcode version, minimal core tool profile, 16,384-token configured context window, task set, container policy, and verifier path.

## Infrastructure rules

- Shared model services are never stopped or restarted.
- Session-owned tunnels, the native-small endpoint, compatibility proxy, Podman service, and benchmark clients may be stopped during cleanup.
- Endpoint failures, OOMs, tunnel failures, and harness failures are infrastructure exclusions, not model-quality failures.
- A Terminal-Bench arm may be stopped after at least 10 scored trials if its pass rate is below 20%, while preserving all completed rows.

## Reproduction artifacts

- `jcode_openai_compatible_agent.py`: Harbor adapter for private OpenAI-compatible endpoints.
- `openai_compat_proxy.py`: strips unsupported request fields and emulates SSE for the non-streaming mapped endpoint.
- `podman-containers.conf`: isolates current CNI plugins required by Harbor on the benchmark host.
- `results/`: raw generation checkpoints and canonical score rows.
- `RESULTS.md` and `results.json`: generated final summaries.
