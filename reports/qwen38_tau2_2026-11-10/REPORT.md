# Qwen3.5-4B → Qwen3.8-27B official tau2 text-v1 campaign

## Scope and pin

- Official repository: `sierra-research/tau2-bench`
- Pinned revision: `989d3285ae669e49503324bdb9981bf14fccedeb` (`v2.0.0`)
- Benchmark: released `text-v1`, English only
- Domains: airline, retail, telecom
- Trials: one
- Frozen frame: 50 tasks per domain, 150 calls per complete arm
- User simulator for every arm: `openai/gpt-5.5`, seed `0`
- tau2 tasks, tools, half-duplex orchestrator, prompts, and reward implementation are unmodified

## Work completed

1. Pinned the official tau2 checkout as a git submodule.
2. Added an immutable campaign manifest with SHA-256 sidecar, dry-run/smoke/full commands, resumable output locations, and explicit arm availability.
3. Added a strict public `HalfDuplexAgent`/`LLMAgent` adapter. It preserves tau2 tool calls and multi-turn history and refuses endpoints that do not attest the exact KVT pair, map, generation path, and multi-turn tool support.
4. Ran all 12 official tau2 dry-runs: nine 2-task arm/domain smoke slices and three complete 150-call English-frame plans.
5. Added tests for identical simulator/protocol settings, full-frame selection, official revision pinning, and refusal of an unproved mapped endpoint.

## Execution status

| arm | smoke | full English frame | score |
|---|---|---|---:|
| Qwen3.5-4B source native | blocked before provider call | not started | n/a |
| exact `sup1k_s2_tok` mapped cache | blocked before provider call | not started | n/a |
| Qwen3.8-27B receiver native | blocked before provider call | not started | n/a |

No benchmark scores are reported because no task call completed. The separate plot is therefore an execution-status plot, not a performance comparison.

## Precise blockers

### Source native

Qwen3.5-4B is not available in the configured OpenRouter model catalog. This checkout expects local HF inference for that model. No KVT pod inventory exists at `~/.config/kvt/pods`, and the only discovered SSH GPU alias (`ant-h100`) failed strict host-key verification because its ED25519 key changed. The old key was not removed and strict checking was not bypassed. Doing either autonomously would weaken SSH trust and could connect to the wrong machine.

### Exact mapped arm

KVT's existing mapped path is an offline/export-and-replay generation path: it builds source prefixes, writes mapped receiver cache files, then injects them into vLLM requests. tau2 requires synchronous, repeated agent turns with native tool-call messages. There is no existing long-lived KVT endpoint in this checkout that accepts a tau2 turn, rebuilds the complete receiver-formatted multi-turn prefix through Qwen3.5-4B, applies exactly `sup1k_s2_tok`, injects it into Qwen3.8-27B, and returns structured tool calls. Implementing and validating that endpoint requires a trusted multi-GPU host with both pinned model snapshots and mapped artifacts. The adapter was implemented, but no endpoint could be built or attested without GPU access. The campaign therefore refuses to substitute plain Qwen3.8 generation, text-only replay, or a synthetic tool harness.

### Receiver native

The `.env.qwen38-prefill` file contains an empty `OPENROUTER_API_KEY` assignment, and no exported OpenRouter credential is available to the campaign process. The OpenRouter public model catalog confirms `qwen/qwen3.8-27b` exists, but completions require configured credentials. Existing OpenAI credentials were not substituted because that would change the requested receiver model.

## Resume behavior

Every job has a stable ID and output path. Completed jobs are recorded in `manifests/state.json`; a rerun skips completed IDs. Blocked jobs are recorded separately with exact reasons. tau2 itself is invoked with `--auto-resume`, so interrupted provider runs resume through the official checkpoint mechanism.

## Validation

- Focused tests: `3 passed`
- Python compilation: passed
- Ruff: passed after cleanup
- Official dry-run: released text-v1 resolution succeeded, including the 50-task English airline cell and binding revision
- Secrets: no secret values were printed or committed
- Unrelated `final_plots/qwen3.5-4b_qwen3.8-27b.html` remained untracked and untouched
