# Qwen3.5-4B → Qwen3.8-27B official tau2 text-v1 campaign

## Scope and pin

- Official repository: `sierra-research/tau2-bench`
- Pinned revision: `989d3285ae669e49503324bdb9981bf14fccedeb` (`v2.0.0`)
- Benchmark: released `text-v1`, English, airline + retail + telecom, one trial
- Frozen frame: 50 tasks per domain, 150 calls per complete arm
- Shared released-benchmark user simulator: `openai/gpt-5.5`, `reasoning_effort: low`, seed `300`
- tau2 tasks, tools, prompts, half-duplex orchestrator, and reward implementation are unmodified

## Corrected implementation

- Native source and receiver commands carry separate `--agent-llm-args` with explicit local API bases. Each subprocess receives a fresh environment with global OpenAI base variables removed, preventing route bleed.
- The mapped command now runs `campaigns/tau2_entrypoint.py`, which registers `exact_kvt_mapped_agent` through tau2's public `registry.register_agent_factory` interface before invoking the normal tau2 CLI. Tests instantiate that exact factory.
- Source and receiver readiness probes call `/v1/models`. Mapped readiness calls the actual `/v1/kvt/provenance` endpoint and compares every required field. An environment assertion alone cannot enable the mapped arm.
- Resume behavior and reward summary aggregation now have focused tests.

## Native endpoint validation

Trusted access used strict host-key checking and `BatchMode=yes` on `ubuntu@192.222.53.65`. Existing workloads on GPUs 0–1 were untouched. Temporary local-only vLLM servers used free GPUs 2–3:

| arm | pinned model | endpoint validation | structured tool-call smoke |
|---|---|---|---|
| source native | Qwen3.5-4B `851bf6e...` | `/v1/models` passed | passed |
| receiver native | Qwen3.8-27B `1d4bf0f...` | `/v1/models` passed | passed |

The endpoints were tunneled through strict SSH forwarding, used for no-cost validation and official dry-runs, then stopped. GPUs 2–3 returned to 0 MiB. Endpoint details are recorded in `endpoint_validation.json`.

## Execution status

All nine 2-task smoke plans and all three complete English-frame plans passed official tau2 dry-run resolution. Native source and receiver are integration-ready.

No real tau2 task was executed because the coordinator explicitly requested **no paid calls**, while the official shared user simulator is `openai/gpt-5.5`. Substituting a local or synthetic caller would violate comparability. Consequently, completed task calls and rewards remain zero.

| arm | official dry-run | real task status | score |
|---|---|---|---:|
| Qwen3.5-4B source native | passed | withheld to avoid paid user-simulator calls | n/a |
| exact `sup1k_s2_tok` mapped cache | passed with registered custom agent | blocked, no exact synchronous mapped service | n/a |
| Qwen3.8-27B receiver native | passed | withheld to avoid paid user-simulator calls | n/a |

## Exact mapped blocker

The strict tau2 adapter is now genuinely selected, but the serving backend it requires is not implemented. KVT currently provides an offline export/decode/replay path. A comparable tau2 backend must synchronously accept each complete multi-turn tool conversation, render the receiver-format prefix, prefill Qwen3.5-4B, apply the pinned `sup1k_s2_tok` artifact (`bde6c40991a72115`), inject the resulting cache into Qwen3.8-27B, and return structured tool calls. No endpoint exposing that path and the required provenance response exists. The campaign therefore refuses to route the mapped arm to native receiver generation or another approximation.

## Validation

- Focused tests: `10 passed`
- Ruff: passed
- Python compilation: passed
- Official no-call dry-runs: `12 passed`
- Source/receiver `/v1/models` probes: passed
- Source/receiver structured tool-call probes: passed
- Resume skip test: passed
- Reward aggregation test: passed
- Secrets: no credential values printed or committed
- `final_plots/qwen3.5-4b_qwen3.8-27b.html` is tracked in coordinator commit `8362eb4`; this campaign did not modify it

## Commits

See the campaign fix commit following the original pin and harness/report commits.
