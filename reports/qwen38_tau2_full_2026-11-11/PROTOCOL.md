# Full τ2 Text-v1 Benchmark Protocol

Date started: 2026-11-11 08:33 UTC  
Delivery deadline: 2026-11-11 20:27 UTC

## Frozen benchmark

- Official repository: `sierra-research/tau2-bench`
- Revision: `989d3285ae669e49503324bdb9981bf14fccedeb`
- Benchmark: `text-v1`
- Language: English
- Domains: airline, retail, telecom
- Tasks: 50 per domain, 150 per arm
- Trials: 1
- Task seed: 300
- User simulator: `openai/gpt-5.5`
- Canonical τ2 environment, tools, tasks, simulator, and reward calculation are unchanged.

## Arms

1. **Native target:** OpenRouter `qwen/qwen3.8-27b`.
2. **Mapped target:** exact mapped-cache `Qwen3.5-4B → Qwen3.8-27B`, map `sup1k_s2_tok`, digest `fedaf565543273da`.
3. **Small native comparator:** OpenRouter `qwen/qwen3.5-9b`, if its smoke test passes. OpenRouter does not list or accept `qwen/qwen3.5-4b`, so 9B is explicitly a proxy and must not be labeled as the source model.

The prior exact native Qwen3.5-4B full-suite result may be shown as historical context only. It is not part of the fresh OpenRouter campaign.

## Execution

- Native domains run independently with resumable outputs and OpenRouter authentication.
- The mapped domains run independently through authenticated SSH tunnels to the live exact mapped service.
- Native concurrency: 4 simulations per domain.
- Mapped concurrency: 1 simulation per domain, yielding three concurrent domains against the service.
- Default τ2 maximum of 200 steps is retained for the full suite.
- Infrastructure errors are retried separately and never counted as model failures without a completed canonical reward.

## Acceptance checks

- Exactly 50 scored trials per domain and 150 per completed arm.
- Zero null rewards in the final scored set.
- Infrastructure errors reported separately, with retries traceable by task ID.
- Mapped provenance rechecked before, during, and after execution.
- Overall and per-domain success rates plus paired task-ID comparisons.
- Raw results, worker logs, manifests, checksums, and final report committed.
