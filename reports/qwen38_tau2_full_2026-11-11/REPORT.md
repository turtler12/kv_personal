# Qwen3.5 → Qwen3.8 official τ2 benchmark

Final checkpoint: **November 11, 2026 at 17:29 UTC**. Official `tau2` text-v1 at pinned revision `989d3285`, English, seed 300, one trial per task, GPT-5.5 user simulator.

## Headline results

| Arm | Airline | Retail | Telecom | Overall | 95% Wilson CI | Coverage | Infra errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native Qwen3.8-27B via OpenRouter | 86.0% (43/50) | 80.0% (40/50) | 86.0% (43/50) | **84.0%** (126/150) | 77.3–89.0% | 150 | 0 |
| Native Qwen3.5-9B via OpenRouter (proxy) | 80.0% (40/50) | 90.0% (45/50) | 92.0% (46/50) | **87.3%** (131/150) | 81.1–91.7% | 150 | 0 |
| Exact KVT mapped Qwen3.5-4B to Qwen3.8-27B | 58.8% (10/17) | 41.2% (7/17) | 47.1% (8/17) | **49.0%** (25/51) | 35.9–62.3% | 51 | 0 |

The exact native 27B arm completed the requested full 150-task suite at **84.0%**. The 9B arm completed 150 tasks at **87.3%**, but it is a proxy because OpenRouter did not offer the exact 4B source model. The exact mapped 4B→27B arm scored **49.0% on a clean balanced 51-task sample**.

## Task-matched comparison on the mapped 51-task slice

| Comparison | Mapped | Native comparison | Mapped wins | Mapped losses | Ties |
|---|---:|---:|---:|---:|---:|
| Native Qwen3.8-27B via OpenRouter | 25/51 (49.0%) | 46/51 (90.2%) | 2 | 23 | 26 |
| Native Qwen3.5-9B via OpenRouter (proxy) | 25/51 (49.0%) | 46/51 (90.2%) | 1 | 22 | 28 |

## Mapped termination accounting

| Domain | user_stop | timeout | max_steps | too_many_errors | infrastructure_error |
|---|---:|---:|---:|---:|---:|
| airline | 16 | 0 | 0 | 1 | 0 |
| retail | 9 | 2 | 1 | 5 | 0 |
| telecom | 15 | 0 | 0 | 2 | 0 |

## Integrity and provenance

- Exact mapped pair: `qwen3.5-4b__qwen3.8-27b`
- Mapper: `sup1k_s2_tok`, digest `fedaf565543273da`
- Generation path: `kvt_exact_mapped_cache`, multi-turn tools: `true`
- Source revision: `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- Receiver revision: `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`
- Protected customer GPUs 0–1 were not reassigned. Final health snapshot is in `manifests/mapped_service_health_final.json`.
- All clean final rows have non-null official rewards and zero infrastructure errors.

## Limitations

- OpenRouter did not expose the exact Qwen3.5-4B source model, so Qwen3.5-9B is reported only as a labeled native proxy.
- The exact mapped arm uses a deterministic balanced 51-task slice, 17 tasks per domain, rather than all 150 tasks because the endpoint was not stable under concurrent domain runners within the deadline.
- Mapped and native duration fields measure complete tau2 simulations, including user-simulator and tool turns, not isolated model latency.
- The abandoned concurrent mapped attempt produced 15 connection-reset infrastructure rows in retail; it is retained only as infrastructure evidence and excluded from model accuracy.

## Reproduction artifacts

- `PROTOCOL.md` and `manifests/campaign.json`: frozen protocol
- `results/native_qwen38_27b_openrouter/`: full exact native 27B results
- `results/native_qwen35_9b_openrouter_proxy/`: full labeled 9B proxy results
- `results/mapped_balanced_n51_serial/`: clean exact mapped sample
- `metrics.json`: machine-readable metrics and paired counts
- `SHA256SUMS`: integrity hashes
