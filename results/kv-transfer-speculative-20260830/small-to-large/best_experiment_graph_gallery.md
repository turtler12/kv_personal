# Best small-to-large KV experiment

**Setup:** Qwen3-8B prompt prefill → direct KV expansion into Qwen3-32B → 256-token target repair → proposal width 1. Four held-out 8K WikiText prompts, two measured repetitions.

## 1. Latency fingerprint

Every arm and prompt, split into TTFT and end-to-end latency.

![Latency fingerprint](best_experiment_1_latency_fingerprint.svg)

## 2. Efficiency constellation

TTFT, committed TPS, and total latency in one performance map.

![Efficiency constellation](best_experiment_2_efficiency_constellation.svg)

## 3. Fidelity ledger

Exactness, acceptance, and all 32 token decisions for every mapped run.

![Fidelity ledger](best_experiment_3_fidelity_ledger.svg)
