# Qwen3 KV-transfer POC verdict: quality_failure

| Category | Gate | Observed | Threshold | Result |
|---|---|---:|---|---|
| implementation | existing_controls_passed | True | must be true | PASS |
| implementation | compatibility_passed | True | must be true | PASS |
| implementation | target_cache_reinjection_passed | True | must be true | PASS |
| implementation | negative_controls_detected | True | must be true | PASS |
| implementation | finite_held_out_r2 | True | must be true | PASS |
| implementation | mapper_serialization_deterministic | True | must be true | PASS |
| quality | mapped_perplexity_ratio | 1.2384589760951894 | <= 1.25 | PASS |
| quality | mapped_top1_agreement | 0.65 | >= 0.8 | FAIL |
| quality | mapped_beats_direct_kl | 10.872875637453712 | > 0 lower-is-better improvement | PASS |
| quality | mapped_beats_direct_perplexity | 2728833.3249566224 | > 0 lower-is-better improvement | PASS |
| quality | mapped_beats_direct_attention_cosine | 0.740505951572179 | > 0 higher-is-better improvement | PASS |
| quality | mean_floor_normalized_retention | 0.9122882333933434 | >= 0.8 | PASS |
| latency | transfer_p50_ms_at_8k | 1000000000000.0 | <= 250.0 ms | FAIL |
| latency | transfer_p95_ms_at_8k | 1000000000000.0 | <= 400.0 ms | FAIL |
| latency | speedup_p50_at_8k | 1.0 | >= 2.0x | FAIL |
| latency | speedup_p95_at_8k | 1.0 | >= 2.0x | FAIL |
