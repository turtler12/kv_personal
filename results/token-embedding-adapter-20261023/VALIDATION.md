# Acceptance validation

| Requirement | Check | Observed result |
|---|---|---|
| Controlled embedding hypothesis | Parsed both typed run configs after excluding their output `store_tag` | Exactly one run-defining difference: `learned.token_embedding_conditioning` false → true |
| Default compatibility | Full focused suite in the hannah environment | 57/57 tests passed |
| Real GPU training path | Two-train/two-held-out production-geometry smoke through `kvt learn` | Completed on 4×H100; Stage-1 cache hit; embedding artifact saved and reloaded |
| Matched pilot training | Public `kvt learn` with shared Stage-1 base, docs, seed, geometry, and optimizer | Both ten-step fits completed; baseline KL 0.4516, embedding KL 0.4611 |
| Public quality interface | `kvt evaluate-benchmark`, m128+sink1, letters, ctx split, n=150 on each benchmark | QuALITY 0.4733 → 0.4800; ContractNLI 0.4800 → 0.4800 |
| Paired quality inference | Joined committed per-example caches by exact item ID and bootstrapped 10,000 times | Pooled delta +0.0033, CI95 [-0.0100, +0.0167], 3 wins / 2 losses / 295 ties |
| Serving integration | Public `tools/ttft_bench.py`, 32K, m128, 3 reps | Baseline 1,388.5 ms; embedding 2,030.5 ms; +46.2% |
| Reproducible report | Re-ran `python analyze.py` from committed raw files | `summary.json`, PNG 2500×782, and SVG reproduced |
| Resource cleanup | Queried all four GPUs after experiments | All GPUs idle with 0 MiB allocated |

The feedback loop rejects the direct additive embedding branch for deployment: it is quality-neutral within paired uncertainty, does not improve held-out KL, and materially worsens TTFT. The result does not reject training-only embedding supervision or sparse/gated variants.
