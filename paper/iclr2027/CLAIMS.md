# Claim and evidence ledger

| ID | Proposed claim | Evidence | Status / boundary |
|---|---|---|---|
| C1 | Static mapping preserves coarse task quality but not native trajectories | Paper-scale 1.7B→4B: top-1 0.65, retention 0.9123, rollout prefix 2.45 | Supported for tested pair |
| C2 | Hidden-state cosine is insufficient for bridge selection | Boundary-12 bridge: ~0.99 cosine, top-1 0.4792, negative KL-gap recovery; exact oracle recovery 0.891 | Supported, avoid universal impossibility language |
| C3 | Mapping damage is diffuse | Causal replacements require 24/36 layers for 80% recovery | Supported for tested pair |
| C4 | V is a larger bottleneck than K | Lower V R²; V oracle splice recovered 3.4× more than K splice | Supported for tested pair |
| C5 | Current literal KV transfer does not improve end-to-end latency | Final summary verdict `functional_but_slower`; same-geometry 8K 9.57 vs 26.37 committed tok/s | Supported negative result |
| C6 | Runtime can deliver speculative gains under a valid positive control | 8B→32B-AWQ: 12/12 exact, 1.217× geometric-mean speedup | Control only, not KV-transfer gain |
| C7 | Learned conditioning improves offline agreement but not latency | 0.713→0.806 held-out top-1; no end-to-end latency win | Supported, label prompt count and runtime |

## Forbidden extrapolations

- “KV transfer is faster”
- “0.99 cosine proves representations are aligned”
- “Mapped-verifier acceptance equals native-target acceptance”
- “The method achieves 1.217×” when referring to KV transfer
- Universal impossibility claims beyond tested models, mappings, contexts, and runtimes
