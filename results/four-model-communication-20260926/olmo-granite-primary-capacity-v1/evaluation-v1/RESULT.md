# OLMo-to-Granite: independent primary-capacity result

Classification: **PRIMARY_CAPACITY_INTERVENTION_NOT_SUPPORTED**. Execution was independently accepted. No route is qualified and no speedup is established.

Both arms started from the same initialized translator and received 2,048 matched updates. The treatment added an independent rank-64 encoder/alignment/decoder branch. Evaluation used a fresh, previously frozen 64-case cohort with 32 cases in each prefix bucket and shared native references.

- approximately-256: mean mapped-native KL 0.709445 → 0.693525; mean native-relative NLL gap 0.149243 → 0.127458. Paired NLL wins 22/32; all-source-control wins 32/32. Relative gates passed: False; descriptive absolute references passed: False.
- approximately-512: mean mapped-native KL 0.723542 → 0.699108; mean native-relative NLL gap 0.346169 → 0.327436. Paired NLL wins 19/32; all-source-control wins 32/32. Relative gates passed: False; descriptive absolute references passed: False.

The unchanged relative gates require treatment mean NLL gap ≤0.10, at least 20% mean NLL-gap reduction (with the frozen zero-denominator rule), at least 24/32 paired NLL wins, mean KL at most 1.05× control, at least 31/32 joint source-control wins, at most three NLL degradations above 0.10, and full native parity in each bucket. The 0.02 mean KL/NLL references are reported separately.

This single contrast ends here regardless of result. Preserve both endpoints and all evidence. Do not extend this training, change the gates, select a different checkpoint, or reuse this exposed cohort as fresh validation.

Evidence: [comparison](comparison-v1.json), [independent execution acceptance](evaluation-independent-acceptance-v1.json), [physical closure](evaluation-physical-closure-v1.json), [predeclared proposal](../PROPOSAL.md).
