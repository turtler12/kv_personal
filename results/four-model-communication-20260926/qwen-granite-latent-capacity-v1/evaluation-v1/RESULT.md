# Qwen-to-Granite: independent rank-64 capacity result

**Result: the fixed capacity intervention did not pass its predeclared quality gates.** The execution evidence was independently accepted; this is a valid negative result. No route is qualified and no latency benefit is established.

Both arms started from the same accepted 2,496-update checkpoint and received 960 additional matched updates, ending at 3,456 each. The treatment added an independent rank-64 encoder, token alignment path, and decoder (15,728,640 parameters). It was evaluated on a previously frozen 64-case cohort with 32 cases in each prefix bucket. Both candidates shared native references and source inputs.

- approximately-256: mean mapped-native KL 0.527382 → 0.528145; improvement -0.000763, below the required 0.10. Strict paired KL wins 13/32, below 20/32. Mean mapped-NLL gap 0.174915 → 0.173684.
- approximately-512: mean mapped-native KL 0.639287 → 0.638130; improvement 0.001157, below the required 0.10. Strict paired KL wins 16/32, below 20/32. Mean mapped-NLL gap 0.326155 → 0.326103.

Native parity passed for all cases. The treatment beat all three source controls on 31/32 and 32/32 cases. It had no paired NLL degradations exceeding 0.10; these preservation checks do not offset the failed improvement gates. Both candidates remained above the descriptive 0.02 KL and NLL references in both buckets.

The added branch was active on all 64 cases: its scaled target-cache contribution norm ranged from 31.168 to 55.722. The near-zero quality change therefore cannot be explained solely by an identically zero branch. This experiment does not establish why the change failed, whether another rank would help, or whether the layer mapping is optimal.

The evaluation took 287.542 seconds on the GH200 and produced 128 candidate measurements, each containing five arms scored on 64 tokens. Resource limits, frozen-model/checkpoint checks, source-only input proofs, native-reference ordering, and strict-zero cleanup passed. The collector hashed each of the 64 new native-reference files once and only stat-checked the 64 historical sources and three checkpoints.

The fixed contrast ends here. Preserve both checkpoints and all evidence. Do not extend training, alter the gates, select a different checkpoint, or reuse this exposed cohort to claim a fresh validation. The separately predeclared OLMo-to-Granite primary-capacity study continues.

Evidence: [comparison](comparison-v1.json), [independent execution acceptance](evaluation-independent-acceptance-v1.json), [physical closure](evaluation-physical-closure-v1.json), [predeclared proposal](../PROPOSAL.md).
