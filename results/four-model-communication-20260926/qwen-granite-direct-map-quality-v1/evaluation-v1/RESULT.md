# Qwen3 → Granite: fixed direct-map warm start worsened fidelity

The fixed comparison is complete and independently accepted. Replacing normalized-depth layer selection with the frozen direct map did not meet any predeclared relative or absolute fidelity gate. The result closes this map-only warm-start contrast; it does not qualify a route.

The direct-map arm began from the accepted common 2,496-update checkpoint, changed only the selected-layer map, and received 960 pure-KL updates with a fresh optimizer. The matched normalized-depth control is the already accepted 3,456-update historical endpoint and was not retrained in this study. This inherited asymmetry matters: the direct arm warm-started floating weights and normalization buffers learned under normalized-depth selection.

Evaluation used the same 64 fresh, article-disjoint DEV cases for both candidates: 32 per approximate prefix-length bucket and 64 scored continuation tokens per case. At approximately 256 prefix tokens, mean KL was **0.5855** for normalized depth and **6.0008** for the fixed direct map; native-relative mean NLL gap was **0.1778** and **5.3785**. At approximately 512 tokens, mean KL was **0.7031** and **6.1048**; mean NLL gap was **0.2630** and **5.4702**. Lower is better. Direct-map training ended with mean KL **6.1119** over its final 64 updates, supporting lack of recovery during TRAIN rather than a heldout-only generalization failure.

The direct map won **0/32** paired KL comparisons in each bucket, below the required **20/32**, and beat all source controls in **0/32** cases in each bucket. Native parity passed for every candidate row. That parity verifies the native-reference path; it does not show that mapped-source controls were effective. The dashed `0.02` lines are descriptive absolute KL and NLL-gap references. These values are distribution and likelihood metrics, not accuracy percentages.

![Accepted fixed direct-map comparison](comparison-v1.png)

Evidence: `comparison-v1.json` SHA-256 `84e3097f87afee12425726c0d0d367fb4b81697bcacd0ddb626211cebd5baa4e`; independent comparison review `4965aad872f18d9b3fe77c4d17fdccaf057900eadd0cf7ecd99a3b67bafc1cd9`; evaluation acceptance `cf15aafed5e8600c45c33c490f2cfcbe51ab87517590956d9b16f19f763c83c4`; training updates `cca2624e8f0659bb4616cc7308b34ec724b4720e3bcbd382310b36d05bab6e48`.

No speedup, mechanism, globally optimal correspondence, or global map is established. No coefficient, seed, checkpoint, or map sweep is implied, and the exposed DEV cohort will not be reused as fresh validation.
