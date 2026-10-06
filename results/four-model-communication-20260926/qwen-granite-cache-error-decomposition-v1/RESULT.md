# Qwen → Granite cache-error diagnostic

The fixed GH200 run completed in 264.589 seconds. Its saved output passed independent replay against the frozen protocol. This closes the diagnostic; it does not qualify a communication route.

![All 40 target layers](decomposition-v1.png)

The orange endpoint has substantially larger cache reconstruction errors at most layers than the blue control, in both prefix-length buckets. Across the 40 layers, its mean key error is lower at only two layers and its mean value error is lower at only one layer per bucket. Error is squared prediction error divided by native cache variance, averaged over the 32 cases in each bucket; lower is better. These values are not answer-accuracy percentages.

This is consistent with the preceding held-out evaluation, where the direct-map endpoint lost all 64 paired comparisons. Mean mapped/native KL was 6.0008 versus 0.5855 at approximately 256 prefix tokens and 6.1048 versus 0.7031 at approximately 512 tokens. That failed evidence remains preserved under `../qwen-granite-direct-map-quality-v1/evaluation-v1/`.

Both the trained weights and source-layer map differ between the endpoints in this figure. Their difference therefore does not isolate the causal effect of changing the map. Code inspection also shows that the prior map intervention retained the input means, scales, and learned transforms associated with the original source layers. A separate experiment with common weights is needed to test that explanation.

## Measurement and verification

- 64 already-exposed cases, 32 in each fixed prefix bucket; two frozen endpoints.
- 128 case executions and 10,240 scalar measurements covering all 40 target layers, keys and values. No layer selection or ranking.
- FP32 predicted content before target rotary position encoding, compared with isolated native prefix content. Squared errors and variance sums use fixed FP64 accumulation.
- Native parity and physical source-zero controls validated. Wrong-source and seeded controls are inherited from the accepted preceding evaluation; this run makes no new efficacy comparison.
- 134 resource records, clean exit and reaping, released task lock, and no remaining research GPU owner.
- 131 historical tensor identities checked using stat metadata; no historical tensor hashes, copied tensors, or new tensor files.

Source summary: `summary-v1.json`, SHA-256 `50dce2b44aaf169bd534839eaf5aeb3162fe23f846b748f5e5e791aa9b33f50e`.

Independent acceptance: `diagnostic-independent-acceptance-v1.json`. Reproduction: `plot_decomposition.py`. Raw collected metadata: `collection-v1.stdout`.

The four-model objective remains incomplete: **0 of 48 required routes are qualified**.
