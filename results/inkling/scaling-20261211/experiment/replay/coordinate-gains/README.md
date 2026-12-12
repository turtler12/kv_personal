# Coordinate-MSE scalar replay

This follow-up applies the per-head coordinate-MSE gains from ../../vectors/per-document.json. For each evaluated document, the eight gains per visit/state were fitted on the other five documents. It uses the same saved native queries, mapped prefix K/V, learned relative biases and attention sink as the frozen-scalar replay. Only the global cache scales differ. No selector runs.

| Cache variant | Relative output error | Change from baseline |
| --- | ---: | ---: |
| Original mapped K and V | 0.313204 | — |
| Coordinate-scaled K | 0.321346 | +2.60% |
| Coordinate-scaled V | 0.321252 | +2.57% |
| Coordinate-scaled K and V | 0.333771 | +6.57% |

Attention KL rises from 0.476176 to 0.492784 when keys receive the coordinate-MSE scaling. The main readout score pools squared residual and native energy within each document/visit before averaging. The paired document bootstrap intervals for absolute error increases are [0.00430, 0.01115], [0.00142, 0.01412], and [0.01027, 0.02949], respectively.

A secondary score normalizes each query/head before averaging. It falls slightly from 0.431104 to 0.428695 for keys and 0.428487 for values, and rises to 0.438839 for both. This emphasizes queries with smaller native output energy, so both metrics are retained in summary.json.

The six documents were previously inspected. The intervals resample the per-document scores conditional on the frozen cross-fitted gains. They do not re-fit gains within each bootstrap replicate. This is a diagnostic about how geometric fitting affects the saved attention queries. The QA lane evaluates generated answers separately.

Each candidate scales the already BF16-rounded mapped vectors and rounds once more to BF16. protocol.json and scales.json record all provenance. rows.json contains 432 measurements across six documents, eight visits and nine arms. verify_replay.py passed all identity, membership, shape and isolation checks and reproduced the original mapped baseline within 0.000001.
