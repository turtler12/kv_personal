# Scalar experiment on compact-grid-v4

Eight fit documents supplied new scalars. Twelve other documents supplied the reported replay scores. Both groups were selected by SHA-256 of document ID before fitting. The test documents belonged to the frozen parent's historical calibration set and had previously been examined. This is a diagnostic on existing captures.

The current parent keeps native compact Small keys and adds a Mini-conditioned correction to values. This experiment scales whole compact interior vectors. The native opening and suffix retain their original vectors. It uses eight global banks and all eight KV heads. Each selected query uses the stored Small query, position bias, sink, and full causal key population. Native reconstruction matches the captured kernel output with maximum normalized squared error 0.00000104.

Key gains minimize pooled native attention KL on a predefined grid. Value gains minimize normalized attention-output error with baseline keys, a 1% ridge toward one, and positive bounds [0.5, 1.5]. The same fitted value gain is reused in the combined arm.

Mean attention-output normalized squared errors across twelve documents and 64 cells per document were 0.208572 for baseline, 0.211787 with key scaling, 0.209582 with value scaling, and 0.213314 with both. Key scaling reduced attention KL from 1.676223 to 1.668720, while increasing output error in all twelve documents. Value scaling improved three documents and worsened nine. These fitted gains provide no reason to replace the parent's unit scales based on this replay.

`run.py` implements and records the experiment. `protocol.json` identifies the cohorts and parent hashes. `gains.json` contains all scalar choices. `fit-rows.json`, `test-rows.json`, and `per-document.json` preserve the measurements. `dimensions.json` records lengths and captured query shapes. `verify.py` checks all cells and computes paired document bootstrap intervals in `verification.json`. `summary.json` gives aggregates. No answer generation or inference latency was measured in this supplementary lane.
