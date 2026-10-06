# Alignment diagnostic: exact row collapse was not observed

The CPU diagnostic found **zero exact alignment-row collisions involving distinct target token IDs** across 1,967,456 training rows and 246,016 development rows. It covered all 512 prepared training contexts and 64 development contexts, with 4,608 queried fact spans. Independent checks reconstructed all 24 context aggregates and 52 outcome strata exactly.

Queried and preceding fact spans had no multiple-source averaging or early-endpoint mass. There was one row with source-token lookahead in 344/4,096 training questions and 40/512 development questions, always in the last physical record. Preceding spans had none.

Counting dense and sparse as one mapped output, development errors were 4/40 among questions with lookahead and 15/472 among those without. All four lookahead-associated errors repeat one factset/question at 4K and 8K in original and counterfactual contexts. The same geometry succeeds at 1K and 2K, and native Qwen has no error on those 40 questions. Seven of eleven mapped preceding-color errors have no queried or preceding endpoint mismatch. These dependent observations do not establish causation.

This weakens the specific hypothesis that identical sparse rows prevent the mapper from distinguishing the relevant target tokens. It does not rule out BF16 numerical collisions, shortcomings in contextual source features, mapper capacity, or alignment effects outside the measured fact spans. Source KV already contains causal history; token endpoints are not a measure of all available information.

The next candidate, `hardest-record-color-v1`, changes the training penalty from the preceding record's color to the strongest competing non-gold record color. That remains an experimental hypothesis. Parent, schedule, augmentation, inference, selector and acceptance gates stay fixed, as specified in [the prospective plan](dev-next-iteration-analysis-v13.md).

The diagnostic took 34.72 seconds on the original host's CPU. It loaded no models or checkpoint payloads, initialized no CUDA context, and accessed no final data. Only aggregate/hash metadata was retrieved. These are adaptive synthetic eight-record recall data, with eight shared development factsets per length and all 1K–8K lengths represented in training.

Evidence: [result](remote-evidence/alignment-identifiability-v1/RESULT.json), [geometry review](remote-evidence/alignment-identifiability-v1-geometry-review.json), and [independent metadata review](remote-evidence/alignment-identifiability-v1-independent-metadata-review.json).

RESULT SHA256: `97c2d22d1da8d0b40ac7b974ab5e25ecca18a9cf8c4a2c445a361a60fc5025ec`.
DONE SHA256: `b71f290c62260421e837e573f17201b12da4c773b660efc0ce0368c4afb694bf`.
