This additive postprocessor preserves the frozen candidate-v5 comparator and
repairs two consumer-only assumptions exposed by the completed run:

1. continuation proofs hash the nested token batch (`[target_ids]`), while the
   rendered row binding hashes the flat token list;
2. a relocated postprocessor must validate the protocol-bound frozen comparator
   by content rather than claim that its own path is the protocol postprocessor.

No producer, metric, threshold, or decision rule is changed.
