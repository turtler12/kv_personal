This additive postprocessor preserves the frozen retry producer and its original
consumer. It repairs three local-publication assumptions exposed in order by the
actual collected evidence:

1. the legacy consumer accepts only the original study-root basename;
2. scoring proofs hash `[target_ids]`, while rendered target bindings hash the
   flat `target_ids` list; the token lists and both digest conventions are now
   crosschecked explicitly; and
3. terminal measurement bindings contain remote absolute paths, while replay
   computes local retrieved paths; the exact remote path is validated and the
   bytes/SHA must equal the local file before comparison.

The protocol, producer evidence, scientific metrics, thresholds, and decision
arithmetic are unchanged.
