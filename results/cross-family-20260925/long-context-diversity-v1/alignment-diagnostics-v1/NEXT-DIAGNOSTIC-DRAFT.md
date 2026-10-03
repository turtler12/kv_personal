# Candidate mechanism diagnostic — not approved or launched

The train/dev token-span audit found nearly constant fact-token multi-source overlap incidence across lengths. It does not establish the cause of long-context translation error. The existing full-prefix cache MSE increasingly weights filler as prefixes grow, but a harmful effect from that weighting is still a hypothesis.

After the frozen heldout recovery finishes, consider a small TRAIN-only cache intervention using the existing source/native-target capture shards and the already selected step256 translator. This proposal came from an independent read-only review of training/development evidence. Do not use the newly evaluated heldout identities, outcomes or error strata to select cases, positions, thresholds or training changes.

Proposed fixed sample: two predetermined examples for each length × filler-placement cell (24 examples total), ordered by existing training identifiers before examining checkpoint outputs. A smaller 12-example pilot is possible but gives less evidence. Training examples diagnose mechanisms; they do not establish generalization.

For each example, construct four recipient prefixes:

1. The unchanged translated cache.
2. The translated cache with positions overlapping the queried fact replaced by captured native target K/V.
3. The translated cache with the same number of deterministic filler-only positions replaced by native target K/V.
4. The full captured native target cache.

All other suffix tokens, positions, cache lengths, model parameters and decoding settings stay fixed. Stream and verify one compressed capture shard at a time. Do not persist another capture copy, recapture, train, upload tensors or load the source model. Record exact answer plus EOS, gold first-token NLL, token/span bindings and recipient forward traces. These hybrid arms intentionally use oracle target data and can only diagnose a mechanism, never certify source-only communication.

Interpretation to preregister: if the queried-fact substitution improves NLL substantially more than the matched filler substitution, investigate local translation or objective weighting. If only the full native substitution helps, investigate distributed/contextual translation. Similar effects from fact and filler replacement are ambiguous positional/cache sensitivity. Stop if captured-native continuation does not match an independently specified native reference.

Unresolved details must be fixed and independently reviewed before execution: how to reconstruct native captured keys in the correct rotary coordinate frame; native-reference parity; exact case list; fact-line boundary convention; deterministic filler controls matched for position and count without consulting outcomes; interventions on partial-overlap boundary tokens; thresholds for NLL effects and nonpositive full-native headroom; shared-base dependence; target model/runtime bindings; expected forward counts and actual resource admission. A training accuracy ceiling may leave only NLL sensitivity measurable. Do not infer that a successful intervention identifies a specific architectural cause.

Existing input bindings identified by the read-only review:

- Training cases: 2,367,425 bytes, SHA256 `cd6149c1ae5e7a49d255a60edb81f431de88b1523686ccf3ab6f819304c9fe7c`.
- Data manifest: 172,586 bytes, SHA256 `6d7613c896e72b45fdf982dadcdece9839b67953969baf8281fb9be7c44c624e`.
- Capture manifest: 252,715 bytes, SHA256 `057480920e2a0c5d83172c5974b9920be5165167e569c15366c7aa50acf9689c`.
- Capture storage implementation SHA256 `d9ca2035df50da6305583965ca735faff02f7617922fcae1603a65c6d42f902f`.
- Capture codec SHA256 `c911eccad4030874a3ad449ad24bf3d63aba5bdd0fcd7603d70fa42716d7b0e1`.
- Archived execution implementation SHA256 `1349c9239181f8c5f4dd40df1370268f6f1a7659094d8e9b893f2b0ab191ae73`.
- Selected checkpoint: 331,969,187 bytes, SHA256 `fe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae`.

These are proposed dependencies, not a complete validated executable manifest. Largest decoded capture shard is about175 MB; target weights about8 GB plus mapper and working tensors. The suggested10–14 GB memory envelope and10–30 minute time estimate for12×4 arms are unmeasured planning estimates. A prospective runner must preserve the existing canonical MPS lock, inspect live jobs, and explicitly admit its own disk/RAM budget. No extra GPU job may run beside the current recovery.
