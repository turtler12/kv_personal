# Acceptance checks (set before held-out evaluation)

A functioning cache API is distinct from a useful quality/latency point.

- Integrity: source→mapped transfer performs zero target prefix tokens; canonical token hashes survive handoff. Same-model reinjection and repeated immutable-cache queries reproduce generation token IDs exactly. Every required case/arm is present; no silently dropped failures.
- Short-document quality: native32B exact-answer accuracy at least95%; mapped exact-answer accuracy at least95% and within5percentagepoints of native32B. Report each category and truncation separately, without treating task accuracy as native-trajectory identity.
- Context dependence: changed-fact source cache yields the changed answer in at least90% of question0 controls. No-context answers at most10% of those exact nonce-bearing questions. These tests concern this synthetic task family, not general accuracy.
- Performance: report warmed complete TTFT including small-model prefill, learned transfer and receiver first token. Only label a context-length bucket a speed/quality win when mapped medianTTFT beats native AND it answers every selected length-probe question that native answers. With only4documents ×3repeats, these length probes are exploratory; repeat runs are not independent quality samples.
- Reuse: compare against native32B reusing its cache too. Report total time and answer quality for both. No claim of savings from artificially repeated native prefill.

Checkpoint selection is based only on development exact answers plusEOS, then developmentNLL. Held-out results must never select a checkpoint or be relabeled after failure. Any further intervention uses a new named run and a fresh held-out dataset.
