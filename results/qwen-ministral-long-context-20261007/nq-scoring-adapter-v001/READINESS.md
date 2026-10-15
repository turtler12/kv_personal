# NQ quote projection and fixed-decision scorer

Local preparation passed **62 offline tests**, including **8,880 adversarial comparisons** against the exact pure predicates extracted from pinned official NQ sources at `fb26a3073b1fe636c97302890a27b491d6530130`. Official fixed-decision precision/recall/F1 also agree over those cases. Ruff and compilation pass. No deployment, SSH, corpus scan, downloads, model outcomes, weights, GPU work, or new dependencies were used.

`projection.py` accepts exactly retained displayed prefix, retained original-token-to-character sidecar, and raw generation output. It never receives gold. Exact boundary-aligned occurrences include overlapping matches and are ordered left to right. Original NQ token endpoints are emitted; byte endpoints are always `-1`. No normalization, fuzzy matching, answer repair, gold-assisted occurrence choice or overlap merging occurs. Only exact duplicate predicted span entries are deduplicated.

The model prompt is unchanged, byte for byte: `prompt.txt` SHA256 `679012dc5edd7b9fd69840c2beeed8e07ad6ff929713f9f5bb8fd8d195660688`. `protocol.json` freezes the strict schema and source/code hashes. JSON must contain only the exact fields for spans, YES/NO or abstention; duplicate keys, prose/fences, nonfinite values, boolean/float occurrences, missing or conflicting fields, and unmatched quotes fail. A failed member invalidates the complete prediction rather than preserving partial credit.

The raw-output envelope is `RawModelOutput(text, finish_reason, token_ids, eos_token_ids)`. The future harness must record actual generated IDs including the final EOS and the protocol's EOS IDs. Accepted stop requires `finish_reason="stop"`, a final observed EOS and no earlier EOS. `length` and `error` always produce explicit failed-null predictions even if the text is complete JSON. Text alone cannot prove complete generation. Current `FrozenLM.decode` already returns generated IDs and its ended flag; future integration must derive this envelope from that evidence. Custom stop strings are unsupported because the current decoder uses EOS. Integration is **not yet admitted**.

The sidecar preserves original indices with `None` for removed markup, contains complete retained visible spans only, covers the displayed prefix exactly, and excludes all suffix spans. Future harness code must trim its full-document audit sidecar to the retained prefix without rebasing original token indices. Invalid host sidecars raise an infrastructure error rather than silently lowering model accuracy. Every projection binds prefix, sidecar, raw output and termination hashes.

`fixed_decision.py` takes the completed projection and **all original annotations afterward**. It implements the pinned two-annotator answerability and exact complete span-set predicate at constant confidence `1.0`, with null long answers. Annotation order, duplicate/overlapping gold spans and original alternatives are left untouched; votes count annotations. A prediction may match any one original alternative once the two-vote answerability condition holds. Rows record the original annotation-array count/hash, which future integration must verify against the immutable source, without filtering by prefix retention or cohort.

`aggregate` requires exactly one scored row for every expected host-supplied example ID and enforces at least two original extractive annotations by default. Explicit abstentions and malformed/truncated failures remain in the denominator and are reported separately. Fixed-decision recall equals correct cases / all cases on that prespecified answerable cohort. Precision/F1 are computed at the same fixed decision; no confidence-threshold search is implemented. Exploratory general-NQ equivalence tests explicitly disable the primary-cohort assertion and the output records that distinction.

A syntactically valid but semantically incomplete span set cannot be recognized without gold. It remains an answered prediction and scores incorrect under official complete-set equality; the projection adapter does not invent missing spans or turn this into a gold-informed abstention. Invalid/truncated span lists become failed-null. Both retain their cases in the denominator.

All arms, including wrong-source and no-context, must use the **same original target retained prefix and sidecar** for this document-assisted postprocessing. It is not receiver model context prefill. The common occurrence ambiguity remains a baseline confound. Future end-to-end latency must include sidecar handling and projection, and per-case hashes must prove the common document input.

Remaining gates: independent adapter review; actual generation-envelope/harness integration and latency accounting; immutable cohort/provenance binding, near-duplicate and split review. No inference operator or model pilot is provided or admitted here, and no quality/adequacy conclusion follows from these tests. The existing 256-token reserve, prefix length bands, source limit and campaign quality thresholds remain unchanged.

Validation command:

```sh
research/kv-transfer/.venv/bin/python -m pytest -q results/qwen-ministral-long-context-20261007/nq-scoring-adapter-v001/test_scoring.py
```

Key SHA256 values (all files in `preparation-verification.json`):

- Projection: `63b7bcc69961570c1ecccbc85cc1dbe57d622ed5049d610455980eaf25b60d0a`
- Fixed-decision scorer: `b916dfca3fac5ce4812c7cd903c64e55534fda235d0d9dd6df49d1e943ea4519`
- Protocol: `4df7c046d8a1f08e00a9452eba397629751a63f32dc65a757cea206f3177df41`
