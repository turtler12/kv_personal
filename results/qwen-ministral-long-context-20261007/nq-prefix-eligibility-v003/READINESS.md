# Fixed-prefix NQ CPU audit candidate

Prepared locally and verified: **67 tests passed, zero failures/skips**; Ruff and compilation passed. No SSH, deployment, download, corpus scan, model weights, model outcomes, or GPU work occurred. `preparation-verification.json` records exact file hashes and evidence. This candidate awaits independent review before the parent deploys it.

`audit_prefixes.py` extends a byte-identical copy of the reviewed v002 parser and resource supervisor. It determines both budget cutoffs from the full visible text, exact question/protocol, and source/target tokenizer offsets before measuring answer retention. It ends at an original whole visible NQ token, re-encodes both models, and shortens only from the beginning-fixed prefix's end until both caps hold. Conservative Unicode/NFC consumption anchors prevent interpreting a partial character as completely consumed. No answer-directed cutoff, padding, shifted window, or claim of a globally longest prefix is introduced.

The four preregistered cohorts are reported separately. Original annotation order, overlaps, duplicate spans, byte/token coordinates, and full document provenance remain intact. Original and retained source/target token positions, complete/partial/absent short sets and long support, distances from cutoff, and separate YES/NO support are recorded. A retained answer alone does not certify retained supporting evidence. Strict support remains preferred; no cohort is adopted.

Grouping uses original article/title identity and full visible content, never prefix hashes. Exactly every cluster touched by shard 0 rows 0–199 is reserved for DEV, following the pinned `PILOT-DOCUMENT-RESERVATION.json` clarification; this overrides the plan's imprecise “first200 pilot document clusters” wording. The summary constructs a deterministic feasibility witness for 24 DEV and 64 untouched FINAL clusters per budget, allows explicitly counted cross-budget sharing within each partition, and prohibits DEV/FINAL leakage. It does not create an adopted split or certify pending redirect/near-duplicate disjointness. Small-case exhaustive enumeration independently tests the allocation algorithm.

`prior-input-failures.json` preserves all seven original errors, IDs, shards and ordinals. No malformed UTF-8 byte spans are repaired. The auditor refuses a changed/disappeared known error and conservatively quarantines related article clusters using intact identity metadata. Full original input bytes remain available in the pinned Parquets.

Resource limits are unchanged: two CPUs/threads; 8 GiB RSS, address space and audit disk; 2 GiB maximum download accounting; 200-record/600-second pilot and 7,200-second cumulative execution including finalization. v003 permits **no downloads**: all seven existing v002 Parquets must pass exact pinned LFS SHA256 and size checks, then are hard-linked into the new work directory. The inherited streaming scan, bounded finalizer, transactional resume state, resource-cap terminal receipts, and CPU-only environment remain in force. Summary filename is `prefix-feasibility.json`.

The policy is locked before scanning and binds the parser, prefix auditor, local operator, emitted supervisor, adapters/tokenizers/runtime identity, exact unchanged prompt, design, preregistration, pilot reservation and error ledger. The wrapper uses exclusive local and remote per-stage intents; ambiguous SSH failures retain an error receipt and prohibit automatic retries. Full continuation requires an explicitly reviewed successful pilot receipt, exact work-file/code hashes, and a completed pilot supervisor. It cannot start merely because 200 records exist.

After independent review, the parent may run these explicit commands from the repository; **they have not been run by this task**:

```sh
python3 results/qwen-ministral-long-context-20261007/nq-prefix-eligibility-v003/lily_cpu_operator.py deploy
python3 results/qwen-ministral-long-context-20261007/nq-prefix-eligibility-v003/lily_cpu_operator.py launch --stage pilot
```

The wrapper uses `ubuntu@68.209.73.165`, the existing campaign `runtime/bin/python`, pinned Qwen revision `b968826d9c46dd6066d109eabc6255188de91218` and Ministral revision `62fe147ff09274aafff903249ac86f3e6c827a85`, and unchanged `src-v006` framing/alignment. Its work directory is `/home/ubuntu/qwen-ministral-long-context-20261007/nq-prefix-eligibility-v003/audit-fixed-prefix-v001`. After reviewing the pilot, recording `pilot-review.json` on that deployment, and binding its actual SHA256:

```sh
python3 results/qwen-ministral-long-context-20261007/nq-prefix-eligibility-v003/lily_cpu_operator.py launch --stage full --pilot-review-sha256 <actual-reviewed-receipt-sha256>
```

Remaining evidence: real pinned-tokenizer/pilot integration and reviewer inspection; no eligibility counts are asserted here. The existing Lily runtime has the dependencies and previously passed the inherited 8 GiB address-space tokenizer preflight. The local tests use synthetic offsets plus one already saved parser fixture. The exact quote/occurrence adapter still requires independent scoring validation and final-prompt re-audit: the intended metric is official original-span fixed-decision short-answer recall on the two-annotator extractive cohort, not generated-text exact match. No native-headroom, mapper-quality, 64-document gate, or source limit has been weakened.

Key SHA256 values:

- Prefix auditor: `a070e28bcad7741fed67007d387ba1d26b8970db25edfc2338cad76018e49bc8`
- CPU operator: `af233634d40bfde71bc40b4738d77885ece40631ed750556e195daf4a7f17b6b`
- Emitted supervisor: `67199c2f297816b8d9f6cd2c96614f88da5e442587796e4f62745b03b618bbde`
- Preserved v002 parser: `f33b14dac5a387869a72d93732ffbf25951783b334cf03689b79dde5d90a89f2`
- New tests: `9dcd491a854bce73d45c41a96bddbec97229f69609ab147be586c130b4d49f02`
- Design: `b610a23a9d6a3c3b6708c253061c8af666571cee49a25a8aab426d68a385483b`
- Preregistration JSON: `92a698095d13b190d0fd58e6dbfc6fa16411e74aaac01fb2748a8e55cd940a16`
- Seven-error ledger: `06d58de4eb2a9e77761ca319e9fd30cc9498803b48f2e05a91d2717a9a73590a`
