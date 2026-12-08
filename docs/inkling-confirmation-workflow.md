# Once-only sealed confirmation

**Prepared, not released.** Confirmation payloads have not been opened and no
confirmation model request has been made. The detached CPU supervisor waits for
a frozen selection request; creating the runner does not release the panel.

## Supported policy and acceptance

The executable path is the frozen **length-only bounded selective service**:
original context below 1,024 tokens uses genuine native Small, before any donor
forward. Longer prompts use the unchanged lexical selector, at most 2,048 Mini
input tokens, 32 genuinely translated slots, the verified 12-token native Small
opening, and the frozen native evidence/question suffix. These are changed-input
causal donor states, not full-original-context states. Native fallbacks and actual
transfers are reported separately. The original full-donor routing policy is not
automatically interchangeable with this runner.

Before opening sealed data, the runner requires:

1. **All 64 official development scores** and their immutable R2 readback receipt.
   It recomputes candidate-minus-native-Small macro gap ≥ −3 percentage points and
   retention ≥95% of native Small's full-credit answers. It reports the paired,
   task-stratified document-cluster interval and loss count. With 49 native
   full-credit development answers, at most two may be lost.
2. **Positive measured speed for this exact real-transfer policy.** Three matched
   native/transfer prompt pairs must have successful source QKV capture and all
   eight actual receiver-load/suffix receipts. The full client-clock median ratio
   and median paired ratio must both exceed 1. The clock includes selection,
   donor, native head, mapping, transfers, and receiver. A 1K native-fallback
   timing cannot qualify. This small timing sample is not a population guarantee.
3. Frozen source, tokenizer, generation/scorer settings, model revisions, training
   provenance, checkpoint index and all 288 actual tensor hashes. The checkpoint
   is trained only on the original day1 documents. The runtime request pins both
   development and timing receipts and the complete runtime configuration.

These gates are mandatory **before** confirmation, not merely prerequisites for
a later speed claim. Passing development does not promise confirmation success.
No candidate changes or repeated confirmation attempts are allowed after release.

## Runnable remote deployment

Authoritative host: `ubuntu@209.20.157.40`.
Run root: `/home/ubuntu/inkling-mini-day1/confirmation`.
Supervisor: `python -m scripts.inkling_confirmation_run --root ROOT`.
The staged code, image, models, scorer environment, R2 access, and GPU lease are
remote; the laptop is not required. The supervisor uses
`/home/ubuntu/inkling-mini-day1/postqa-gpu.lock` and verifies actual GPU idleness.

`runtime-config.json` pins the deployed source files, source archive, checkpoint,
public development plan, tokenizer, unchanged quality config, and official scorer
files. Once a candidate is selected and both evidence sets are complete, create
`release-request.json` **exclusively** with this schema (actual hashes required):

```json
{
  "runtime_config_sha256": "semantic digest of runtime-config.json",
  "development_directory": "/absolute/path/to/complete/bounded-service-dev64",
  "development_receipt_sha256": "SHA256 of its verified.json",
  "timing_directory": "/absolute/path/containing/evidence.tar/complete.json/verified.json",
  "timing_receipt_sha256": "SHA256 of its verified.json"
}
```

The runner verifies the request, publishes `freeze.json` with SHA readback, and
exclusively creates/publishes `release-intent.json`. Only then does it download and
open the sealed archive. An existing release intent blocks an automatic second
run. Per-phase and per-batch exclusive intents also block uncertain generations
from being silently retried. Failures preserve evidence for an audit.

After release, the fixed sequence is:

1. Prepare original prompt IDs from the frozen manifest and token ledger.
2. Prepare lexical long-case jobs and audit/reuse the physical native opening.
3. Generate native Mini64 (TP1, batch8), then native Small64 (TP8, batch8).
4. Capture only the selected long Mini inputs (TP1), map on CPU, and generate
   their Small responses (TP8, mapped batch1).
5. Reuse native Small responses for the declared short fallbacks, label them
   explicitly, and score/compare all three arms on exactly the same 64 UIDs.

Temperature0, seed42, thinking-off templates, and original 2048/4096 generation
budgets remain unchanged. No evidence-only confirmation queries or refitting are
performed. Each evaluated arm has at most64 answers; the service has only the
actual long-case transfer queries. Forward-only donor work is counted separately.

The implementation interfaces are:

- `kvt_vllm.inkling_pilot prepare --kind quality --manifest ... --ledger ...
  --config ... --output ...`
- `kvt_vllm.inkling_confirmation_selective --native-plan ... --tokenizer ...
  --directory ... --opening ... --checkpoint ... --release-freeze ...`
- `kvt_vllm.inkling_native_batch --plan ... --directory ... --arm small|big
  --model ... --revision ... --tp 1|8 --batch-size 8 --batch-tokens 1024`
- `kvt_vllm.inkling_selective_donor capture` followed by `map`, then
  `kvt_vllm.inkling_quality_round` with only `mapped_replay`, mapped batch1.
- `scripts.inkling_confirmation_score --run ... --wrapper ... --scoring-config ...`

The supervisor supplies the complete frozen argv and read-only mounts. No
manually assembled command is necessary after a valid release request.

## Sealed data and publication

Canonical R2 base:
`r2:onetriangle-research/inkling-2/mini-to-small/day2-20261208/`.
The existing sealed archive is `frozen-panels/panels.tar.gz`.

| Artifact | Previously frozen SHA256 |
|---|---|
| Archive bytes | `60e2fd15ba21439ab5da762b25e7b10f4434a7382bcf111fdf645e16ec5caca8` |
| Confirmation manifest bytes | `ed2d879bef27d0ec2f05c6b8ea413a076f49fb04b38569937b34a62e2d1cd4ac` |
| Confirmation semantic hash | `45aa40e2a714c7b8705463fff5c1f0e6de47f1b566239cebf4110cb771e64591` |
| Confirmation ledger bytes | `11045bd20e363a69a48905630c03a4e31166d22f7b48c2ceee450a828b757e7f` |

Official BigCodeBench execution uses the existing isolated CPU scorer, matching
source rows, pinned environment, and successful gold controls. Final pairing
rejects missing/duplicate UIDs, changed settings, wrong source plans, missing
physical receipts, or the wrong loaded mapper.

Successful raw answers are backed up in immutable groups of8 under
`confirmation/incremental/`, with UID and response SHA and explicit partial,
unscored status. Final `confirmation/final/` contains all original questions,
Mini/Small/service raw and parsed answers, gold, official scores, actual work,
identity/load receipts, paired losses/gains/budget flags, component quality,
complete summary, and readback receipt published last. The one-conversation
LoCoMo uncertainty limitation remains explicit. A failed confirmation remains a
failed result; it is not reused as another development panel.

## Preparation validation

The actual pinned CPU image prepared the public development64 successfully:
32 long jobs and32 native fallbacks, eight-rank opening tensor SHA audit, zero
model queries. The official exporter/scorer processed the four existing public
selective outputs without new generations. Fixtures cover qualified/rejected
quality/timing, fallback rejection, exact paired identity, absent-request waiting,
release ordering, failed R2 publication, and duplicate release prevention.
