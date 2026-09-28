# Cross-family source-only prefill campaign

Started 25 September 2026. User requested an iterative GPU experiment that
transfers useful cache state between different architectural families.

## Verified outcome

**PASS: TinyLlama-1.1B → Qwen3-4B source-only prefill on eight-record synthetic
recall.** A learned 82,649,088-parameter translator connects frozen models with
different tokenizers, layer counts, KV head counts, head dimensions, and RoPE.
Both remain decoder Transformers; this does not establish arbitrary architecture
or general-language transfer.

- Fresh third held-out iteration: **187/192 (97.3958%)** transferred-cache answers
  versus **192/192 native**, a 2.6042 percentage-point gap. All twelve unchanged
  acceptance gates passed. Split-native matched all 192 native answers.
- Swapped source facts produced the counterfactual answer in **191/192** cases
  and the original answer in 0/192. No context scored 18/192; zero cache 0/192.
  All transferred-cache target forwards skipped native context prefill.
- A **separate Qwen-only process** imported a 13,588,233-byte cache, answered the
  excluded warmup question correctly, and produced bit-identical first-token
  logits (maximum difference 0). Target forward lengths were `[15, 1]` for a
  92-token prefix cache. It received no original context text or source model.
- Median transferred end-to-end TTFT was 278.81 ms versus native 258.33 ms;
  the paired median native/transferred ratio was 0.923. **No acceleration was
  observed** on this short-context M2 Max pilot.
- Focused verification: 44 tests passed, Ruff passed, and Pyright reported zero
  errors. Earlier failed held-out runs remain preserved below.

Evidence: [acceptance report](../results/cross-family-20260925/mps-heldout-v3/acceptance-report.md),
[raw held-out rows](../results/cross-family-20260925/mps-heldout-v3/heldout-rows.jsonl),
[frozen protocol](../results/cross-family-20260925/frozen-heldout-v3.json),
[fresh-process comparison](../results/cross-family-20260925/mps-receiver-v1/fresh-process-comparison.json),
and [reproduction instructions](cross-family-prefill-usage.md).

The selected local adapter is
`results/cross-family-20260925/mps-train-v8-lower-lr/best.pt`, step 512, SHA-256
`9abcc5dec735d82cff0f226833657272daddda35acecb28b24d8164b488455ad`.
Its source-only inputs use overlap alignment; optional key normalization and
right-edge alignment were not used for this result.

Qwen3-14B weights are staged on the GH200, but the larger experiment has not run.
Automatic approval review rejected uploading private experiment source to the
remote host because explicit payload export authorization and host trust had
not been established. Local GPU work completed through the authorized fallback.

## Experiment contract

- Small pilot: TinyLlama-1.1B (Llama architecture, SentencePiece tokenizer) to
  Qwen3-4B-Instruct-2507 (Qwen3 architecture, different vocabulary and KV layout).
- Larger intended receiver: Qwen3-14B. Promotion requires fresh measurements;
  a pilot is not evidence for the larger model.
- Use the existing GH200 at 192.222.58.253, with about 70 GiB initially free.
  Preserve the existing video service and all other experiments.
- Both pretrained models remain frozen. Learn a cache translator from source
  keys/values only; target token offsets and positions supply alignment, not
  target token embeddings or native target prefix cache at inference.
- Remove source rotary positions, align raw-text spans, map layers/channels,
  then apply target rotary positions. Train on native-target cache supervision
  and target next-token behavior. Native prefill is allowed for offline training
  and explicit reference/control arms only.
- The target transferred arm processes only the question/suffix and generation.
  Record target forward lengths to prove context prefill was skipped.
- Freeze development-selected settings before fresh held-out testing. Preserve
  every failed run. Synthetic recall proves only bounded communication; broader
  text continuation and larger-scale performance require separate evidence.
- Compare native target, exact split-native cache, mapped source cache,
  no-context, zero cache, and wrong-document source cache. Score with independent
  generated gold answers. Report source prefill plus mapping plus target suffix
  latency, not mapping time alone. Do not claim speedup unless measured.

## Sources and distinction

[C2C](https://arxiv.org/pdf/2510.03215) demonstrates learned cross-family cache
communication but also uses receiver-native prefill. Its
[official implementation](https://github.com/thu-nics/C2C) therefore does not
by itself satisfy source-only prefill replacement.
[Mixture-of-Translators](https://arxiv.org/pdf/2607.28979) motivates learned
cache translation and behavioral supervision; its cross-tokenization limitation
requires a new alignment experiment here.
[Cross-Model KV Cache Transfer](https://arxiv.org/abs/2608.03893) motivates
content-space key mapping, but its matched-cache-geometry experiments do not
establish this heterogeneous pair's success.

## Implementation plan

1. Standalone offset-alignment utility with split/merge/Unicode coverage tests.
2. New bounded capture/train/evaluate script; no edits to historical mappers.
3. Native controls and initial linear/nonlinear cache translation on GPU.
4. Behavioral training if reconstruction alone fails. Development-only iteration.
5. Independent held-out evaluation, provenance, and larger receiver if supported.

## Evidence ledger

- Read-only GPU inspection: GH200 97,871 MiB total, 25,284 MiB used; video
  process PID 25085 preserved. Existing runtime: PyTorch 2.7.0, Transformers 4.55.2.
- Public checkpoint download and pilot implementation in progress. No empirical
  cross-family success or latency benefit is claimed yet.
- Remote export was rejected by automatic approval review because host trust and
  explicit payload export authorization were not established. Specific permission
  requested for the two new scripts only. No workaround or remote code execution
  was attempted after that rejection.
- Safe local alternative: MPS is available outside the filesystem sandbox. The
  pinned TinyLlama checkpoint `fe8a4ea1ffedaf415f4da2f062534de366a451e6` was downloaded
  to `/private/tmp/cross-family-kv-models`; target Qwen Instruct was already cached
  at `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Local native pilot: 6/6 native and 6/6 split-native exact short answers;
  1/6 no-context. This precedes translator training and is not transfer success.
- 17 targeted CPU tests passed, including real random-weight Llama/Qwen3 cache
  round trips and nonzero adapter gradients through a frozen target suffix.
- Pinned Qwen3-14B public weights are staged on the GH200 at
  `/home/ubuntu/cross-family-kv-20260925/models/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18`.
  This is preparation only; the larger receiver has not executed the experiment.
- Local pilot model geometry: source 22 layers, 4 KV heads, 64 dimensions/head,
  32,000-token vocabulary; target 36 layers, 8 KV heads, 128 dimensions/head,
  151,936-token vocabulary. RoPE bases differ (10,000 versus 5,000,000).
- Initial linear translation: 6/12 development recall versus 12/12 native;
  corrupted source followed its swapped facts in 8/12 cases. This is below gate.
- BF16 backward was nonfinite on MPS under SDPA and eager attention. Both failed
  runs are retained. FP32 eager target training remained finite; its best initial
  checkpoint reached 9/12 development recall. This is an empirical precision
  workaround, not a proven root-cause diagnosis.
- Training with alternate questions from the same 128 training documents reached
  11/12 development recall at augmentation step 200. Model selection still uses
  development only. That checkpoint was frozen for the first held-out test below.
- Expanded local verification: 33 tests passed, Ruff clean, Pyright zero errors.
  A right-edge token aligner is available for a separate ablation; the current
  trained checkpoints still use overlap pooling. Do not attribute results to
  the unrun right-edge variant.

## Frozen pilot acceptance criteria (before held-out evaluation)

This gate is for eight-record, eight-color synthetic recall only. It does not
claim arbitrary language transfer, native-equivalent logits, or acceleration.

- At least 48 fresh held-out cases, with seed separate from train/development.
- Native accuracy at least 95%; mapped accuracy at least 90%, within 5 percentage
  points of native. Answers must terminate and match the generated gold.
- Split-native answers must match full-native answers on every case.
- Mapped calls must have no target context prefill; first target forward consumes
  only the question/suffix and subsequent calls consume one token.
- No-context and zero-cache accuracy at most 35%.
- Wrong-source accuracy against original facts at most 35%; the same translated
  arm must answer at least 80% according to the swapped facts, and native target
  must read the swapped documents with at least 95% accuracy. Both source and
  target cache lengths must remain unchanged for this intervention.
- Checkpoint and case hashes frozen before the held-out run. Failed final tests
  remain final failures; any new iteration uses a fresh independent final seed.
- Speed is a separately reported result. No performance claim without complete
  source-prefill + alignment + mapping + target-suffix timing and native control.

## Held-out attempt 1 and subsequent development

- `mps-heldout-v1` failed the frozen gate: mapped 36/48 (75%) versus native
  48/48, exact split-native 48/48, no context 5/48, zero 0/48. Wrong-source
  answered according to swapped facts in 43/48 and original facts in 1/48;
  wrong-native counterfactual recall was 48/48. Every mapped target call skipped
  native context prefill. This establishes causal cache communication on this
  task, but does not establish acceptable quality-preserving prefill.
- Independent review confirmed the checkpoint was the earliest best development
  checkpoint (augmentation step 200), the 48 final cases were absent from all
  140 recorded training/development fingerprints, and source/target tokenizer
  identities and cache geometries differ. Detailed raw evidence is retained in
  `results/cross-family-20260925/mps-heldout-v1/`.
- `mps-right-edge-v1` keeps overlap pooling in source layer zero and uses the last
  source token intersecting each target span in deeper layers. Ridge development
  remained 6/12; this ablation alone did not improve transfer. Its captured tensors
  and checkpoint remain available for separately labeled training.
- The next development-only check reprojects translated keys onto Qwen3's
  per-head normalized-key manifold. It uses the existing development seed only.
  No final-test output is used to choose a particular case or checkpoint.

- `mps-normalized-dev-v1`: reprojecting translated Qwen3 keys to unit weighted
  per-head RMS gave 10/12 development recall, below the unmodified checkpoint's
  11/12. Counterfactual recall was 8/12. Normalization is disabled for the next
  training run; this small ablation does not establish a general effect.
- The independent training review found that the 600-step augmentation run had
  covered only 453 of the 1,024 possible document/question pairs. The next run
  keeps the existing encoder and expands to 1,024 fresh documents, with all eight
  actual factual questions batched for each visited document. Documents are
  shuffled without replacement, guaranteeing complete coverage per epoch.
  Development is expanded to 48 cases with its own seed (20260931); training seed
  is 20260930. These are integer PRNG seeds, not calendar dates.
- Batch preparation has CPU integration coverage: masked batched target losses
  and translated-cache gradients agree with token-weighted individual questions.
  All 39 focused tests pass; Ruff and Pyright pass on the experiment modules.

- `mps-capture-1024-v1` completed all 1,024 documents. Audit confirms 8,192 unique
  factual question/answer pairs and zero prefix overlap with the 48 development
  cases or the failed first final test. Captures occupy about 15 GiB.
- `mps-train-v6-all-queries` resumes the v5 development-selected mapper, visits
  documents without replacement, and batches all eight questions per update.
  It is configured for 1,024 updates and checks 48 development cases every 256.
  Source execution is explicitly SDPA/BF16 to match the captured source input.
  The MSE teacher is BF16/SDPA while behavioral CE uses FP32/eager; this numerical
  difference is retained and recorded as approximate cache supervision, not
  claimed to be an exact reconstruction target for FP32 execution.
- Independent review found no batch-label, mask, or cache-gradient blocker. The
  next held-out run will explicitly exclude all legacy and new train/dev case
  files at document level, closing the older checkpoint's missing prefix hashes.
- File transport is implemented with identity/geometry/finite-value validation.
  A random-weight tiny Qwen3 test proves bit-identical continuation after disk
  serialization. A pretrained-model transport check remains to be run.

- V6 eight-query FP32 training was interrupted after extreme slowdown and severe
  observed system memory pressure on the 32 GiB Mac. This run is incomplete, and
  its initial 42/48 development result is not a newly trained checkpoint.
- `mps-fp16-batch-smoke` completed three finite-gradient eight-query updates.
  This is a numerical/runtime check only (two development cases), not acceptance.
- `mps-train-v7-fp16-all-queries` starts again from the original v5 selected
  checkpoint, using FP16/eager for the frozen receiver and SDPA/BF16 for the source.
  It retains the expanded 1,024-document training and 48-case development splits.
  The vocabulary head computes only the trailing supervised positions; a tiny
  Qwen3 integration test confirms loss and cache-gradient equivalence to full
  logits. The FP16 setting must remain frozen for its eventual held-out controls.

## Held-out attempt 2 and continued training

- V7 completed 1,024 document updates, eight questions each (8,192 questions).
  Development trajectory was 42/48 initially, 45/48 at step 256, 47/48 at 512,
  48/48 at 768, and 46/48 at 1,024. Step 768 was uniquely selected.
- `mps-heldout-v2` failed the unchanged five-point native-deficit gate: mapped
  91/96 (94.7917%), native 96/96. The 5.2083-point gap is a failure, not rounded
  down. Every other gate passed: exact split-native 96/96, counterfactual mapped
  90/96, counterfactual native 96/96, no-context 10/96, zero 0/96. All mapped
  calls skipped target context prefill. No acceleration was observed (paired
  median native/mapped TTFT ratio 0.932). The run remains preserved as a failure.
- `mps-transport-v1` verified the actual pretrained pair: all cache tensors and
  target suffix logits were bit-identical after writing/reloading a 13,588,233-byte
  cache file. Target forward lengths were [16, 16], with no native prefix prefill.
- `mps-train-v8-lower-lr` resumes V7 step 768 with learning rate 1e-5, the same
  1,024 training documents, and 128 development cases from the same development
  seed (the original 48 plus 80 new cases). Selection is highest development
  accuracy, then lower mean gold first-token negative log likelihood. This
  secondary score is computed after timing measurements and never uses test data.
- Third final evaluation is planned for 192 fresh cases. Gates remain unchanged;
  no failed final examples are used for training or checkpoint selection.
- V8 completed 1,024 further updates with all 8,192 training questions covered.
  Its 128-case development trajectory was 124, 125, 127, 125, and 126 correct at
  steps 0, 256, 512, 768, and 1,024. Step 512 was uniquely selected; its checkpoint
  SHA-256 is `9abcc5dec735d82cff0f226833657272daddda35acecb28b24d8164b488455ad`.
- The third test was frozen before evaluation with 192 cases from generator seed
  20271021, four excluded warmups, all seven control arms, and the unchanged gates.
  Independent audit confirmed zero original/counterfactual document overlap with
  all prior training, development, and failed final sets. The exact frozen
  protocol and exclusions are in `results/cross-family-20260925/frozen-heldout-v3.json`.
  This is a fresh third iteration following aggregate feedback from prior failed
  tests; it is not presented as a single method tested only once.
