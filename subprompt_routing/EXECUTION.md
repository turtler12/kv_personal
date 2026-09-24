# Implementation and benchmark ledger

User authorized implementation on 23 September 2026. Preserve the separate
Llama 70B experiment and its GPUs; do not stop its jobs or model services.

## Frozen first experiment

- Source: Qwen3-4B-Instruct-2507, revision cdbee75f17c01a7cc42f958dc650907174af0554.
- Worker: Qwen3-4B-Thinking-2507, revision 768f209d9ea81521153ed38c47d515654e938aea.
- Reader and checker use separate forks of the source-native prefix. Workers
  fork a single destination prefix; no reverse transfer or chained translation.
- Direct sibling transfer is **approximate**. Matching geometry is not proof of
  equivalent behavior. This pair has repository task-quality evidence, but
  failed prior strict trajectory gates. A new task-quality experiment does not
  change that historical result.
- Hardware: separate GH200 at 192.222.58.253 has approximately 70 GiB free.
  The existing video process is preserved. No use of the Llama experiment host
  192.222.52.111 GPU, and no service interruptions on the other hosts.
- Native control: identical roles, prompts, model assignments and generation;
  destination prefills once and shares its prefix across workers.
- Controls: target-only answer, no-context, position-shuffled KV, exact native
  fork equivalence. An adaptive arm retries rejected transfer with native prefill.
- Metrics: independently scored task quality; complete request latency and
  first worker token; checker false acceptance; truncation; generated and
  processed tokens; partial analytical matmul FLOPs; memory; fallback overhead.
- Initial 40-case repository functional suite is an integration sanity check,
  not a production promotion benchmark. New seeded long-context cases use
  separate development and evaluation seeds. Freeze settings before evaluation.
- Models/adapter loading is measured separately from warm-resident requests.
  All request-time work, including transfer, fork, suffix prefill, generation and
  checking, belongs in the latency and compute totals.

## Progress

1. Inspected existing evidence. No complete promoted heterogeneous text routing
   result exists. Qwen siblings provide the strongest low-resource starting point.
2. Resolved current machines without overriding the stale SSH host identity.
3. Located separate GH200 capacity and began fetching pinned public weights.
4. Building runtime, workflow, tests and paired benchmark under this folder.
5. Implemented CLI/runtime and six paired/control arms. Independent review found
   and verified fixes for token-boundary stability, incomplete-run reporting,
   first-token timing and preserving rejected fallback attempts. 19 focused
   tests pass; Ruff and Pyright pass.
6. A two-case, same-checkpoint Qwen3-0.6B Apple-GPU smoke completed with all
   context-present answers correct and both empty-context answers wrong. This
   is integration evidence only. Its initial duplicate same-model prefill was
   subsequently eliminated; its latency is not a cross-model result.
7. Automatic approval review blocked exporting code to the separate GH200.
   Requested explicit authorization. No code was uploaded. Public checkpoint
   downloads succeeded on that host. Meanwhile, public sibling checkpoints are
   being cached locally for testing without any code export.
8. Same-model Instruct control (seed 101, 32 records, three cases) completed.
   Native and transferred outputs matched, but task scores were only 50%:
   two correctly computed sums used forbidden equation formatting and one
   comparison selected the wrong identifier. All raw failures were retained.
   The checker incorrectly approved the equation formatting. Strengthened the
   shared system instruction and checker instruction, without changing scoring.
9. Both pinned sibling checkpoints are now cached locally. Started the six-arm
   development run on the Apple GPU (seed 102, six cases, 32 records). This is
   development data; a separate seed will be used for held-out evaluation.
10. Stopped the free-response development run after four completed rows: all
    eight worker answers truncated at 64 tokens, including native. The attempted
    forced-final prefix did not disable thinking. Qwen's official model card
    confirms Thinking-2507 supports thinking only. Restored its proper thinking
    prompt and 1,024-token default; scores/gates remain unchanged.
11. Added an explicit closed-choice task method, with one suffix forward and
    single-token option-label scoring. It is labeled separately from free
    generation. Started a six-case, six-arm development experiment (seed 103).
    21 unit tests pass, including exact native/transfer choice equivalence.
12. The mixed closed-choice development run completed: native and transferred
    predictions matched, but both scored 50% overall. Lookup was 4/4 correct;
    arithmetic/comparison were weak in this one-forward classification setup.
    Retained the complete result rather than treating equality as adequate quality.
13. Started a frozen lookup-only held-out campaign: 40 new documents, two queries
    each, 128 records per document, seed 20260924; five arms and one timing repeat.
    Hardware is Apple M2 Max (Mac14,5), 32 GiB unified memory, MPS. Exact hardware
    identity is captured separately in that run's hardware.json because the run
    began before metadata included it. This is eight-choice classification only.
14. Review of free generation identified missing thinking-channel completion
    validation. Free Thinking outputs now require a closing </think> and a
    nonempty final answer. Raw text is retained; incomplete outputs score zero,
    are not accepted and trigger adaptive retry. Choice inference is unchanged.
15. Prepared a separate six-document free-response pilot (seed 20260925,
    64 records, lookup/addition/comparison). It will run after the held-out
    choice campaign to avoid overlapping model workloads on the local GPU.
16. Added case-hash verification against frozen protocol and metadata, and
    separate report-generation hashes/timestamps. Existing manifests passed a
    read-only audit. Review found no additional cache/final-token/FLOP blockers.
17. Restricted accelerator synchronization to the selected backend devices,
    avoiding incidental CUDA contexts on other GPUs. Added a targeted regression
    test. The old running MPS campaign is unaffected; later runs load this fix.
18. Choice controls reveal a verification limitation: the source checker can
    approve wrong answers from corrupted KV. Independent gold scoring remains
    authoritative; checker approval must not be treated as correctness proof.
19. Added optional source_choice_agreement for closed-choice tasks only. The
    source answers the identical question/options without seeing the candidate;
    matching values count as agreement, not proof. Adaptive mode reuses that
    source answer. The running historical binary-verdict campaign is unchanged.
    Preparing a fresh balanced checker ablation and separate full-route pilot.
20. Held-out lookup completed all 200 rows (40 documents, 80 questions/arm).
    Native and transfer both scored 80/80. Median total time: native 19.189 s,
    transfer 9.204 s (2.085x); p95 speedup 1.567x. Mean analytical FLOPs:
    37.378 TF native vs 20.679 TF transfer, a 44.7% reduction. SingleB median
    was 7.866 s, faster than the routed workflow. The frozen gate FAILED:
    no-context scored 17/80 (21.25% >20%) and mapped had two checker rejections
    of correct answers. Shuffled workers scored 12/80; checker falsely approved
    64 wrong candidates. These failures are retained and not reclassified.
21. All 42 targeted tests passed between GPU jobs. Free-response pilot has
    started using supported Thinking prompts, source binary checking and the
    six frozen mixed-task documents. Calibration and agreement-route pilot are
    queued after it. A post-review code snapshot is retained as
    results/execution-source-20260923.zip; historical runs retain their own
    original hashes and are not represented as having used this newer snapshot.
22. First genuine free-response case completed all three arms: both answers
    correct in each. Native 112.1 s, transfer 86.2 s, target-only 91.7 s.
    Worker generation differed (867 tokens native vs 665 transfer), so the
    observed time difference is not attributed solely to skipping prefill.
    The binary checker rejected one correct answer and emitted an unrelated
    ledger fragment, exposing a free-verification format failure.
23. Added explicit source_answer_agreement for canonical short free answers,
    with a 32-token independent source reference, no candidate in its prompt,
    validity checks and exact comparison. Arbitrary prose is outside its
    contract. Preparing a source-only recheck of all retained free-pilot answers
    plus a fresh complete-route smoke; those do not alter the original rows.
24. Added optional excluded-warmup token cap and visible warmup token counts.
    The already-running free pilot retains its original full-budget warmups.
25. Independent review found that agreement could log a checker PASS for an
    equal-text truncated worker, although route acceptance already rejected it.
    Added candidate validity to the checker decision and a regression test.
    Hardened offline recheck input/provenance validation, aligned answer
    normalization and scoring with the live workflow, and recorded all reference
    output for audit. Offline work is explicitly fixture-amortized telemetry.
    Preserved the updated source in execution-source-checker-v2-20260923.zip.
26. Free-response pilot completed all 18 requests. Transfer workers: 12/12
    correct, no truncations, median 116.020 s; native: 11/12, one truncation,
    median 157.241 s; target-only: 11/12, median 143.060 s. Transfer/native
    median ratio is 1.355x and analytical matmul FLOPs fall 37.9%, but worker
    generation also changes (5,658 vs 7,792 tokens). Transfer loses on one
    arithmetic document and median TTFT regresses. Original binary checking
    approves only 6/12 mapped answers. Pilot qualification is inconclusive;
    all failures remain recorded. All 51 tests pass at the GPU job boundary.
    Source-only balanced checker calibration has started.
27. Balanced lookup calibration completed: the independent source answer was
    correct on 60/60 questions. Across 60 correct and 60 wrong candidates,
    independent agreement made zero false approvals/rejections; conditioned
    binary checking falsely approved 52/60 wrong candidates and rejected one
    correct candidate. This is a bounded calibration sample, not a reliability
    guarantee or a full-route speed result. Fresh full-routing choice pilot
    has started. Final Ruff and Pyright checks are clean.
28. Fresh choice-routing pilot completed all 24 requests: native and transfer
    workers both 12/12 correct and all accepted. Independent checking rejected
    all eight wrong corrupted-cache answers. Median native 15.097 s vs mapped
    8.370 s (1.804x), but six cases and variable desktop timing are insufficient
    for qualification. Target-only median 8.675 s; no strong advantage claimed.
29. Source-only free recheck completed: 7/12 canonical references correct.
    All four addition outputs were correct equations instead of bare sums, and
    one comparison chose the wrong identifier. Fifteen of 34 good candidates
    were rejected. Original raw results/scoring remain unchanged. Implementing
    a domain-specific evidence checker: source retrieves values independently;
    code computes the requested sum or comparison. A fresh canonical-answer
    route smoke is running before that new iteration.
30. Stopped only the local free-agreement smoke process (PID 37664) after its
    native worker truncated both answers at 1,024 tokens. Retained its row,
    protocol, STOPPED.json and incomplete report; no remote process was touched.
    The next independently frozen ledger-evidence route smoke uses a 2,048-token
    worker budget. Added pre-inference task/scorer contract validation and
    separate checker-evidence failure metrics after review. A regression caught
    the report dropping those new metrics during row normalization; fixed it.
31. Ledger-evidence implementation passed independent delta review. All 70 tests
    passed, as did Ruff and Pyright; a further eight targeted recheck tests
    passed after adding the authoritative scorer to the provenance hash set.
    Frozen source: execution-source-ledger-v3-20260923.zip. Started a separate
    ledger-evidence recheck of saved answers followed by one fresh 32-record
    addition document, two questions, native/mapped arms and a 2,048-token cap.
32. Ledger-evidence recheck completed all six saved documents: 12/12 independent
    references correct, all 34 good candidates accepted, both truncated bad
    candidates rejected. This required 20 model evidence calls, not 12; offline
    reuse across candidates is explicitly excluded from live cost claims. The
    two bad candidates do not calibrate plausible wrong-answer rejection.
33. The new native arithmetic smoke scored 1/2. Its failed answer emitted 1,667
    consecutive token-0 predictions starting at KV length 1,024. Stopped only
    this local MPS process (PID 41777); preserved its row and incomplete report.
    Teacher-forced SDPA and eager replays each stayed finite for 420 forwards.
    SDPA first differed from the failed trace exactly at the boundary; this
    did not prove NaNs or establish causality. Upstream PyTorch documents a
    relevant MPS SDPA GQA corruption issue in this installed version. Added
    explicit eager selection and a per-forward finite-logit guard, with backend
    provenance and tests. No dependency or remote process was changed.
34. All 83 tests passed after the attention change; Ruff and Pyright passed,
    and independent review cleared the delta. Froze
    execution-source-eager-v4-20260923.zip and validation-v4.json. Started the
    eager regression on the same failed arithmetic case and unchanged 2,048
    budget. It includes finite-logit guard overhead; its timing is not a clean
    comparison of eager versus historical unguarded SDPA. Both new arms use
    the same backend and guard.
35. Eager regression completed: native and transfer each 2/2 correct and
    accepted, with no truncation or numerical error. Native 124.829 s and
    19.544 TF vs mapped 115.478 s and 15.949 TF. This one-case development
    result is inconclusive, not a promoted speed claim. Started the separately
    frozen three-document mixed-task eager pilot (seed 20261001, 32 records,
    native/mapped/singleB, two questions each, same 2,048-token cap). Its
    inputs were frozen before the regression outcomes; source code is still v4.
36. Fresh eager pilot completed all nine requests. Native, mapped and singleB
    each scored 6/6; both checked routes accepted every answer. No truncation,
    invalid reference or nonfinite-logit failure occurred. Median native
    154.590 s, mapped 80.727 s, singleB 129.555 s. Mean estimated TFLOPs/request:
    20.841, 13.599 and 15.514, respectively. Mapped/native median speedup 1.915x
    and estimated work reduction 34.7%; worker tokens also changed from 3,650
    to 2,689. Three cases and one timing repeat remain inconclusive, not a
    qualification or cross-size result. Full case/arm coverage and frozen case
    hashes verified. Eight runs' execution hashes match their archived source.
    The final code remains v4, with 83 tests and clean Ruff/Pyright results.
