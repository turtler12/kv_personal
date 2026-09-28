# Subprompt routing experiment results

Updated 24 September 2026. **The prototype transfers a shared prefix between two Qwen
checkpoints and reduces repeated prefill work on the measured tasks.** The
original checker failed. Independent checking improves the tested lookup and
ledger tasks, with the limitations and failed experiments retained below.

**Latest user test:** transfer answered 2/2 questions correctly and reduced
estimated matmul FLOPs by 16.7%, but took **188.799 s versus 135.948 s** for
native routing (38.9% longer). One lookup document is insufficient to establish
a reliable latency or quality difference. See the new run below.

**Earlier complete mixed eager pilot:** all three variants scored 6/6; native and
transferred routes accepted every answer. Transfer's median was 80.727 s versus
154.590 s for native routing, with 34.7% fewer estimated matmul FLOPs. Three
documents and one timing repetition remain **INCONCLUSIVE** for qualification.

## Latest user lookup test

`my-test-20260924-143435`: one fresh document with 32 records, two free-response
lookup questions, seed 20261002, one timing repetition. Same 4B sibling models,
MPS/BF16/eager attention, ledger-evidence checker, and 2048-token generation cap
as the earlier eager pilot. Every arm completed, answered both questions
correctly, and avoided truncation. Both checked workflows accepted both answers.

- **Native cached:** 135.948 s; estimated 20.356 TFLOPs/request.
- **Transferred:** 188.799 s; estimated 16.954 TFLOPs/request.
- **Target only:** 133.449 s; estimated 15.377 TFLOPs/request; no checker.

Transfer reduced estimated compute by **16.7%** versus native, but its complete
request took **38.9% longer** (0.720x native/transfer speedup). Source plus target
document prefills took 5.556 s in native; source prefill took 1.806 s in transfer,
with a 0.200 ms transfer phase. Worker time dominated: 179.330 s in transfer
versus 124.240 s in native. The worker generated 1333 versus 1216 tokens.
Observed worker duration per generated token also increased, approximately
134.5 versus 102.2 ms; the single sample does not isolate the reason for that
slowdown. Extra generation alone does not explain the entire timing difference.

All timings cover two serial questions with warm weights; model loading and
warmup are excluded. FLOPs are analytical matrix-operation estimates. Reported
first-worker-token times are 2.077 s for transfer and 5.845 s for native, but
these can be reasoning tokens, not completed or verified answers. The run is
**INCONCLUSIVE**, fails the speed thresholds, and has only one of the required
40 paired cases. It is direct evidence against treating the earlier pilot's
speedup as guaranteed.

Source: [latest report](results/my-test-20260924-143435/REPORT.md),
[raw measurements](results/my-test-20260924-143435/rows.jsonl), and
[frozen protocol](results/my-test-20260924-143435/protocol.json).

## Implementation and hardware

- Qwen3-4B-Instruct-2507 reads by prefilling the shared document and later checks
  answers from its retained native cache.
- Qwen3-4B-Thinking-2507 answers independent questions using separate forks of
  one transferred document cache. Both models are 4B; this experiment does not
  establish small-to-large model savings.
- Transfer is approximate reuse between distinct pinned checkpoints with equal
  cache geometry. On the same device, the handoff aliases immutable tensors.
  Each new task suffix and all generated tokens still require computation.
- Apple M2 Max, 32 GiB unified memory, PyTorch MPS, BF16. The historical
  experiments below used SDPA; the final regression explicitly uses eager.
  Weights are warm;
  document prefixes are fresh per request. Worker branches execute serially.
- The Llama 70B experiment and its GPUs were not interrupted or used.

## Completed held-out lookup experiment

40 fresh documents with 128 inventory records each, two eight-choice questions
per document, 80 answers per arm, five arms, one timing repetition. Case and arm
order were randomized with a frozen seed. This measures constrained choice
classification, not free-text generation or general reasoning.

- **Native cached workflow:** 80/80 correct; median 19.189 s; p95 25.062 s;
  mean estimated matrix-multiplication work 37.378 TFLOPs/request.
- **Transferred workflow:** 80/80 correct; median 9.204 s; p95 15.989 s;
  mean estimated matrix-multiplication work 20.679 TFLOPs/request.
- **Target-only control:** 80/80 correct; median 7.866 s; p95 12.799 s;
  mean estimated matrix-multiplication work 18.474 TFLOPs/request. This arm
  omits the checker.

Transfer improved median time by **2.085×** and p95 by **1.567×** against the
same native-prefill workflow, with **44.7% fewer estimated matmul FLOPs**.
Stored document-prefix KV falls from a median **595.1 MiB to 297.6 MiB** through
aliasing; the median handoff takes **0.12 ms** on this same-device path.
Both model weights remain resident. The target-only control
remains faster and uses less estimated work than the routed workflow.
Both checkpoints stay resident in every arm of this paired campaign, including
target-only. A dedicated deployment with only the target loaded was not measured.

The frozen qualification gate **FAILED**:

- The empty-document control answered 17/80 correctly (21.25%), exceeding the
  predeclared 20% ceiling. The threshold was not changed afterward.
- The binary checker rejected correct transferred results in two requests.
- The corrupted-cache control answered only 12/80 correctly, yet its checker
  falsely approved 64 wrong answers. Model approval is not a reliable quality
  label; all reported accuracy uses independent gold scoring.

These are hardware-specific measurements with one timing repeat on a desktop.
FLOPs are analytical estimates based on observed forward/token counts and
causal attention pairs; dense kernels may compute additional masked pairs.
They are not hardware counters or energy measurements. No dollar-cost reduction
is claimed.

Raw data, frozen cases/protocol, checkpoint revisions, hardware record, and the
complete failed-gate report are in
[qwen-siblings-lookup-heldout-001](results/qwen-siblings-lookup-heldout-001/REPORT.md).

## Completed free-response pilot

Six new documents with 64 records each, two questions per document, covering
lookup, addition and comparison. All arms use genuine Thinking generation,
greedy decoding and a frozen 1,024-token answer budget. This is a small pilot,
not a general reasoning evaluation.

- **Native cached workflow:** 11/12 correct; median 157.241 s; p95 238.441 s;
  mean estimated work 30.671 TFLOPs/request. One answer truncated.
- **Transferred workflow:** 12/12 correct; median 116.020 s; p95 185.647 s;
  mean estimated work 19.041 TFLOPs/request. No answers truncated.
- **Target-only control:** 11/12 correct; median 143.060 s; p95 213.947 s;
  mean estimated work 20.648 TFLOPs/request. One answer truncated.

Transfer's median was **1.355× faster than native** and **1.233× faster than
target-only**, with **37.9% fewer estimated matmul FLOPs than native**. Worker
generation changed from 7,792 to 5,658 tokens across the suite, so these gains
cannot be attributed solely to avoiding prefill. Transfer was slower on one
arithmetic document. Median first-worker-token latency also regressed:
13.162 s with transfer versus 11.338 s with native. Six cases and one timing
repetition do not establish a dependable deployment-wide speedup.

The original checker approved only 6/12 correct transferred answers, leaving
four of six complete requests unaccepted. Native checking approved 5/12
answers. Thus this measures complete workflow execution time, not guaranteed
time to an accepted correct result. The qualification report is **INCONCLUSIVE**
because the pilot has fewer than 40 paired cases, and its checker-validity gate
also fails. All truncations and checker rejections remain in the raw data.

See [free-response-pilot-001](results/free-response-pilot-001/REPORT.md).

## Independent checker calibration

On 30 fresh lookup documents, the source independently answered **60/60
questions correctly** before seeing any candidate. Comparing its answer with
one correct and one incorrect candidate per question gave **0/60 false
approvals and 0/60 false rejections**. The original candidate-conditioned binary
checker gave **52/60 false approvals and 1/60 false rejections** on those same
fixtures. Gold labels construct and score the fixtures; they do not tell the
model which option is correct.

This supports the replacement for this closed-choice lookup sample, not general
verification reliability. Similar models can agree on the same wrong answer.
The nominal one-sided 95% upper bound after 0/60 errors is 4.87%, assuming
independent questions; the two questions per document can be dependent. No
production qualification follows. Checker-only timing has fixed method order
and no warmup, so it is retained only as noncomparative telemetry.

See [checker-calibration-001](results/checker-calibration-001/REPORT.md).

## Fresh routing with independent choice checking

Six new 128-record documents, 12 lookup answers per arm, using the independent
choice checker. Native and transferred workers both answered **12/12 correctly**,
and the checker accepted every one. It rejected all eight wrong answers produced
by the corrupted-cache control; the other four corrupted-cache answers happened
to be correct.

- Native median: **15.097 s**; mean estimated work **36.908 TFLOPs/request**.
- Transfer median: **8.370 s**; mean estimated work **20.231 TFLOPs/request**.
- Target-only median: **8.675 s**; mean estimated work **18.454 TFLOPs/request**.

The transferred checked workflow is **1.804× faster than native** in this pilot,
with **45.2% fewer estimated matmul FLOPs**. The small difference from target-only
is not strong evidence of an advantage: timing varied markedly, including a
50.975-second native request, and there is only one repetition on a shared
desktop. A host memory snapshot is retained with this run. Qualification is
**INCONCLUSIVE** because there are only six paired cases, not 40. This does not
reclassify the failed original experiment.

See [choice-agreement-pilot-001](results/choice-agreement-pilot-001/REPORT.md).

## Free-answer checker limitation

The source-only canonical-answer recheck scored just **7/12 reference answers
correctly**: 4/4 lookups, 3/4 comparisons, and 0/4 additions. All four sums were
numerically correct but included forbidden equations; the comparison error was
a genuinely wrong identifier. Exact scoring was not relaxed to accept them.
The method rejected 15 of 34 good saved candidates. Its two bad saved candidates
were both truncated, so their rejection does not establish reliability against
plausible wrong answers.

This is checker-only evidence and leaves the original end-to-end latencies
unchanged. See [free-recheck-001](results/free-recheck-001/REPORT.md).

## Ledger evidence checker

The next iteration separates retrieval from arithmetic. The source model
independently retrieves each requested item's value from its retained native
cache; code computes the sum or comparison. It neither parses the original
document directly nor receives the gold answer. Every model evidence call is
retained and counted. Arbitrary prose and unsupported question formats are
outside this checker's contract.

On the same saved mixed-task pilot, this produced **12/12 correct references**
with no truncations or invalid outputs. It accepted all **34 correct saved
candidates** and rejected both bad candidates. Those two bad candidates were
truncated; this sample does not establish rejection of plausible wrong answers.
Wrong model-retrieved facts can still cause false agreement.

The recheck used six source prefills and **20 actual evidence-generation calls**
for 12 logical references: one fact for lookup, two for addition/comparison.
References are reused across saved arms only in this offline fixture. Original
worker timings and the target-only arm's unchecked status are unchanged.
See [ledger-evidence-recheck-001](results/ledger-evidence-recheck-001/REPORT.md).
For these deliberately simple tasks, the hybrid checker can itself produce
the answer from retrieved facts. This fixed reader/worker/checker experiment
does not establish that a Thinking worker is economically necessary. A direct
retrieval-and-calculation solver is an additional deployment baseline; the
checker-only recheck is not substituted for a measured full-route comparison.

## MPS numerical investigation

The fresh two-question arithmetic smoke did not complete a valid paired
measurement. Native answered one question correctly, but its other generation
degenerated into 1,667 consecutive token-0 predictions and hit the 2,048-token
cap. The checker rejected it. The retained native row scored 1/2; the run was
stopped and remains **INCOMPLETE**, with no speed comparison inferred.

The failure began exactly at total KV length 1,024. A teacher-forced replay
with SDPA stayed finite but first disagreed with the failed trace at that same
boundary; an eager replay also stayed finite. This does **not** prove NaNs or
establish the original failure's cause. However, PyTorch's
[MPS SDPA issue](https://github.com/pytorch/pytorch/issues/174861) and
[fix](https://github.com/pytorch/pytorch/pull/174945) document a relevant GQA
correctness defect affecting the installed 2.9.1 version, fixed upstream for
2.11. No environment dependency was changed.

The runtime now checks final-position logits on every forward and supports an
explicit eager backend. A new eager regression uses the failed document with
the same budget. It is development evidence, not a fresh held-out sample, and
its timings must not be pooled with SDPA. Historical SDPA results remain
observations under their recorded backend, not a stability guarantee.
The new finite-logit check also scans and synchronizes the output vector on
every forward. It is included in new wall times but was absent from historical
runs; this is another reason not to claim a clean eager-versus-SDPA speed result.
See [the diagnostic evidence](results/numerics-diagnostic-001/README.md).

## Completed eager regression

The same failed 32-record arithmetic document now completes with **2/2 correct,
accepted answers in both native and transferred arms**, with no truncations or
nonfinite-logit failures.

- Native: **124.829 s**, **19.544 estimated TFLOPs**.
- Transfer: **115.478 s**, **15.949 estimated TFLOPs**.

This is **1.081×** faster and **18.4% less estimated matmul work** on one
development document. The transferred worker generated 1,131 tokens versus
1,033 natively; output length and variable desktop timing also affect latency.
It demonstrates a complete checked route on this case, not qualification,
general quality, or a reliable speedup. The frozen report is **INCONCLUSIVE**.
See [ledger-evidence-eager-regression-001](results/ledger-evidence-eager-regression-001/REPORT.md).

## Completed fresh eager pilot

Three fresh 32-record documents were frozen before the regression's outcomes,
one each for lookup, addition and comparison, with two questions per document.
All **nine requests completed**, covering all three arms on all three cases.
Every arm scored **6/6**; both checked workflows accepted every answer, with
no truncations, invalid references or nonfinite-logit failures. Target-only has
no checker: its unaccepted status in the generic report is expected, not an
answer-quality failure.

- **Native cached:** median **154.590 s**, p95 **174.301 s**;
  mean **20.841 estimated TFLOPs/request**.
- **Transferred:** median **80.727 s**, p95 **97.431 s**;
  mean **13.599 estimated TFLOPs/request**.
- **Target-only, unchecked:** median **129.555 s**, p95 **143.582 s**;
  mean **15.514 estimated TFLOPs/request**.

Transfer improved the median by **1.915× versus native** and **1.605× versus
target-only**, with **34.7% and 12.3% less estimated matmul work**, respectively.
The mean of the three paired native/transfer speed ratios is **1.614×**; a ratio
of medians is a different summary. Transfer generated **2,689 worker tokens
versus 3,650** in both native arms, so these gains include changed generation
and cannot be attributed solely to skipping the target prefill.

Median first-worker-token time was 1.987 s with transfer versus 5.087 s natively;
this is model timing, not time to a checked answer. Median stored shared-prefix
KV was 83.0 MiB with transfer versus 165.9 MiB natively. Both checkpoints remained
resident, and these cache figures exclude live branch growth and model weights.

This is a small deterministic pilot on a shared desktop, with one timing repeat
and excluded warmups limited to 16 worker tokens. It is not a fully warmed
serving-throughput study or a production quality guarantee. The frozen gate
remains **INCONCLUSIVE** because three paired cases are below its required 40.
All answers here were correct, so this pilot alone cannot calibrate false
approval of plausible wrong answers. It does not overturn the original failed
held-out gate or validate different-size models.
See [ledger-evidence-eager-pilot-001](results/ledger-evidence-eager-pilot-001/REPORT.md).

## Iterations

- Same-checkpoint smoke tests established cache-fork isolation and continuation
  accounting. They are not cross-model speed evidence.
- An early forced-short-thinking run truncated both native and transfer outputs.
  It remains recorded as incomplete/invalid quality evidence.
- Mixed choice-mode development scored 50% with both native and transferred KV.
  Matching a weak baseline was not accepted as sufficient task quality.
- Free generation now uses the supported thinking prompt, requires a closed
  reasoning section and a nonempty final answer, and retains raw output.
  The six-document mixed-task pilot above completed separately.
- An alternative closed-choice checker independently chooses an answer before
  seeing the worker's candidate. Agreement can still be wrong. The balanced
  60-question calibration and fresh choice-workflow pilot above are complete.
- Free-answer rechecking exposed a format problem and a comparison mistake.
  A fresh canonical-answer smoke was stopped after its native worker truncated
  both answers at 1,024 tokens. Its single completed row and incomplete report
  remain in `free-agreement-smoke-001`. The subsequent 2,048-token SDPA smoke
  was also stopped for the repeated-token investigation above. Both failed
  runs remain separate from the new eager regression.

## Verification and reproducibility

**83 tests passed** after the attention-backend and finite-logit changes;
Ruff and Pyright also passed. Independent review cleared the final delta.
See [validation-v4.json](results/validation-v4.json). Cases, protocol, model pins, versions, execution hashes,
and raw rows are retained. Reports verify frozen case hashes and checker mode;
incomplete coverage cannot pass. Report-builder hashes are recorded separately.

Four source snapshots preserve the successive implementations and their
direct research helpers:

- [Original execution source](results/execution-source-20260923.zip): routing
  Python hashes match the free-response pilot's metadata.
- [Independent-checker source](results/execution-source-checker-v2-20260923.zip):
  Python hashes match the balanced calibration, fresh choice pilot and stopped
  canonical-answer smoke.
- [Ledger-evidence source](results/execution-source-ledger-v3-20260923.zip):
  frozen before the ledger-evidence recheck and stopped SDPA arithmetic smoke.
- [Eager and finite-logit source](results/execution-source-eager-v4-20260923.zip):
  frozen before the explicit eager regression and fresh eager pilot, with the
  final 83-test suite.

The [source-hash audit](results/execution-source-audit.json) matched all recorded
routing and research-helper Python hashes against their corresponding snapshots
for eight runs, including the two stopped runs. A hash match does not change
an incomplete run's status.

Historical experiments retain their original hashes; a newer snapshot is not
represented as the source used for older runs. Public model weights and the
Python environment are not included in these archives.

See [README.md](README.md) for commands and the implemented cache path,
[EXECUTION.md](EXECUTION.md) for the iteration ledger, and [PLAN.md](PLAN.md) for
the broader design. Running on the separate GH200 remains pending explicit
authorization to export local code, after automatic approval review blocked
that transfer. The local MPS experiments above completed without that export;
the Llama 70B experiment and its GPUs remained untouched.
