# Fixed-grid receiver-logit calibration

The native-query losses used so far measure a teacher attention block in isolation.
The receiver's actual queries change after translated memory is injected. This
experiment therefore scores the **real frozen Small model's next-token output**
after loading a complete compact cache.

The frozen base is `compact-grid-query-true`: all original Mini features, CPU FP32
correction products, then BF16 cache storage. Stored correction matrices themselves
are BF16. Context membership is fixed before fitting: the opening and the last eight
positions of every 64-token block. The original remaining suffix is unchanged.
This is a compact receiver sequence; its token IDs and positions are recorded
separately from the complete original teacher input. There is no learned selector.

Only 16 serving parameters are fitted: one K correction gain and one V correction
gain for each of eight global banks. Each gain is shared across documents, positions
and TP ranks, bounded to `[0, 2]`. Native opening, local caches and convolution states
remain unchanged. Gain zero is the native compressed control; gain one reproduces
the frozen map exactly. Gains multiply the FP32 correction **after** its matrix
product, before adding native compressed K/V and rounding to BF16. Folding gains
into the matrices is not assumed numerically identical.

## Data and objective

Use the frozen v4 training corpus only: 128 fitting documents and 32 calibration
documents. No development or official benchmark answers enter fitting. For every
document, score the original question-conditioned terminal; where a teacher-forced
continuation exists, also score one deterministic terminal partway through it.
Every terminal retains its exact original prefix and known continuation history.
Report these two terminal types separately, averaging terminals within a document
before averaging documents.

The native full-prompt teacher supplies its top 128 token IDs and raw log probabilities.
Every student request explicitly requests the probabilities of **those same IDs**.
The objective is categorical KL on the top128 plus remaining-probability partition;
it is not full-vocabulary KL. Sampling is unmodified temperature 1. The sampled
token does not determine the loss or the context membership.

Run 32 fixed-seed projected SPSA updates, each with four fitting documents and two
opposite perturbations. Use perturbation 0.1, Adam-style moments, learning rate 0.03,
and a 0.001 mean-squared penalty toward gain one. The final fitting iterate is frozen
before calibration. Evaluate all 32 held-out documents with gains zero, gains one
and the fitted gains. Calibration never changes the gains. A deadline-shortened fit
must report its actual steps and document count; it cannot claim the full budget.

## Validation and execution

CPU preparation checks every frozen gain-one BF16 result against the original
per-cell, head-excluded matrix multiplication. Changing GEMM row counts was observed
to change rounding at some BF16 ties, so the exact original operation is retained.
The GPU stage freshly captures each compressed Small prefix and requires exact
agreement with the precomputed native global features. A native compressed reload
canary must preserve the receiver distribution (top128 partition KL below `1e-4`)
before optimization. Each injected terminal records all eight physical-load receipts,
original and physical input hashes, gains and the actual predicted global-cache hash.

The isolated service/client use a maximum 15-minute TP8 lease, including startup
and shutdown. No GPU is acquired before an explicit archived-work handoff receipt.
An independent server-side deadline guard stops only this experiment's containers.
The release receipt records remaining containers and actual GPU processes; the
official evaluation owner resumes their own work afterward.

This stage produces training diagnostics and frozen gains. Promotion still requires
actual generated-answer evaluation and the same-path serving latency measurement.

### First live attempt and bounded recovery

The first lease started at 13:57:55 UTC. Small loaded and answered the first raw
logit request, but the client failed before persisting that response because
`fit/calls` did not exist. No fit update or completed calibration resulted. The
controller stopped its own containers and verified all eight GPUs empty at
13:59:17 UTC; the failure, logs and runtime were archived with download verification.
This is an operational failure, not evidence about the mapper's quality.

Commit `0214f9305` creates the receipt directory before any request. A regression
test constructs a fresh experiment and verifies first-response serialization and
reload. The version-two frozen runtime also passed that simulation inside the
actual pinned container image with the real host mounts and ownership. Its new
coordination root is `receiver-logit-v2-window`, owner
`receiver-logit-v2-20261210`, with a hard ceiling of 14:22:55 UTC. The prepared
160-document tensors and the held-out promotion criterion are unchanged. A fresh
coordinator grant is required; the first attempt is retained separately.

### Actual output calibration result and its limitation

Version two passed the real native-cache reload gate (KL `9.89e-13`) and exact
native K/V checks on all eight ranks. Its CPU client then proved unnecessarily
slow: roughly 8.19 seconds between mapped trials versus 0.214 seconds inside the
Small service. The last completed fit-only checkpoint was frozen after four
SPSA steps on 16 fit documents. A separately pinned continuation verified
byte-identical calibrated cache tensors on **all 32** calibration documents at
16 versus one CPU thread, then completed every calibration arm in 59.3 seconds.
The original partial execution and unfinished-step receipts are preserved;
the continuation explicitly lists which unfinished-step calls it excluded.
GPUs were released empty at 14:16:37 UTC, before the 14:22:03 deadline.

An important boundary error was exposed by the actual native distributions:
every question-only history ended at `<|end_message|>` and predicted
`<|message_model|>` (token 200001) with probability 1. Those are structural
controls, not informative answer decisions. Only three of the 16 fitted
documents and nine calibration documents supplied nontrivial continuation
positions. The informative calibration set contains six WikiText and three
legal documents; it supplies no QuALITY answer decision.

| Informative nine continuation decisions | Native top128+other KL |
|---|---:|
| Frozen mapper | 0.980731 |
| Compressed native-cache control | 0.945777 |
| Calibrated fixed gains | 0.908801 |

The independent audit verifies all retained original/physical histories,
teacher support IDs, and all eight load receipts. This passes the predeclared
relative proxy gate but is only a cautious development candidate. Its twelve
full-budget answer caches are staged under `receiver-logit-v2-dev12`, variant
`grid-receiver-logit`; actual answer quality and timing remain unmeasured.

### Separately staged content supervision (v3)

A new immutable 48-document subset has 32 fit and 16 calibration documents,
chosen by UID hash within fixed WikiText/QuALITY/legal quotas before any new
native output. The collector requests exactly 64 greedy native tokens and
records the actual generated history. It identifies the first, fourth and
eighth ordinary non-whitespace answer-text tokens after `<|content_text|>`;
chat markers never become the training target. Missing positions and thinking
streams are reported explicitly, without replacing documents or extending the
output cap. No official examples or answer labels enter this process.

The preparation manifest is `content-logit-v3-reference/plan.json`, hash
`b9ae4550f9ce76d930e1df32834b04711b5b84f0ea0195ebf2971f7479964018`.
The native continuation endpoint and boundary/selection tests are implemented;
collection requires a new coordinated GPU lease. A later gain fit should use
one CPU thread, compare the unchanged mapper and compressed control, and include
K-only, V-only and joint gains on the same actual content positions. This staged
protocol has **not** yet produced teacher continuations, a trained checkpoint,
or downstream answer scores.

### Corrected native-content protocol (v3b; staged, not GPU-run)

The unrun v3 protocol above is retained as an abandoned proposal. Inspection of
only the structural prefixes of eight existing native controls found all eight
start with `<|content_thinking|>`. Excluding that channel would discard most
native trajectories. The separately named v3b accepts both actual reasoning and
answer content, records the channel for each target, and excludes every chat
marker. It requests 96 greedy native tokens and targets ordinary non-whitespace
content ordinals **1, 8, 32 and 64**. The first position also covers genuinely
short answers; missing later positions are counted, never padded or replaced.
Every teacher-forced history includes the actual preceding native tokens.

Membership remains fixed before new outputs: 32 fit documents (5 legal,
14 QuALITY, 13 WikiText) and 16 calibration documents (3/7/6). The immutable
plan is `content-logit-v3b-reference/plan.json`, digest
`10150fdf04407d0891733bb6b3b0403cdfb7b78b51d34024baca37d510a87e2e`.
Any unsupported control stream fails eligibility; the fit requires all 48
predeclared documents to have at least one valid content target.

The fit uses at most 16 two-document SPSA steps with one CPU thread, bounded
per-global-bank K/V residual gains, and a real native-cache reload gate. Gains
freeze before any calibration request. The same 16 held documents then compare
compressed native cache, unchanged mapper, K-only gains, V-only gains and joint
gains. Scores balance documents rather than rewarding longer generated answers.
The independent audit reconstructs every content boundary from raw native IDs,
checks original/physical histories and eight-rank load receipts, and recomputes
native-top128-plus-other KL. A joint gain candidate advances to disjoint dev12
only after improving both controls by more than 1%; actual answer quality and
latency remain separate requirements.

The isolated runtime is `content-logit-v3b-code`; coordination lives in
`content-logit-v3b-window`, owner `content-logit-v3b-20261210`. It requires a new
explicit lease, lasts at most 15 minutes including startup/shutdown, and cannot
extend beyond 17:44 UTC. The independent guard stops only its owned containers.
CPU auditing, conditional dev-cache preparation, and read-back-verified R2
archival happen after GPU release. Local targeted tests and an actual-image,
CPU-only mounted write/reload preflight passed. Native collection, fitting and
actual answer evaluation remain **pending**; no GPU waiter is armed yet.
