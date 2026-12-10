# Selector-free quality hillclimb, 10 December

The acceptance target is improved **actual answers** at lower total prefill cost
than native Small. Reconstruction and attention errors diagnose candidates;
neither is an answer-retention result. Every production candidate transfers the
entire mapped prefix at its original positions. Small reads a deterministic
12-token opening and document tail, then the original question. No selector or
native fallback substitutes easier items into a transfer score.

## Frozen inputs and development controls

The original generic capture pool contains 24 training documents and six
disjoint diagnostic documents, each sampled at stride 16 from a 32K-token
document. These six families include code, dialogue, web, puzzles and chat.
The original ridge uses all 24 training documents. The new attention corrections
use the first 18 for fitting and the other six for calibration; the six external
diagnostic documents never select their weights or epochs. Document IDs and
text hashes are in `quality-hillclimb-20261210/data-contract.json`.

Fresh synthetic retrieval development uses 12 original prompts: binding,
revisions and two-hop retrieval at four context sizes. Both native Mini and
native Small answered all 12 correctly. This is a synthetic development panel,
not an official benchmark. Its 192-token answer budget is shared by all arms.
Official evaluation keeps each benchmark's original full budget. A separate
confirmation panel must remain unopened until a candidate and policy are locked.

## Experiments

**Reduced donor depth.** Fit ordinary six-state ridge matrices for Mini stopping
after 12 or six logical visits, using all 49,152 training rows and FP64 normal
equations with a 0.01 identity penalty. Select the nearest two compatible source
visits using the original 48-visit normalized coordinates; never stretch early
depth across the full model. At depth six, the single available global visit is
used twice (`[5,5]`), rather than reading the unavailable visit 11. All maps whose
source pair changes are refitted. Unchanged maps are reused byte for byte.
The standard index declares `source_visit_limit`, and the live worker audits the
executed visits for every original input token.

**Attention-supervised, foldable residual.** Start from the trained 24-visit
checkpoint. For each target layer, train separate K-only, V-only and joint
updates. For input features `x`, predict `x W + (x / s) A B`, where `s` is a frozen
fit-only RMS scale and the update rank is 32. This is an input-conditioned
linear correction, not a nonlinear mapper. Fold it into
`W' = W + diag(1/s) A B`: serving adds no network, parameters or matrix products.
Calibration selects the epoch; saved matrices are checked using actual BF16
weight and activation products.

The loss combines native-query attention KL, relative attention-readout MSE,
and 0.05 times the updated K/V state's relative MSE. V-only omits the constant
KL term. All three arms get the same 60-epoch budget and optimizer settings.
Native queries, learned relative bias and sink logits come from the released
Small attention implementation. These probes cover 8K prefixes, 128 sampled
query positions, one query head per KV head, and stride-16 cached keys. The
readout target is reconstructed over **sampled keys**; it is not a recorded full
attention-kernel output or an end-to-end answer loss.

Freeze nine ablations: K-only, V-only or both, applied to all layers, global
layers only, or local layers only. The four convolution-state matrices remain
unchanged in these nine candidates. Reduced-depth fits separately refit all six
state types, so their effect must not be attributed solely to K/V corrections.

## Validation and artifacts

Native controls run once on the exact same original token IDs. Every candidate
runs every development item with the same generation settings. Save raw token
IDs, raw text, parsed final text, score, finish reason, output length, checkpoint
identity, donor-depth traces and all eight physical target-load receipts.
Report capped/empty answers as failures, not missing observations. Whole
continuation times include decoding and are separate from controlled TTFT runs.

The Inkling host root is `/home/ubuntu/quality-hillclimb-20261210`. Candidate
directories are under `candidates/attention24-{k,v,kv}-{all,global,local}`;
depth fits are under `depth{6,12}/ridge`. Complete flags and SHA-256 indices
define usable checkpoints. R2 backup root is
`r2:onetriangle-research/inkling-2/mini-to-small/quality-hillclimb-20261210`.
The first attention fit archive passed a download read-back check of all 360
files. New jobs stop at 17:44 UTC; the independent host guard restores the
previous long-context receiver while leaving its old supervisor paused for
coordinated recovery.

Implementation: `scripts/inkling_depth_fit.py`,
`scripts/inkling_folded_attention_fit.py`,
`scripts/inkling_folded_attention_assemble.py`, and
`kvt_vllm/inkling_retrieval_run.py`. The native Mini quality route explicitly
restores all 48 visits and prohibits loading transferred state.

## Fresh development results at 09:27 UTC

All rows below use the same 12 synthetic development prompts, exact original
IDs, deterministic 64-token tail and 192-token answer budget. These are actual
generated-answer scores; no native fallback or omitted failures.

| Candidate | Correct / 12 |
| --- | ---: |
| Native Mini | 12 |
| Native Small | 12 |
| Original full-depth ridge | 0 |
| Refit 24-visit ridge | 0 |
| Joint folded attention correction, all 48 target visits | 0 |
| Native-query calibrated joint global K/V, donor depth 12 | 0 |
| Native-query calibrated joint global K/V, donor depth 6 | 0 |
| Native Small first-global auxiliary + Mini6, ridge 0.01 | 3 |

The reconstruction/readout proxy improvements did **not** establish downstream
retention. Three separate causal diagnostic prompts recovered native answers
exactly when all eight global K **and** V banks were replaced with genuine
native state. Native global K alone, global V alone or local+convolution state
alone did not recover those answers. The native all-state reload also matched
native output tokens exactly. These oracle controls diagnose the failure; they
are not deployable speedups.

## Native first-global auxiliary candidate

This explicitly different candidate runs Mini's first six visits for the
ordinary six-state mapper, plus Small's first five complete local blocks and
its sixth block's native K/V construction. It stops **before** the first global
attention readout and subsequent MLP. Thus it produces exact native global
visit-5 K/V at every original prefix position without executing a quadratic
Small global-attention kernel. Both prefill and one-token decode kernel entries
must be intercepted because vLLM can classify a final one-token prefill chunk
as decode. The discarded sampler token is never a model answer.

The first Small global bank is copied exactly. Later seven global K/V banks
are predicted jointly from `[Small5 K, Small5 V, Mini embedding(t), Mini
embedding(t−1)]` (6,656 features). A centered, scaled ridge maps these features
to 14 × 1,024 outputs with bias: 95,434,752 parameters, about 191 MB at BF16,
in addition to the base mapper. This is a linear architecture with richer
native features, not a selector. The original native 12-token opening remains
exact in every later target bank. Target readiness is withheld until all eight
rank buffers contain the final auxiliary replacement.

Fit data is 36 new synthetic training documents (28,665 sampled aligned rows),
with 12 separate calibration documents (9,555 rows). Neither the 12 development
prompts nor confirmation prompts are fitted. A wider calibration-only ridge
grid selects 0.1 with mean later-bank relative squared error 0.2888; the first
frozen grid selected 0.01 with 0.2982. These are state errors, not answer scores.
Actual auxiliary time, copies and Mini work must all be included in later
end-to-end timing. Quality and speed promotion require measured evidence.

The auxiliary recovered revision/0, revision/1 and revision/2 (3/12).
All 14 answer/deployment files, 19 fit/parity files and 160 native auxiliary
shards passed R2 download read-back checks. Exact native-versus-truncated
first-bank K/V parity passed every token on all eight ranks at 2,047, 2,049
and 8,189 tokens, including the one-token final-chunk edge case.

## Deeper native auxiliaries and exact early state (09:55 UTC)

The same frozen synthetic development12 now gives these actual answer results:

| Auxiliary / state policy | Correct / 12 |
| --- | ---: |
| Native Small through global11 KV, later globals learned | 7 |
| Above plus exact completed states at visits0–10 | 9 |
| Native Small through global17 KV plus exact states0–16 | 11 |
| Above, but zero later global attention/MLP convolution buffers | 10 |

Small11 executes one global attention readout; Small17 executes two. Each stops
before the final anchor's attention readout, after constructing that anchor's
K/V. The learned joint global bank map uses all available exact early global
K/V plus current/previous Mini embeddings. Mini6 supplies the remaining states.
Exact early state includes local attention and all convolution groups. Every
original prefix token is processed; no relevance selector or native fallback
is involved. The auxiliary has a real cost which the separate speed lane must
include in end-to-end TTFT.

The strongest frozen Small17 checkpoint is
`small-aux-global17/ridge/index.json` (SHA256
`473ffc92f83bbf8f53e01814cac14db5e9026e8ff0da0575f92a16261964b1e5`),
with selected `ridge-0.1.pt` (SHA256
`9a0449a072422001f31a0bca60b67a13f7c420f93ab5498c0a5d7c0f6db7ef19`).
Its native-auxiliary parity audit compares every exact early state and all three
global K/V banks with a full native Small pass on all eight ranks: bitwise
agreement at 2,047, 2,049 and 8,189 tokens (463 MB total). Two live transfer
exports retain source/head/embedding/final-target tensors for an independent
same-state disk-versus-live gate. The complete answers and exact auxiliary
rank files passed R2 download read-back checks.

The zero-convolution ablation changes only global `conv_attn`/`conv_mlp` at
visits17,23,29,35,41,47, preserving exact early state, native opening and all K/V.
It loses two_hop/2 at ~16K; all other final texts are identical to the mapped
policy. It is **not** promoted as equivalent. A separate experimental fit is
learning these late convolution states from the already-native Small11 output
buffers, which may remove the full Mini global-attention dependency without
zeroing useful state. This fit uses24 generic training documents and6 distinct
calibration documents; actual generated-answer validation remains required.

Synthetic development is used for iteration, not an official quality claim.
The next gate is the frozen benchmark development8 plus MRCR2 with each original
2,048-token generation budget and task-specific official scorer. Neither this
small development panel nor the reused official regression panel establishes
near-native quality on an untouched population.

## Actual benchmark development: synthetic success did not generalize

The frozen original Small17 auxiliary was then tested on the disjoint development
panel using the original full 2,048-token generation budgets and official scorers.
The complete mapped answers are archived under `dev/aux17-actual-dev8` and
`dev/aux17-actual-mrcr2` in the same remote/R2 experiment root.

| Task (two questions each) | Native Mini | Native Small | Original auxiliary17 |
| --- | ---: | ---: | ---: |
| ARC | 1.00 | 1.00 | 0.50 |
| QuALITY | 0.50 | 0.50 | 0.00 |
| RULER | 1.00 | 1.00 | 0.25 |
| LongBench v2 | 1.00 | 1.00 | 0.00 |
| MRCR | pending | pending | 0.00 |

These are task scores, including partial credit. Seven of ten mapped answers hit
the generation cap: one ARC, both QuALITY, both LongBench and both MRCR. Native
MRCR controls were explicitly deferred at a safe request boundary for the speed
window; they must not be invented or silently removed from the eventual table.
The native controls for the other eight questions have identical input hashes
and generation settings. `benchmark-development-answer-ledger.json` retains
prompts, all available answer records and flags for lost native quality/caps.

The 11/12 synthetic result is therefore insufficient evidence of useful general
retention. The next comparison uses the same native-auxiliary architecture with
mixed generic/retrieval training, then an independently trained causal-attention
residual. The official primary checkpoint is not silently replaced.

## Full-prefix softmax residual candidate

`scripts/inkling_attention_aux_fit.py` trains a single 128-wide, four-head causal
softmax attention block with an MLP, operating on exact native Small5/11/17 K/V
and Mini's current/previous input embeddings. Its residual heads correct only
later global K/V. It adds 3,671,808 parameters to the affine auxiliary/base
mapper. Every original prefix position participates at inference; no relevance
selection or query text is supplied to the mapper. The native opening and early
exact banks remain untouched.

Training alternates genuine full-prefix retrieval query KL/readout supervision
(36 fit,12 calibration documents) and generic state reconstruction (24 fit,6
calibration documents). Generic captures contain strided rows; that part is
explicitly a sampled-sequence loss, not full-token attention replay. Development
and official labels are excluded. A 384-step CPU run on the mixed-affine base
reduced the calibration objective from0.5844 to0.5357, native-query KL from0.865
to0.754 and readout error from0.170 to0.145. Generic reconstruction slightly
worsened from0.4224 to0.4257. These are proxy results; actual generated answers
are still required before promotion.

The candidate is `candidates/aux17-mixed-attention-v1`, runtime
`kvt_vllm.inkling_attention_aux_map`. The same correction function supports live
and verified disk-staged tensors. Recipe identity must include its attention
checkpoint hash and runtime/model source hashes; the affine base index alone
is identical to the mixed-affine control and would otherwise alias two methods.
CPU tests verify causality, a gradient path from the first prefix token to the
last output, zero initial residual, and preservation of native opening, exact
early banks and convolution groups during the disk overlay.

The unchanged four-question real development screen subsequently scored mixed
affine64 at0.375 and mixed attention64 at0.625 (QuALITY1/2, RULER0.5/1), versus
native Small0.75. This is a small, reused development screen, not a population
quality estimate. The residual repaired one QuALITY answer with a normal finish.
Its live-versus-disk state gate and end-to-end latency remain separate pending
checks. Independent Small5/Small11 versions use the same128-wide softmax block
and mixed training recipe; they have separate files and checkpoint formats so
the measured Small17 runtime is unchanged.

## Real-text question distillation corpus and bounded capture

`scripts/inkling_realtext_queries.py` freezes21 fit and6 calibration documents
from the original diverse training corpus. Each uses its fixed first4K/8K tokens,
before choosing a grounded question:15 sentence quotations,10 quantity lookups,
and2 source-code-line extractions. Mini and Small token IDs match exactly; the
original12-token opening and64-token document tail are explicit. All evidence
spans lie inside the transferred prefix. Source groups are disjoint between fit
and calibration. The selected corpus contains181,486 prompt tokens.

Input-only decontamination checks the **entire** original32K documents against
official, benchmark-development and synthetic-development/confirmation inputs:
normalized32-word shingles, exact normalized short questions and exact context
hashes. Three code documents are conservatively excluded for shared MIT-license
boilerplate with DevEval; this is not evidence of shared answers. Benchmark
answers are not used. This screening cannot rule out paraphrases or pretraining
overlap. The manifest pins every reference file and all source/tokenizer inputs.

`kvt_vllm/inkling_realtext_collect.py` captures true native Small global K/V,
all-position Mini12 features and the last32 actual native question queries with
their kernel readouts. Fit/calibration identities remain explicit. Every shard
is hash-checked, copied into a self-contained corpus and recorded with all eight
rank receipts. Completed documents can resume across service restarts. Four
development native-prefix state exports, if time permits, are stored separately
as oracle-only artifacts and never enter the training manifest.

The immutable DeepSeek stage is
`/home/ubuntu/inkling-realtext-capture-20261210-v3`, plan SHA
`4936411bcf0200dd042bf48ca2ff28f9ca7b5ede82e2cc8801d57833500e3ecc`.
Estimated corpus storage is9.06GB dense K/V/features,1.28GB true query/readout
shards and0.73GB sampled features. `scripts/inkling_realtext_window.py` requires
the coordinated idle-host handoff, starts Small before Mini and has an independent
15-minute guard that stops only its own labeled containers. Training captures
take priority over optional development oracles; completed rows are retained if
the deadline interrupts the corpus. No new GPU work starts before the handoff.

The leased DeepSeek run completed27/27 captures plus4/4 separate native development
prefix oracles and released all GPUs at10:48:04UTC,5m27s after launch. Loaded-model
capture took61.0s. The actual corpus is11,103,566,446 bytes; development oracles
are1,811,325,600 bytes. A replay of24 native attention cells across four fit/cal
documents, two TP ranks and three global layers matched the real kernel readouts
to maximum relative squared error4.153e-7. All945 archived files passed R2 download
verification. The strict `scripts/inkling_realtext_data.py` reader verifies the
original prompt identity separately from unique per-attempt native capture UIDs.

Independent real-text fine-tunes of the Small5/Small11 softmax residuals are frozen
as `candidates/aux5-realtext-attention-v1` and `aux11-realtext-attention-v1`. They
retain the same affine bases and serving architecture. On six distinct calibration
documents, the weighted objective improved1.327→1.138 and0.878→0.786; readout error
improved0.285→0.241 and0.256→0.228. State reconstruction slightly worsened. These
remain proxy results until full-budget generated-answer evaluation.

## Real-development causal controls

`scripts/inkling_realdev_oracles.py` prepares native-all, globalK-only, globalV-only,
globalK+V, local/convolution, and individual late global-bank replacements on the
same four mixed17/fixed64 development inputs. The native reference consumed the
entire original prefix. Consequently **every oracle is ineligible for deployment
or speedup claims**, even if replacing only a few tensors recovers an answer.
The native-all reload is the mandatory boundary/control check. Every substituted
tensor is checked byte-for-byte against the native reference; untouched tensors
are preserved. Full2,048-token budgets and official task scorers remain unchanged.

All40 cases are staged at
`/home/ubuntu/quality-hillclimb-20261210/realdev-oracles-mixed64-v2`, with672 R2 files
verified. Decoder scheduling is separate from artifact preparation. A proposed
progressive softmax model adds one small causal block per missing global bank;
CPU tests show identity initialization reproduces the existing nonzero mapper
predictions exactly in FP32 and BF16 and preserves causality after perturbing the
new blocks. It is an untrained architecture candidate, pending causal-oracle
evidence and actual-answer validation.

## Contextual donor plus shallow native anchor

`inkling_hybrid_anchor_fit` trains a distinct all-position affine map from native
Small5 K/V, contextual Mini11 K/V, and the current/previous Mini embeddings. Unlike
the Small5 plus embedding-only candidate, Mini11 already incorporates the first
global attention computation. This candidate requires **genuine Mini12 execution**
and a matching depth12 six-state base checkpoint. The runtime rejects Mini6.

The initial fit uses 21 real-text training documents with 1,024 deterministic
positions per document, and six separate calibration documents with 512 positions.
It selects ridge strength using calibration state error; generated-answer quality
and full end-to-end latency remain independent gates. The membership reader accepts
a larger explicitly split corpus only when source, context and full-input hashes
remain disjoint. No benchmark answer labels enter fitting.

The diagnostic runtime first reuses the verified native Small5 overlay and then
overwrites its provisional late global banks with the hybrid prediction. This
extra temporary work is intentional for initial correctness and must be counted
in timing. It is not an optimized serving implementation. CPU tests establish
the feature order, rejection of overlapping split identities, correct all-position
state writes, preservation of the native opening and untouched state groups, and
rejection of a six-visit donor.

The real-text Small17 softmax fine-tune also completed: calibration objective
0.9163→0.8274. Candidate `aux17-realtext-attention-v1` has attention weight SHA
`406e3a4007746f94395aa728dd90e64ce61df6a380930d44a710db1963e71a70`.
Its original Small17 runtime and affine base are unchanged; actual QA is pending.

The matched real-text affine feature ablation uses identical 21/6 document splits,
positions and ridge grid. Adding contextual Mini11 K/V reduces calibration state
NMSE **0.5026→0.4293** (keys 0.4436→0.3418; values 0.5615→0.5167). On identical
native question-query cells, the weighted query/readout/state objective decreases
**1.3756→0.9454**. These are calibration proxies, not generated-answer scores.
The hybrid candidate is 124,794,880 parameters, with index SHA
`b398fa3d0aef8749d3645a566750d64ed89156bf0930147e0f805d6f2ab8f6b8`.
Its complete candidate, source snapshots and comparison artifacts passed R2
readback checks. The embedding-only ablation has its own diagnostic format and
cannot be loaded accidentally as the genuine Mini12 hybrid.

## Bounded progressive context residual

`scripts/inkling_pooled_progressive.py` implements a separate Small5 residual that
uses every original prefix position. Within each fixed 128-token block it performs
ordinary causal attention. Earlier completed blocks are partitioned deterministically
into history bins covering 1, 2, 4, ... blocks; each bin contributes mean projected
K/V with a log-token-count weight. This is a fixed compression of the entire past,
not evidence selection. The attention score count is
`O(N * (128 + log N))` per stage. Seven successive stages predict the seven missing
global banks; a single-stage model is the matched architectural control.

The training objective combines true native Small query-attention KL, relative
readout error and normalized K/V error, with weights 0.6, 1 and 0.12. It uses no
answer strings or literal evidence spans, allowing natural comprehension questions.
Queries are fixed native teacher queries; v4 teacher captures may include a correct
training continuation after the document. The mapper sees only prefix rows, while
its query/readout labels may therefore include teacher forcing. This is not a claim
of full student-model answer-likelihood training. The Small5 affine base and deterministic head/tail stay
fixed. Full generated-answer quality and actual end-to-end latency remain separate
promotion gates.

The v4 comparison freezes a same-data Small5 K/V affine control, full hidden-input
affine map, calibration-selected hidden rank-256/512/1024 map, and matched single-
versus seven-stage pooled residuals. CPU development overlays replace only later
global K/V after the native opening. They verify byte equality of every protected
local/convolution state and publish an individual 12-input completion receipt.
These receipts indicate complete decoder inputs, not completed answer evaluation.

An independent compact-factor follow-up starts from the frozen reduced-rank map
and optimizes actual native-query attention/readout plus K/V error. Its immutable
token-position sidecar reproduces all 160 prompts from the pinned tokenizer and
template. Of 80 teacher continuations, 54 retain both question and continuation
positions in the captured last 32 tokens (46 fitting and 8 calibration examples).
Those examples receive equal question/continuation losses; all other examples
retain the original last-32-query objective. No absent query is reconstructed.
The original input manifests and first-stage candidate selection remain unchanged.

The first 46 completed v4 documents also support a separately named pipeline pilot
(37 fit, 9 calibration; 512/256 sampled positions per document; ridge 0.1). Its
held-calibration state errors do **not** show a hidden-feature improvement:

| Late-global predictor | Parameters, excluding normalization | State NMSE |
| --- | ---: | ---: |
| Native Small5 K/V + Mini embeddings, affine | 95.43M | 0.5244 |
| Same inputs, rank 256 | 5.37M | 0.5363 |
| Three native Small5 hidden streams, affine | 198.20M | 0.5467 |
| Same hidden inputs, rank 256 | 7.21M | 0.5475 |
| Hidden streams + the same Mini embeddings, rank 256 | 8.39M | 0.5605 |
| Native Small5 K/V + hidden streams + embeddings, rank 256 | 8.91M | 0.5520 |

These counts cover only the late-global auxiliary predictor, not the complete
six-state transfer system. Compression is promising for size; downstream quality
and serving speed remain unmeasured for these pilot checkpoints. The full 160-row
experiment keeps separate names and selection. A four-input unchanged-affine
deployment smoke reproduced all 9,216 original target tensors exactly.

On those nine calibration documents, actual native-query readout error was
0.1640 for the affine KV control and 0.1819 for rank256. Hidden-only and combined
KV/hidden/embedding predictors did not improve this control. A separate 192-step
rank256 refinement then optimized attention KL, relative readout error and state
NMSE with weights 0.6/1/0.12. Its balanced question/continuation calibration
objective improved from 0.7746 to 0.7009 at step160; readout error improved from
0.1873 to 0.1749 under that **different, balanced query weighting**. These are
teacher-query diagnostics, not generated-answer scores. The three paired dev12
arms are the affine control, rank256 control and query-refined rank256 checkpoint.
All use the same original full prompts and fixed1024 native tail.

A two-step CPU smoke on the existing 27-document corpus completed in 43 seconds,
including loading, normalization and three calibration passes. It verified finite
training gradients and saved/reloaded runtime output. The seven-stage residual has
4,337,152 parameters. It is **not promoted**; the planned fit uses the larger frozen
v4 corpus with disjoint fit/calibration membership and separately recorded budgets.
Tests cover exact history coverage, causality, native causal attention within the
first block, exact full-prefix means for uniform keys, finite global gradients,
zero initial cache residual and preservation of the native opening/suffix in the
readout training loss.

`scripts/inkling_realdev_oracle_report.py` audits every oracle against archived Small
controls, checking identical complete input hashes, full 2,048-token budgets and
all eight actual receiver-load receipts. It retains both full answers and token
sequences, score, finish reason and token-prefix agreement. Archived native controls
can differ in chunk/batch execution; the native-all reload remains the mandatory
boundary control before interpreting individual state-group replacements.

## Native Small5 projection-input experiment

The opt-in `kvt_vllm.inkling_hidden5_service` observes the existing native teacher or
auxiliary forward. Only `/teacher-capture` and `/aux-capture` requests carrying
`capture_local_hidden=True` activate it. A temporary hook records the three
**distinct post-AttnRes, post-normalization inputs** to Small5's Q, K and V
projections; these are not a single shared residual vector. No additional model
forward is executed. Unflagged routes retain their original behavior.

Only TP rank zero writes the BF16 `[original_position, 3, hidden_width]` tensor.
All eight ranks verify the same contiguous original-position trace, including
scheduler padding and final one-token chunks. Each artifact retains native model
and attention source hashes, configuration hash, file/tensor/position hashes and
exact input-ID hash. Missing, repeated or sharded rows fail closed. Hooks are
removed after success or failure. The collector stores absolute `/result/local-hidden5/`
references; the training reader hashes them and discards all rows after the
transferred prefix boundary, so teacher question/answer rows cannot become mapper
inputs.

The proposed fit compares an identical-data KV-plus-embedding control with joint
native x_q/x_k/x_v prediction of later global K/V. It fits affine ridge maps, then
uses a supervised rank-constrained factorization of the whitened cross covariance
at ranks 256, 512 and 1,024. Selection checks the **actual two-stage BF16 arithmetic**,
not an unrounded matrix product. The first diagnostic runtime includes CPU hidden
export and a provisional affine overlay; these costs must be included until a
separately validated optimized path exists. The Mini6 local/convolution base,
original positions and deterministic native opening/tail stay fixed. The actual
2,049-token teacher-versus-truncated-auxiliary capture gate passed byte-for-byte,
and a genuine v4 reader validated the prefix-only BF16 tensor. The full160 fit,
generated-answer quality and serving-latency gates remain pending.

## Real-development oracle outcome so far

On the four fixed64 development items (two QuALITY and two RULER), the native-all
reload matches all archived Small item scores: `[1, 0, 1, 1]`, mean 0.75. One native
QuALITY response reaches the original 2,048-token cap in both paths. Only one full
output sequence is identical; historical chunk/batch differences remain visible.

Replacing only global keys scores `[0, 0, 0.5, 0]` (mean 0.125). Replacing only
global values scores `[1, 0, 0.5, 1]` (mean 0.625). Replacing both scores
`[1, 0, 1, 1]` (mean 0.75), with all four terminating normally. This tiny causal
diagnostic shows that value fidelity repairs two important failures and compatible
K/V jointly recover all multi-value retrieval answers. It does not establish a
universal ranking of key versus value importance. Every oracle used native Small
full-prefix reference work and is ineligible as a deployable speedup result.
