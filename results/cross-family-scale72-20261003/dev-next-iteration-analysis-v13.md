# Prospective candidate: hardest in-context record-color margin

This plan is fixed before implementing or running a new GPU candidate. The
candidate is `hardest-record-color-v1` in a new immutable source directory,
`hardest-record-color-src-v1`. It is a development-only adaptive experiment.
It does not authorize final evaluation.

The protocol-valid record-order result remains rejected: 76 of 79 gates pass.
Sparse recall at 1K/2K/4K/8K is 63/64, 64/64, 61/64 and 60/64 versus native
63/64, 63/64, 64/64 and 64/64. The failed gates are 4K changed-answer
wrong-source recall (14/16), 8K sparse recall (60/64), and the 8K native-sparse
gap (4/64, or 6.25 percentage points). Its strict audit SHA256 is
`1ef88650fffb6849da27e15b02c78a8de4386e4be36278ada97f6cb1035e3f88`.
Final data remain unused.

## Evidence and limited hypothesis

The selected record-order checkpoint is update 96. It scores 496/512 on the
frozen selector with mean gold first-token NLL 0.1160. It improves aggregate
sparse development recall from 246/256 for both the neighbor-margin and
attention-response candidates to 248/256, but six of its eight sparse errors
overlap the neighbor-margin errors and two errors are new. Its selector accuracy
is below neighbor-margin's 500/512 despite substantially lower NLL. Because
record-order training doubled context exposure without a matched-compute
control, the two-answer aggregate gain cannot be attributed causally to order
diversity.

The existing immediate-predecessor hinge is sparse. Through selected update 96,
88 of 2,369 eligible train pairs are active; over all 128 updates, 112 of 3,142
are active. A single permutation exposes a second predecessor per record, yet
the remaining development mistakes still choose an in-context record color.
This motivates a narrow hypothesis: explicitly separating the gold answer from
the strongest competing record-color token may generalize better than separating
it only from the immediate predecessor. The development errors motivate the
class of intervention; no development identity, text, question, answer, output
or score may enter candidate preparation or training.

The completed CPU-only alignment-identifiability diagnostic weakens a competing
structural explanation. Its result SHA256 is
`97c2d22d1da8d0b40ac7b974ab5e25ecca18a9cf8c4a2c445a361a60fc5025ec`.
Across all 576 audited train/development prefixes and 2,213,472 target rows it
reports no exact distinct-target-ID sparse-row collision. All 24 context
aggregates and 52 outcome aggregates have been independently recomputed. Queried
fact spans have no multiple-source rows or early-endpoint mass. Lookahead occurs
only for question 7: mapped outcomes contain 4/40 errors with lookahead versus
15/472 without it, but the four lookahead errors are the same factset/question at
4K and 8K in both active contexts, while the same geometry succeeds at 1K and 2K.
Seven of eleven preceding-color errors have no endpoint mismatch. Thus geometry
does not cleanly separate failures from successes or account for most
preceding-color errors. These are negative descriptive results, not proof that
alignment geometry is irrelevant. Candidate admission must rehash the completed
original-host diagnostic `RESULT.json` at the stated digest and its `DONE.json`,
SHA256 `b71f290c62260421e837e573f17201b12da4c773b660efc0ce0368c4afb694bf`.
The independent geometry/metadata review remains local review evidence; it need
not be copied into the deployed source bundle or represented as a private input.
If that review rejects the diagnostic, this plan does not authorize GPU work
until the discrepancy is resolved.

## One scientific change

Start afresh from the same immutable campaign-v13 step-1024 mapper checkpoint,
SHA256 `3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5`.
Do not warm-start from record-order, attention-response, neighbor-margin or any
other adaptive mapper. Retain the exact record-order schedule bytes, augmentation
bytes and arrangement construction:

- 128 unique scheduled training bases, with 32 assigned to each of 1K, 2K, 4K
  and 8K;
- 128 updates and checkpoints at 0/32/64/96/128;
- the original, counterfactual, permuted and permuted-counterfactual contexts in
  that order, with equal 0.25 context weights;
- the fixed record permutation seed 202610052 and all existing no-fixed-position,
  no-retained-directed-adjacency and byte-preservation requirements;
- rank-64 residual-only training with frozen affine/statistic tensors;
- fresh AdamW at learning rate 3.75e-6, epsilon 1e-6, weight decay 0.001,
  `foreach=False`, gradient clipping at 1, and one optimizer step per update;
- frozen BF16 language models, FP32 trainable mapper, numerical policy, four-H100
  27/27/26 receiver placement, cache construction and production packer;
- answer/EOS CE, normalized-cache MSE weight 0.05, and all capture/backward
  sequencing.

Replace only the immediate-predecessor margin target with a maximum non-gold
record-color target. For an active context `c` and question `q`, let `g` be the
gold answer token. Let `N(c,q)` be the set of distinct first-token IDs obtained
from every record color in that active prefix whose color string differs from the
gold color. Repeated occurrences of one color contribute once. Obtain `g` and
every member of `N(c,q)` through the existing suffix-boundary-aware production
teacher-forcing packer and require exactly one answer token followed by EOS.

At the first supervised answer logit define

`H(c,q) = max(0, 1.0 - z(c,q,g) + max[n in N(c,q)] z(c,q,n))`.

For each context, average `H(c,q)` equally over its eight eligible questions.
Average the four context losses with weight 0.25. The complete update objective
is

`L = mean_context(CE + 0.05 * MSE + 0.1 * mean_question(H))`.

The margin remains 1.0 and the coefficient remains 0.1. There is no margin,
coefficient, negative-count, length, layer or checkpoint sweep. The maximum is a
hard-negative reduction; gradients flow through the currently strongest
non-gold record-color logit. CE remains normalized exactly as in record-order,
over 64 supervised answer/EOS tokens per update. MSE remains counted once per
context. Capture and backpropagate one context at a time, then clip once and take
one optimizer step.

## Token and candidate admission

CPU preparation on the original host must reconstruct all 512 active training
contexts and all 4,096 question candidate sets. It must use the current active
prefix for original, counterfactual and both permuted arrangements. It must
verify:

- eight questions match the eight named records and the active gold answer;
- every gold and candidate color is one token followed by EOS under the exact
  question suffix and production packer;
- no color string yields inconsistent first-token IDs across the prepared
  suffixes;
- no two distinct color strings share a first-token ID;
- no negative token equals the gold token;
- repeated same-color records are deduplicated rather than multiplicity-weighted;
- every question has at least one distinct non-gold candidate;
- original/counterfactual labels, factual identities, suffix boundaries,
  source/target token geometry and record-order augmentation bytes are unchanged;
- schedule, base-to-length assignment, update order, parent, tokenizer and
  production-source hashes are identical to their frozen record-order inputs.

Refuse any collision, inconsistent tokenization, empty candidate set or geometry
change. Do not skip a question, choose a different schedule row, resample a
permutation, or retry based on model outcomes. This stronger all-color expansion
may expose a suffix-specific collision that the predecessor-only audit did not;
such a refusal is useful admission evidence, not permission to relax the rule.

## Immutable source and artifact contract

Use new source and output directories. Earlier source, attempts, checkpoints,
audits and rejections remain immutable. The deployed source bundle contains
exactly these eight basenames:

- `hardest_record_color_objective_v1.py`, implementing candidate construction,
  the maximum-negative hinge and the four-context update;
- `train_hardest_record_color_v1.py`, implementing preparation, smoke and fresh
  training while reusing the frozen schedule and augmentation construction;
- immutable helper `neighbor_margin_objective_v1.py`;
- `supervise_hardest_record_color_v1.py`;
- `audit_hardest_record_color_preparation_v1.py`;
- this plan as `dev-next-iteration-analysis-v13.md`;
- generated `policy.json`;
- `independent-development-validation-lower-lr-v2.json`, the frozen lower-LR
  predecessor audit required by inherited lineage checks.

The local policy builder is preparation tooling and is not deployed. It must be
reviewed and tested locally, but it is outside the eight-file source manifest.

The policy schema is `scale72-hardest-record-color-policy/v1`; the candidate
config schema is `scale72-hardest-record-color/v1`. The source manifest hashes
all eight deployed files, including `policy.json`. The policy therefore does not
bind the manifest hash back into itself. Instead it binds the component hashes
for the trainer, objective, immutable neighbor helper, this plan/rationale and
the bundled lower-LR audit, plus the canonical record-order rejection and raw
evidence, original-host alignment-identifiability `RESULT`/`DONE`, the V13 parent,
the record-order schedule and augmentation artifacts, frozen data/tokenizers and
unchanged production src-v10. The supervisor and independent preparation auditor
bind and recheck the complete source manifest. This one-way graph avoids a
policy-to-manifest-to-policy hash cycle.

The config cannot be byte-identical to record-order because it must name the new
objective and candidate artifacts. An independent normalized comparison must
prove all non-objective fields are identical, allowing differences only in
candidate/source/schema names, objective policy, policy/source hashes, output
paths and the new candidate metadata hashes.

Preparation writes these private, original-host artifacts with exclusive
creation:

- `prepare/schedule.json`, byte-identical to the record-order schedule;
- `prepare/record-order-augmentations.json` and
  `prepare/record-order-augmentation-audit.json`, byte-identical to the frozen
  record-order artifacts;
- `prepare/hardest-color-negatives.json`;
- `prepare/hardest-color-negative-audit.json`;
- `prepare/independent-audit.json`, `prepare/DONE.json` and `config.json`.

Each transferable candidate record contains only `update`, `base_id_sha256`,
`context`, eligible-question count, total/minimum/maximum distinct-negative
counts, duplicate-same-color exclusion counts and an `ordered_candidates_sha256`.
The ordered hash commits to question index, gold token, sorted distinct negative
tokens and suffix-token hash. Raw base IDs, colors, token IDs, suffixes, prefixes,
private arrays and tensors remain on the original host. The aggregate audit
records the exact 128-update/512-context/4,096-question coverage, context and
length counts, candidate-count distributions, collision counts, schedule and
augmentation hashes, and explicit no-development/no-final/no-private-export
flags. An independent implementation must reconstruct the same candidate sets
and hashes before smoke.

Training events report finite `ce`, `mse`, `hardest_record_color_hinge`, total
loss, gradient norm, eligible and active questions, total/minimum/maximum
candidate counts, mean hardest margin and minimum hardest margin. Require
`active_questions == 0` exactly when hinge is zero and independently reconstruct
`loss = CE + 0.05*MSE + 0.1*hinge`. Report four contexts, 32 questions and 64
supervised tokens for every update. Continue hashing every checkpoint and proving
that only residual `down`/`up` parameters change while affine weights, bias and
normalization buffers remain bit-identical.

## Smoke, execution and evaluation firewall

CPU preparation and audit precede GPU work. Run one independent largest-context
8K backward smoke from a fresh V13 parent load. It must prove finite objective and
gradients, nonzero residual change, frozen-state equality, exact candidate
metadata, four-device placement and bounded peak memory. Discard smoke state.
Training starts from another fresh V13 parent load with a fresh optimizer.

Use `h100-campaign.lock` for every phase, admit only idle GPUs 0–3, refuse any
existing reservation/output/terminal artifact, and preserve unrelated GPUs 4–7
and the entire 192.222.52.111 host. Do not stop services, transfer checkpoints or
private inputs, or overwrite a failed attempt. A reversible runtime repair gets a
new immutable source/output version and preserves this scientific protocol.

Evaluation remains scientifically unchanged: the same five checkpoints, frozen
512-row selector, selection rule, 256 paired cases, 3,840 rows, controls, three
paired timing repeats, first-answer-logit boundary, native placement, precision,
fresh source prefill, cold metadata and all 79 gates. The selected checkpoint is
used for both quality and timing. Evaluation source should differ only where
needed to verify the new training lineage and objective metadata. No development
identity or long-context outcome may change selection. Final evaluation remains
forbidden unless an independent validator accepts every development gate.

## Runtime and interpretation

The completed record-order run took 207 seconds for CPU preparation, 127 seconds
for smoke and 4,388.7 seconds (73.1 minutes) for training. The all-color maximum
uses logits already materialized for CE and adds no model forward, prefix capture
or cache build. GPU training should therefore remain close to 73 minutes, with a
small arithmetic overhead for gathering and reducing at most seven candidate
logits per question. CPU preparation may take several times the prior 3.5 minutes
because it checks every color under every suffix, but it should remain a bounded
CPU phase. The prior selector plus full paired GPU development phase took 52.8
minutes; allow roughly 55 minutes for unchanged GPU evaluation and approximately
60–75 minutes for evaluation plus transfers and original-host CPU audits. These
are conditional planning estimates, not completion guarantees.

This experiment tests one candidate objective. It cannot prove that a strongest
record-color competitor causes the existing errors, that record order caused the
previous gain, or that exact alignment geometry is harmless. The development set
has only eight shared factsets per length and has been inspected adaptively across
many candidates. All 1K–8K lengths occur in training. Results apply only to this
synthetic eight-record recall task; they do not establish general-language
capability, extrapolation beyond trained lengths, equal-GPU throughput or
fresh-final performance.
