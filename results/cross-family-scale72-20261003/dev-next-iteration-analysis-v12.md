# Prospective candidate: train-only record-order augmentation

This plan is fixed before preparing or running the new GPU candidate. The latest
attention-response experiment is protocol-valid but rejected: 75 of 79 gates pass.
Sparse recall at 1K/2K/4K/8K is 63/62/62/59 of 64, versus native 63/63/64/64.
Its 8K accuracy and native gap fail; the 4K changed-answer counterfactual scores
14/16, and one 8K answer differs between dense and sparse implementations.
The frozen final set has never been evaluated.

Canonical attention-response independent audit SHA256:
`265f577b8abe9b749af3d4b6e2f50083d0993d012c0fbe9497685a4cb56b0aa4`.
Neighbor-margin baseline audit SHA256:
`790cb6fea51e93659af0c2a06940b5ab8692ca725f982f4804a876cd516c45e7`.

## Evidence and hypothesis

Eight of the ten sparse mistakes answer with the preceding record's color. Seven
mistakes are two question identities repeated across lengths. These are descriptive
development observations, not proof of the underlying mechanism. The attention
term decreases during training but best selector accuracy falls from the preceding
neighbor-margin candidate's 500/512 to 497/512. Both candidates answer 246/256
paired original-context development questions correctly. Speed is effectively
unchanged; there is no inference-path modification to credit for the small timing
differences.

The next hypothesis is that exposing each training fact set in two different record
orders will reduce dependence on incidental record position and neighbors. This is
better supported than another sweep of attention weights or the margin threshold.
Only training identities determine the augmentation. No development or final
identity, question, answer, error, score, or generated output selects a permutation.

## One scientific change relative to the neighbor-margin recipe

Candidate `record-order-v1` uses source `record-order-src-v1`. It reloads the same
original `campaign-v13` step-1024 parent with fresh optimizer state; it does not
inherit the failed attention-response mapper. Keep the exact 128-update frozen
schedule and its base-to-length assignment: 128 unique training bases, 32 at each
of 1K/2K/4K/8K. Keep rank-64 residual-only training, frozen affine/statistic tensors,
learning rate 3.75e-6, AdamW epsilon 1e-6, weight decay 0.001, foreach false, clip 1,
and checkpoints at updates 0/32/64/96/128. Both LMs stay frozen BF16 with unchanged
SDPA, placement, cache mathematics and FP32 trainable mapper.

For each scheduled base, add exactly one deterministic arrangement of its eight
factual records. Seed the local generator from augmentation seed **202610052** and
the original frozen fact-identity hash. Accept the first permutation with no fixed
record position and no original directed adjacent record pair. No fallback,
token-length retry, model-outcome retry, learned ranking or permutation search
against development is allowed. CPU preparation must establish feasibility for all
training bases before any GPU work.

The exact deterministic algorithm is:

1. Extract pairs with the existing regex `The (\w+) box is (\w+)\.` from the
   original prefix and require eight distinct names. The original identity is
   `sha256(json.dumps(sorted(pairs)).encode("utf-8")).hexdigest()`, with standard
   Python JSON defaults. Recompute it and require equality with the frozen identity.
2. Form ASCII bytes `record-order-v1:202610052:{identity_sha}`. Convert their
   SHA256 digest to an unsigned big-endian integer and seed `random.Random` with it.
3. For each attempt, start a fresh `list(range(8))` and call that generator's
   `shuffle`. A candidate maps destination slot to original slot. Accept the first
   candidate where every `candidate[i] != i` and none of its seven adjacent index
   pairs belongs to `{(i, i + 1) for i in range(7)}`. Cap at 100,000 attempts and
   refuse if none passes; do not change the seed or relax constraints.
4. Record the one-based attempt count and the permutation hash computed as
   `sha256(json.dumps(candidate, separators=(",", ":")).encode("ascii")).hexdigest()`.
   The independent auditor reproduces the complete candidate sequence and result.

Permute only the eight factual sentence spans in place, preserving every other
byte and filler slot. Apply the identical permutation to the original and its
existing counterfactual prefix. Preserve questions, name-to-answer mapping, factual
identity, and counterfactual labels. Recompute predecessor-color negatives from
each arrangement using the unchanged negative construction rule.

Each optimizer update averages four contexts equally: original/counterfactual in
the original order, and original/counterfactual in the new order. Each context uses
the existing answer-and-EOS CE + 0.05 normalized-cache MSE + 0.1 neighbor hinge
(margin 1.0). There is no attention-response term. Capture and backpropagate one
context at a time with weight 0.25 to bound memory, then perform exactly one gradient
clip and optimizer step. The update count and learning rate are unchanged; total
training compute approximately doubles, which must be disclosed in comparisons.
There is no duplicated-original-order control with matched compute. Therefore any
performance change is evidence about this candidate as a whole and cannot be
causally attributed solely to record-order diversity.

## Mandatory admission and evaluation

An independent CPU audit on the original host must verify every permutation is an
eight-record bijection, has no fixed position or retained directed adjacency, and
preserves the original and counterfactual fact identities and labels. Verify both
tokenizers, prefix and answer boundaries, actual production answer/EOS inputs,
masks and labels, equal-length paired geometry, regenerated negatives, no distinct
answer-token collisions, complete base coverage, and unchanged schedule hashes.
Refuse unexpected geometry rather than alter, resample or omit a training base.
Persist hashes/counts; private datasets and tensors remain on the original host.

Bind the completed attention-response rejection, neighbor-margin baseline, their
strict audits, training lineage, original parent and frozen data/source hashes in
the new policy. No development or final inference occurs during preparation,
smoke or training. Run the largest-context smoke before the fresh training process;
discard smoke state. Verify finite gradients and frozen-state equality in place.

Preserve the existing five-checkpoint selector, native/dense/sparse paired evaluation,
all controls, repetitions, placement, timing boundaries, data and all 79 strict
boolean acceptance gates. Use the selected checkpoint for both quality and timing.
Do not change selection to exploit the new long-context development outcomes.
Only a fully independently accepted development candidate may reach a fresh-final
evaluation. Preserve any rejection and do not tune on final results.

Run only on `ubuntu@209.20.157.40` under `h100-campaign.lock`, with source/mapper
on GPU0 and the 80 Qwen layers on GPUs1/2/3 in 27/27/26 groups. Recheck free capacity
at admission; preserve unrelated services on GPUs4–7 and the entire host
`192.222.52.111`. Use new immutable source/output directories; no duplicate phases.

## Runtime and interpretation

The comparable neighbor-margin training took 32.1 minutes for 128 updates.
Two arrangements suggest roughly 64–75 minutes of training, plus smoke and the
approximately 52-minute development evaluation. These are estimates, not completion
guarantees. No model-quality improvement is assumed.

This remains adaptive synthetic eight-record recall. Development has eight shared
fact sets per length and dependent questions; all four lengths occur in training.
It cannot establish general-language capability or extrapolation beyond training
length. Latency ends at the first answer logit and includes fresh source prefill
and cold metadata; transfer uses four H100s versus three for native Qwen.
