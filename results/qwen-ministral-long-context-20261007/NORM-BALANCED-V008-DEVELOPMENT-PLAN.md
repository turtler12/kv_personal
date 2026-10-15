# Development experiment v008: balance fact-cache supervision on TRAIN

This experiment tests whether giving the existing fact-cache loss a material,
bounded gradient contribution improves transfer. The completed twelve-case
gradient diagnostic found small combined-gradient changes for v007's sampling
change. It does not establish why v007 failed, equivalent AdamW updates, or a
capacity limit. The new treatment changes auxiliary weighting only; the mapper
architecture, fact sampler, token alignment, frozen LMs and inference path remain
unchanged. Final model outcomes remain unopened.

## Fixed treatment

Start once from checkpoint SHA
767e6b3afe4a5da4256241468e679f7feed5122e4f74cd887fa6718643df9b6a.
Use v007's ordered 128 TRAIN examples: indices 188 through 251 independently at
16K and 32K, alternating budgets, seed 20261016, joint mode, rank 64, chunk size
512, AdamW learning rate 3e-6, weight decay zero, and clipping at norm 1.
Keep the existing 64-uniform/64-fact cache sampler and normalized cache MSE.
Use the fixed step-128 endpoint regardless of intermediate DEV outcomes.
Existing DEV monitoring at steps 0/32/64/96/128 is retained and cannot select the
endpoint or change this treatment.

On each current TRAIN example, let B = KL + 0.5 CE and C = fact-cache MSE.
Compute actual VJPs of B and C over the ordered trainable mapper parameters,
without populating parameter .grad fields or mutating any model or optimizer.
Compute detached Euclidean norms nB and nC, then a detached scalar
lambda = min(5000, max(0.05, 0.1 * nB / nC)).
Fail and preserve the attempt if either norm is zero or nonfinite; do not hide
undefined balancing with an epsilon. Missing parameter gradients are explicit
zeros only where the existing mapper legitimately has unused parameters; report
their identities and reject an entirely disconnected objective.
Release both probe-gradient sets before the final backward. Perform the actual
backward of B + lambda C, followed by the unchanged clipping and optimizer step.
Do not synthesize this backward by adding the separate probe gradients.

Record both probe norms, unclamped and applied lambda, lower/upper-bound hits,
nominal achieved ratio lambda*nC/nB, the unchanged loss components, final gradient
norm and case/sampling identities for every step. Both LMs must remain frozen.
Verify that probe calls leave .grad fields, mapper state and optimizer state
unchanged. Norm balancing uses current TRAIN data only, with no DEV gradients,
DEV outcomes, final data, or fact metadata in inference. A nominal 10% component
norm does not imply a 10% combined-gradient change or AdamW update. The bounds are
engineering safeguards, not a claim that these weights are effective or safe.

## Fixed comparison and advancement

Re-evaluate the existing fact-v007 fixed step-128 endpoint and the new fixed
step-128 endpoint on the same 48 DEV cases: indices 36 through 59 at each length,
eight lookup, eight composition and eight prose cases per length. Do not rerun
control training or select cases by outcome. Preserve native, split-native,
mapped, zero, wrong-source and source arms plus all existing integrity, timing,
placement and frozen-model evidence. This is a development comparison; original
campaign scientific gates and final sample requirements are unchanged.

Advance only if the treatment improves mapped correctness by at least 2/24 at
EACH length, improves composition by at least 1/8 at EACH length, and loses no
lookup or prose correctness at either length. Native reconstruction integrity
must pass under the unchanged criteria. Failure, nonfinite values, resource
limits and partial runs are retained; they do not count as success.

Before full training, an independently reviewed TRAIN-only one-case execution
must verify the probe invariants, final backward, recorded ratio, absence of LM
gradients, and actual peak memory/time. It must use a separate throwaway mapper
instance from the same checkpoint and cannot become the training initialization
or influence the fixed formula. Failed preflight requires a documented repair
before a new attempt, never silent parameter tuning.

## Execution boundaries

Use Lily source and mapper on CUDA0 and receiver on CUDA1 only after all four
existing locks are acquired and the GPUs are verified idle. Preserve all earlier
packages, attempts and unrelated work. Deploy a new immutable v008 package and
bind source, model, tokenizer and runtime hashes. Inspect current supervisors
before launch; never queue, duplicate or preempt a running job. Preregister the
actual bounded supervisor limits and immutable implementation before execution.
This plan authorizes preparation; no v008 GPU job is launched by writing it.
