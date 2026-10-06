# Prospective candidate: bounded long-context adaptation

V13 completed its full development evaluation and was rejected; no final test
ran. The selected checkpoint is step1024, SHA256
`3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5`.
This proposal is frozen before the next GPU candidate. Its launch also requires
the independent V13 row, token-decoding and checkpoint audits to pass.

## Development evidence

V13's short-context selection accuracy rose from419/512 at initialization to
493/512 at step1024. Sparse development recall is63/64,61/64,60/64,57/64 at
1K,2K,4K,8K. All timing repetitions reproduce one 8K dense/sparse answer
mismatch. The changed-fact controls fail at2K and4K. Failures include a question
that fails at every length plus additional questions at longer contexts. These
patterns justify testing exposure to longer contexts; they do not prove that
length is the sole cause. Previous precision and rank experiments did not fix
the substantive recall errors. More short-context updates alone have not met
the full four-length acceptance criteria.

## Fixed candidate

- Warm-start the selected V13 mapper on its original host. Preserve every V13
  artifact. Freeze the fitted affine mapping and all normalization/layer buffers;
  update only the rank64 residual's down/up parameters.
- Use exactly the128 existing training fact identities, one visit each. Assign
  32 identities to each of1K,2K,4K,8K using a fixed seeded permutation, then freeze
  a separately seeded update order. Extend only training prefixes with the
  existing length builder. Derive original/swapped answer labels with the
  existing counterfactual helper. Never use development or final text for training.
- Run128 updates, each supervising all8 questions in both original and swapped
  contexts (16 questions/32 answer-and-EOS tokens). Keep CE+0.05 normalized cache
  MSE, fresh AdamW, learning rate7.5e-6, epsilon1e-6, weight decay0.001, global
  gradient clipping1.0 and the existing model precision/placement.
- Capture only the current context pair on demand and discard it after its
  update. Do not build a persistent1.8TB capture collection or refit the ridge.
- Before training, run a separate8K paired backward/update smoke. Require finite
  loss/gradients/state, exact frozen parameters, correct placement and recorded
  peak memory. Training reloads the parent checkpoint and a fresh optimizer,
  discarding the smoke update. Any runtime failure is preserved; repairs require
  a new immutable source/output version.
- Save checkpoints at0/32/64/96/128 updates, including the unchanged starting
  candidate. Select with the original frozen512 short-context development rows:
  highest exact accuracy, then lowest first-token NLL, then earliest step.
- Run the same256-case,3,840-row four-length paired development evaluation and
  all existing quality, control, parity and speed gates. Do not lower a gate.
  Only a fully accepted candidate may use the already-frozen, unused final set.
  Use the same selected checkpoint/configuration for quality and paired timing.

## Scope and resources

This is an adaptive candidate-performance experiment. It changes training
distribution and adds optimizer updates; without a matched short continuation
control, an improvement cannot be attributed solely to context length. All
1K–8K lengths will be represented in training, so describe future evaluation as
synthetic-recall generalization to held-out identities, not length extrapolation
over that range. Do not claim general-language capability.

Keep source/mapper on GPU0 and Qwen on GPUs1–3 on209.20.157.40. Native uses the
same three receiver GPUs; transfer uses one additional source GPU. Hold the
existing nonblocking h100-campaign.lock for preparation/smoke/training. Preserve
the protected host192.222.52.111, every unrelated process and all private tensors.
Count fresh source prefill and cold metadata during paired timing. Save real
validated PNG/PDF figures and report either acceptance or rejection honestly.
