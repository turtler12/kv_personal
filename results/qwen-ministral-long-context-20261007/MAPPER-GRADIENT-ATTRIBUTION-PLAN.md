# Paired supervision gradient attribution before further training

The fixed uniform and fact-mixed128-update endpoints have identical correctness on
48 fresh DEV cases and identical generated outputs on44. Neither arm passes the
fixed scientific gates. Source reconstruction succeeds on many mapped composition
and32K lookup failures. The changed auxiliary cache loss is a small scalar term,
but scalar loss size does not establish gradient influence. No implementation
defect or causal explanation is established by those observations.

At the exact unchanged common starting checkpoint SHA
767e6b3afe4a5da4256241468e679f7feed5122e4f74cd887fa6718643df9b6a,
measure twelve already-seen DEV cases: indices12 through17 at each16K and32K,
two lookup, two composition and two prose cases per length. Bind the same immutable
v007 code, seed20261016, model revisions, framing and realized sampling identities.
Do not choose cases using loss or output results. Perform no optimizer updates,
training steps, parameter mutation or new checkpoint selection. Both LMs stay frozen.

Reproduce the exact existing objective KL +0.5 CE +0.05 cache loss. Collect separate
gradient norms, pairwise dot products/cosines for KL, CE, uniform128-position cache
loss and mixed64uniform+64fact cache loss. Measure uniform versus fact combined
gradients before and after the exact existing clipping rule, globally and by
parameter group, with finite checks and explicit zero-norm handling. Store scalar
losses separately. Preserve each measurement and suffix-only receiver forward
trace; no receiver context prefill is used by the mapped student.

The production fact sampler accepts TRAIN only. For this explicitly offline DEV
attribution, an adapter may pass a shallow sampling-only proxy whose sole changed
field is split=TRAIN. Require the original case to be DEV, record original/proxy
hashes and changed field, and retain original identities everywhere else. Gold fact
positions are used only in this attribution, never at inference. FINAL is rejected.

Classify the changed auxiliary supervision as a small update-direction perturbation
only if median relative combined-gradient change is at most0.05 AND median cosine
is at least0.999 within EVERY lookup/composition by budget cell. Otherwise this
explanation is unsupported. This small diagnostic criterion is not a model-quality
success gate or proof of causality, equivalence, capacity limits or generalization.
All original campaign acceptance criteria remain unchanged.

Use Lily source+mapperCUDA0 and receiverCUDA1 only under the existing campaign,
source64-resource and both per-GPU locks. Inspect prior jobs first; never duplicate
or preempt. Preserve attempts/resource failures. Review mathematical, framing,
identity and no-update tests before deployment. No final model outcomes are read.
