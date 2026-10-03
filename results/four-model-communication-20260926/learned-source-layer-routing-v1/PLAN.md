# Learned source-layer routing: frozen mechanism study

This plan was specified after the accepted rank4 failure and frozen before
recipient training or measurement on the new cohort. Source capture does not
inspect recipient outcomes. The reviewed runtime protocol binds this plan,
the exact data, code, and decision-contract-v1.json before recipient execution.
The four-model task remains incomplete at 0/48 qualified paths.

## Question and interpretation

Does letting the translator combine source layers improve its use of source
content, compared with continuing the same translator with its fixed layer
selection? The current translator selects one of 36 Qwen layers for each of
32 Phi layers, concatenates it with source layer0, and encodes it to rank256.
The experiment preserves that width, token alignment and decoder.

The preceding rank4 study was valid but failed all8 margin gates and4 of6
preservation gates. Its median margin decreased from.0961705 to.0727177 and
median own-NLL increased.0602252. This motivates an architecture discriminator;
it does not prove hard layer selection is the failure cause. Global clipping
is observed, not established as the cause. Neither training fit nor this
mechanism study can establish route quality.

## Fixed parent and two arms

Both arms start from the rank1 broad endpoint, serialized SHA
cf1cd7b4a3ebfb0ef3f2399da613c5def0272d68d6ae47e7e9ad73b6d330063b,
392226317bytes, step116 from the original step4608 parent. The preceding
rank4 completion audit reproduced this endpoint exactly. Do not choose a
different parent based on the new examples or outcomes.

Both arms use the same additive router forward. Control keeps its routing
weights fixed at the parent's exact one-hot selection. Treatment learns32x36
FP32 weights and projects each row onto the nonnegative unit simplex after
every update. Source layer0 remains the fixed second feature block and an
eligible donor in the first block. Forward uses selected_source plus
(weights-initial_one_hot) times all source layers, giving zero residual at
initialization. No finite-softmax approximation, token ID reconstruction,
recipient document prefill, or changes to alignment are introduced.

Both arms train all the original adapter parameters for128 updates, four exact
passes over32 optimization cases in a frozen order. There is one optimizer
step per paired original/counterfactual case. Shared-parameter AdamW:
lr3e-5,epsilon1e-6,weight_decay.01,foreachFalse,fresh optimizer. Treatment
routing group:lr.003,weight_decay0. Global gradient norm clip1 covers all
trainable parameters. The larger router learning rate is fixed prospectively
because a3e-5 step on direct simplex coordinates would allow little movement
within128 updates; this is a design choice, not an empirically selected rate.
Keep CE1,teacherKL1,cacheMSE.02,ranking1,hinge margin1 from rank1 training.
Log adapter-group, router-group and combined preclip norms, clipping scale,
and complete objective arithmetic. Router gradients change shared clipping
and can therefore change the effective adapter step; report this limitation.

This comparison adds1152 optimized scalars and changes constrained optimizer
geometry. It tests the availability of routing freedom; it is not a claim of
identical parameter count, optimizer trajectory, memory or computational cost.
No early stopping, checkpoint selection, tuning after validation, or extra
updates. Only the prescribed update128 endpoints are compared.

## Data before model execution

Create64 new synthetic semantic pairs:32 optimization and32 internal
validation, each eight cases/category across lookup,prose,relation,comparison.
Each category/split covers all eight original colors once, with deterministic
8/16/32-record assignment3/3/2. Seed2026093001. Optimization and validation
use different prospectively written document+question template families,
also different from historical template families. Common task-format words
and color vocabulary can overlap; do not claim lexical disjointness.

For each fixed category/split/color/length stratum, choose the first candidate
in a deterministic sequence of at most32 attempts that passes offline
geometry and answer-boundary checks. This filter may use tokenizer output,
never model output. Save all candidates/rejection reasons. If any stratum
cannot be filled, stop and revise the data design before model execution.
All64 original and counterfactual identities, keys and full documents must
be disjoint from parent1536-case training, previous paired studies and prior
DEV/heldout cases. Preserve and hash the complete prior-corpus inventory.
All29 earlier paired cases were already in parent training and cannot serve
as novel validation.

An independent semantic validator must reconstruct original/counterfactual
answers from their records, links or scores, require different gold answers
with an identical question and valid gold+EOS seams, and verify split,
category,color,length and template-family balance. No native-success
filtering or replacement after model execution. Retire internal validation
after its one endpoint comparison, including a failed or uninterpretable
result. It becomes development evidence for any subsequent work.

## Measurements and fixed gates

Use all64 directions from the32 internal-validation pairs; report all128
directions including optimized cases. A pair has positive delta only if
both its original and counterfactual treatment-minus-control margins are
strictly positive. Margin is crossed-source gold NLL minus own-source gold
NLL, averaged over exactly gold tokens including EOS. TeacherKL is computed
on the same own-source answer positions against native recipient output.

Require the following internal-validation conditions jointly:

- Positive paired margin delta on at least48/64 directions and24/32 pairs,
  at least12/16 directions and6/8 pairs in every category, and at least24/32
  directions of each original/counterfactual variant.
- Overall median delta at least.10nat/token; every category and each variant
  median strictly positive. Treatment absolute median margin at least.25.
- At least16/64 treatment margins at least1nat/token, gain overcontrol at
  least12, and at least one in every category and four of each variant.
- For own-NLL and teacherKL degradation relative to control, median at
  most.05overall, at most.10each category and each variant, and at most six
  directions above.25. Apply these same preservation limits to each endpoint
  against the common parent, so shared deterioration cannot be hidden.
- Both endpoints must retain at least the parent's count of greedy exact
  gold+EOS answers on the internal-validation directions, where exactness is
  determined from every token's argmax on the gold continuation. When all
  tokens match, this is equivalent to deterministic greedy continuation.
- The treatment must show finite nonzero routing movement, finite routing
  gradients, and positive median treatment-control margin delta on the
  optimized split. No arbitrary minimum weight movement determines efficacy.

Before interpreting the mechanism, native recipient reference must answer
at least60/64 internal-validation directions exactly through EOS, at least
14/16 per category and at least28/32 directions of each variant. Otherwise retain
all outcomes and classify insufficient-native-reference; do not change the
cohort, denominators or thresholds. No claim of general task quality follows
from this native reference.

Record physical pre-adapter source-zero NLL and exactness for parent and
both endpoints. It supplies no source IDs or cached prefix values; all raw
source cache tensors are zero before routing/adapter operations. Compare
these controls descriptively alongside the primary crossed-source contrast.
They remain mandatory in future protocol-v2 route qualification.

Classifications: invalid execution/provenance/parity; insufficient-native-
reference; routing-not-exercised; margin-failure; harmful-tradeoff; or
mechanism-supported. Only a valid exercised treatment meeting every margin
and preservation gate supports a new generalization-study plan. Similar
improvement by both arms supports continuation rather than routing. Optimized
improvement alone is not generalization. Valid negative evidence permits
reviewing causal-token mixing versus a matched pointwise residual; an invalid
study must be repaired and does not advance mechanisms. No automatic DEV,
heldout, latency or route-quality evaluation is authorized by a mechanism pass.

## Execution invariants and planned accounting

Reuse the bound Qwen source FP16 and Phi recipient FP32 with FP16-valued
coefficients, eager attention, TF32 disabled, no recipient parameter updates.
Cache conversion feeds only recipient suffix IDs and gold continuation;
native full-prefix teacher is a separately marked training/reference path.
Preserve the established hook inventory and persist actual input IDs for
every mapped call in this small study, rather than sampled lengths alone.

All128 source captures are shared by both arms. Source process exits and
strictly releases memory before recipient residency. Never load the entire
source-cache corpus onto the GPU. Validate every capture hash/identity and
geometry before use. For internal validation, do not compute model outcomes
until both endpoint files and their exact hashes are fixed.

Recipient accounting confirmed by implementation review:256updates produce512teacher and1024mapped
training forwards. Three endpoint diagnostics(parent,control,treatment),
128directions each, produce1152mapped own/crossed/source-zero forwards with
128shared native teacher references. Initial parity uses the first optimization
case per category in both directions:8parent own outputs plus8control and8
treatment; the8parent rows are reused in the final immutable-parent diagnostic,
giving16additional mapped calls. Total2832recipient plus128source forwards.
Actual counts, including parity/reference replays, must match this frozen
contract; no uncounted model calls or endpoint selection are allowed. Native exactness comes from the existing teacher
logits, not an uncounted generation pass.

Initial CPU features, encoding and complete cache output must match parent
exactly. On the eight fixed optimization directions, require CUDA complete
mapped-cache exactness and own-NLL replay tolerance1e-5; no additional initial
margin replay is counted. Projection
invariants and usable gradients are mandatory. Endpoint reloads must reproduce
state manifests. Record source-only inputs, all K/V gradient flags, target
immutability and adapter immutability during measurement. Preserve primary
and cleanup errors. Strict final allocated and reserved CUDA bytes must be0.

Use the existing persistent GH200 lock without unlinking or inode replacement;
inspect all local and remote jobs before launch. Preserve service25085 and
all other workloads. Keep64GiBfree admission,52GiBallocator,60GiBown-process,
30GiBdiskreserve. Exact additional disk demand follows actual prepared
geometry plus128serialized captures, endpoint/atomic-write/journal allowance.
Admission and watchdog caps are not ETAs. Metadata/code may be uploaded only
under the already authorized task directory. No use or reroute of the pending
H100 cache/checkpoint tensor upload.

The executable recipient protocol has a3600second failure ceiling, not an ETA.
Captured source files already exist on disk before recipient admission.
Additional disk admission reserves two392MiB endpoints, one392MiB atomic
checkpoint,512MiB metadata/journals,256MiB shared teacher references and30GiB
free disk. Capture process and monitor absence, strictzero cleanup, all128
filehashes, and persistentlock release are required before recipient launch.
