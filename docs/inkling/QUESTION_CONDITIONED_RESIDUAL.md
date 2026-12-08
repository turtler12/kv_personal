# Question-conditioned affine K/V residual

Status: CPU implementation and pre-query registration only. No new model
capture, real fit, retained-answer result, or serving-speed result is claimed.

The linked32 comparison must first be officially complete. This lane activates
only when a native full-credit case loses credit under linked mapping while
its identical-evidence control keeps full credit. Failures shared by both arms
are evidence of missing input information and do not justify a claim that a
mapper can restore facts that neither model received.

## Frozen architecture

Keep linked-evidence-3072-v1, its1024-token actual Mini donor,32 target slots,
the native opening/evidence/question, the base ridge and the original22/42
service dispatch. Change only global cached K/V at Small visits
5,11,17,23,29,35,41,47. No native opening, local cache or convolution values
are modified. The same-evidence control remains unchanged.

For each map, take the same genuine pooled Mini feature vector used by ridge
and a genuine Mini question-span feature summary from that same forward.
A rank16 residual is zero initialized. For fixed question summary it is an
affine function of the source features. Fit-only mean/variance normalization
is frozen, rather than recomputing statistics across evaluation examples.
The implementation exposes both the efficient factorized evaluation and its
explicit per-question affine weights for parity audits.

The source question summary requires actual Mini states at the observed
question positions. It cannot be replaced by native Small states, future
answer tokens, a Mini answer, or a full-original-context Mini forward.
Staged captures already include those rows. Live pooled transport needs one
additional question-summary reduction; donor and receiver IDs and model
forward lengths stay unchanged. The integration is not deployed yet.

## Data and objective

Reuse the established18-fit/6-tune/6-excluded nonbenchmark corpus split and
exact original4096-token windows starting at8192. Existing teacher terminal
labels at4096 and4160 tokens are reusable only after physical/input hash and
model checks. The real prior plan is
`761573f2bd7fd674b79c9af86a160c7a302227b1a52838a9d4b1983b021b4be9`.
Its60 native top128-plus-other records exist on secondary under
`logit-distillation-v1/results/logits/teacher`. Previously captured12-token
native heads can likewise be reused with exact physical receipts.

The fitting surrogate compares real native Small attention outputs at aligned
suffix positions to outputs computed from corrected virtual K/V, actual
baseline-student queries and actual native evidence K/V. Those student queries
and evidence are fixed during the local optimization. This is a local
attention-output surrogate, **not** end-to-end answer-accuracy optimization.
The existing teacher-query files contain Q/relative/sink values but do not
contain native attention outputs; sampled KV reconstruction must not be
relabeled as an actual kernel-output target.

Accept a checkpoint only if real terminal top128-plus-other KL improves on
tune and then on the locked excluded comparison, without increasing teacher
top1 disagreement. The excluded set is a reused nonbenchmark development
holdout, not the sealed confirmation panel. Public long32 quality comparison
follows only a locked checkpoint and preserves all actual token IDs and
matched controls. All native full-credit losses must be reported.

Upper bounds, conditional on activation:30 bounded Mini captures,30 native
Small readout captures,30 baseline-student readout captures,24 tune student
terminals and24 excluded student terminals. No new teacher-logit labels or
native heads are requested when existing exact receipts cover them. These
counts are separate from any later preregistered public comparison.

Native/linked256, natural validation, sealed confirmation and existing timing
queues have priority. No job may bypass the shared host lease or interrupt an
active request.

## Evidence collected

The CPU tests prove zero-initialization BF16 identity, agreement between the
factorized and affine forms, sensitivity to question features, rejection of
unobserved question positions, and learning opposite readout targets from
identical source features in a synthetic fixture. They do not establish
real held-out retention.

The actual30-document CPU plan is
`9c3f36bd231d6695d8849689cbf825e104444a8bcfe58bc1e92187d28ccf0b51`;
its registration is
`cbc59e7919cc7d5af0259ea350ec04b1dad4e7aff8a8fb1698e7e57bed7a46d3`.
Generated files are currently local at
`/tmp/inkling-question-residual-freeze/` and have made zero model requests.
