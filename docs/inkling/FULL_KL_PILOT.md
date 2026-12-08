# Finite full-vocabulary continuation KL pilot

This separate candidate optimizes actual packed native Small output distributions,
not an attention-readout surrogate. No gradient through vLLM is claimed. Sixteen
coefficients multiply the locked rank16 residual's eight global K/V branches;
zero is bitwise the base ridge cache. Coefficients are optimized by paired
Rademacher finite differences using the true full-model continuation objective.

`inkling_full_kl_policy.SETTINGS` freezes seed7316,18 updates,batch6,perturbation0.1,
learning rate0.05/(step**0.602),gradient norm1,coefficient bounds[-1,1],and tuning
at0/6/12/18. Perturbations may reach[-1.1,1.1]. Original18/6/6 document groups,
4096-token native prefixes and64 observed following corpus tokens are unchanged.
Source selection and actual Mini features see only the prefix; no continuation
lookahead. This is continuation fidelity, not an answer-accuracy claim.

The worker hooks the native final normalized residual, projects64 causal rows
through the real Small output head with all8 TP ranks, and computes Lily's
full-vocabulary FP32 log-softmax forward KL inside rank0. Teacher vectors are
stored once on the host; optimizer trials return scalar/row losses and receipts,
never full student logits. One zero-identity validation vector is retained.
Native API `prompt_logprobs` must not be used: that mode bypasses external KV
reads in the inspected runtime. All mapped trials instead verify real8-rank
load receipts and contiguous native suffix completion.

Before fitting, a real native4095-token prefix is captured and restored into a
4160-token request. Its64 causal distributions must have KL<=1e-5 and identical
native top1 against the full-native teacher. A zero-coefficient cache must match
base BF16 tensors and produce bitwise identical full logits. No parity weakening
or automatic failed-request retry is permitted. An all-zero fitted residual basis
stops before model calls because it offers no optimization direction.

Budget:30 native teachers,216 fit trials,24 tune trials,12 excluded trials,
plus4 preflight requests=286 Small requests. Existing verified donor/head captures
are reused. Four public semantic development answers are permitted only after
at least1% and1e-6 excluded KL improvement with no top1/NLL regression. The
selected checkpoint is locked before excluded evaluation. Matched original
linked32 mapped and passage-only controls are reused; official paired QA is
required before any promotion. No seal or external publication is authorized.

The detached `scripts.inkling_full_kl_run` supervisor verifies its source hashes,
privately archives and reads back preregistration before model work, waits for
real complete rank16 weights and configured higher-priority jobs, acquires the
shared GPU lease for each phase, and checks actual idle hardware. Successful
phases and individual completed requests can resume; interrupted requests require
explicit evidence-based recovery. Failed attempts are preserved. The offline
`inkling_full_kl_audit` checks exact budgets, causal rows, teacher physical hashes,
all worker loads and heldout qualification. Private R2 archives preserve logs,
checkpoints and receipts; large raw vectors/caches remain host-local with hashes.
