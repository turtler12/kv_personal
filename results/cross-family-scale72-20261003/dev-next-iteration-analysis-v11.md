# Prospective candidate: native attention-response supervision

## Decision and evidence

Run one new development candidate, `attention-response-v1`, from immutable
`attention-response-src-v1` on the original 209.20.157.40 host. Do not rerun the
completed neighbor-margin training, evaluation or K/V diagnostic. Preserve all
failed outcomes. Final data remains unused and inaccessible to this training.

Neighbor-margin step 64 passed 75/79 development gates, with unchanged mapped
and swapped-source output tokens relative to the lower-LR predecessor. Sparse
recall at 8K is 58/64; median first-answer-logit latency is 517.25 ms versus
2179.64 ms native. Speed is promising but quality/control requirements fail.
The selected training prefix activated its margin on only 11/795 eligible
pairs through step 64, so that extra objective supplied little signal.

The completed K/V diagnostic gives 506/512 native, 490/512 mapped,
481/512 native-K/mapped-V and 429/512 mapped-K/native-V correct. The K hybrid
rescues 15 mapped failures but loses 24 mapped successes; the V hybrid rescues
10 and loses 71. This supports testing joint query-conditioned supervision,
not declaring either channel uniquely responsible. Native first-answer
probabilities exceed 0.999 on 504/512 diagnostic pairs, so ordinary
temperature-one logit distillation would mostly duplicate answer CE.

The independent neighbor evaluation audit is SHA256
`790cb6fea51e93659af0c2a06940b5ab8692ca725f982f4804a876cd516c45e7`.
The independent hybrid audit is SHA256
`2700a4c730e037079c3405f6b99e354b7f12ff56d9f57b658fcfa63b95d2d185`.
The deployment policy will bind both audits and their completed raw evidence.

## Single scientific change

Retain the current equal-context answer/EOS CE + 0.05 normalized cache MSE +
0.1 preceding-record margin (margin 1.0). Add **0.05 times the mean cosine
distance between mapped and native attention responses** entering each
`self_attn.o_proj`, at the two positions predicting the answer and EOS:

`L = L_existing + 0.05 * mean_context,question,layer,position(1 - cosine(student, stopgrad(teacher)))`.

Average equally over two contexts, eight questions, all 80 Qwen layers and
the two supervised positions. Compute cosine in FP32 with epsilon 1e-8.
The native teacher and mapped receiver execute in the unchanged frozen BF16
SDPA configuration. This coefficient is a prospective engineering choice;
there is no coefficient, layer or position sweep for this candidate.

Use `o_proj` forward pre-hooks, following the repository's existing capture
pattern. Do not recreate RoPE, grouped-query attention or attention matrices.
Teacher responses are detached. Student responses retain gradients through
both mapped keys and values into the mapper's residual `down`/`up` parameters.
Both language models, mapper affine weights and normalization state stay frozen.

## Fixed initialization and protocol

Freshly reload campaign-v13's selected step-1024 parent checkpoint, SHA256
`3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5`.
This matches neighbor-margin initialization; do not warm-start from a selected
neighbor checkpoint or from smoke mutations.

Keep the exact 128-row training schedule (32 identities each at 1K, 2K, 4K,
8K), original/counterfactual contexts, seed 202610041, rank 64 residual-only
trainability, AdamW LR 3.75e-6, epsilon 1e-6, weight decay 0.001, foreach false,
gradient clipping 1.0 and checkpoint steps 0/32/64/96/128. Schedule SHA256 is
`6ff8a0d44ef26c7d5c3c03e7607948c5fee641d2bd1487bb02786af48baca4fb`.
Keep production src-v10, numerical settings and GPU placement unchanged.
Training reads no development/final text; no captures are persisted.

## Bounded training implementation and smoke

Capture source features as before. For each context, retain the exact native
prefix cache from the target prefill already required for cache MSE. Extract
target content with the existing production helper and the same CPU BF16
round trip. Run eight native suffix forwards under no_grad using fresh clones
of that native cache. Capture only the two supervised response vectors per
layer as detached CPU FP32 tensors, then release native caches before the
mapped backward pass. Process original and counterfactual captures sequentially.

This adds 16 no-gradient suffix forwards per update and no extra prefix
prefill. Response storage is about 5 MiB per question across 80 layers;
do not retain full hidden sequences or attention matrices. Training overhead
does not enter inference timing. Actual GPU memory and finite gradients must
pass a training-only 8K smoke before a fresh parent load starts training.

Validate hook coverage, exact supervised positions, layer count, finite values,
teacher detachment, fresh cache cloning, gradient flow, averaging and cleanup
on exceptions. Record the additional loss, its coefficient, teacher suffix
count, supervised position count and layer count in each update. Confirm
only residual parameters change, and independently hash checkpoint states.

## Admission and evaluation firewall

Use only GPUs 0–3 on the original host, holding h100-campaign.lock throughout
each child. Recheck idle selected GPUs and capacity; preserve unrelated GPUs
4–7 and all of host192.222.52.111. No service stops, data deletions or checkpoint
transfers. CPU preparation independently proves exact schedule/data/lineage
bindings before smoke. Preserve any runtime failure in its immutable source
and output directory; repairs get a new version, without changing science.

After training, use the unchanged development selector and all 79 gates.
Measure quality and paired latency with the same selected checkpoint and
configuration, fresh source prefill and cold metadata. Native Qwen uses the
same receiver placement. The total transfer uses four H100s; native uses three.
Do not claim full-decode latency from first-answer-logit measurements.

Final evaluation remains locked until independent development acceptance.
Never tune on final outcomes. If this candidate fails, retain its result and
make any subsequent scientific change prospective. This is an adaptive
synthetic eight-record recall experiment; all tested lengths are trained,
and it does not establish general-language quality.

## Risks

Native teachers sometimes err. Intermediate response matching can penalize
useful compensations, and cosine distance ignores response magnitude. The
chosen coefficient may be too weak or too strong. None is preemptively fixed
using development outcomes; evaluate this one declared candidate honestly.
