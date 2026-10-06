# Frozen K/V hybrid diagnostic after neighbor-margin rejection

Prospectively fixed before this diagnostic runs. The completed neighbor-margin
candidate is protocol-valid but fails the same four of79 development gates.
Independent audit SHA256:790cb6fea51e93659af0c2a06940b5ab8692ca725f982f4804a876cd516c45e7.
Main sparse/dense and swapped-source saved answer IDs and termination flags are
unchanged from the lower-LR candidate. Selector498→500/512 represents one question
at two lengths. The neighbor margin activated only11of795eligible pairs by the
selected update64 (8of64updates), so this small added signal did not repair the
long-context errors. This does not establish why the mapper fails.

Run one development-only diagnostic on the original209host, source kv-hybrid-src-v1,
output neighbor-kv-hybrid-v1. Keep selected checkpoint430e54a5990af6fefc442e055ff4df9edb6cd4f5a3e66e4151dda93fc2c58ec2,
production src-v10, BF16 models/mapper, sparse character-overlap alignment and
8-layer cache construction. Keep source/mapper onGPU0 and receiver27/27/26 layers
onGPUs1/2/3. No optimizer, training updates, checkpoint selection or final-data use.

Use all256frozen paired development cases (64per1K/2K/4K/8K), both original and
swapped context, and four arms: nativeK/nativeV, mappedK/mappedV, nativeK/mappedV,
mappedK/nativeV. Total2048requests. Cache keys are already in target positional
coordinates; mix only at identical token axes/layer/head shapes, dtype and device.
Clone every arm's prefix cache independently and use the same question suffix.
Require native/native and mapped/mapped saved IDs and termination to match all
corresponding completed reference rows. Refuse mismatched geometry, nonfinite
values, duplicate/missing rows or behavior drift. Preserve errors and partial rows.
Record newly observed terminal EOS IDs; older reference rows omitted these IDs,
so baseline parity can bind only saved answer IDs and recorded termination flags.

Measure exact answer correctness under each active context, first-logit finiteness
and NLL against that context's actual answer. Report conditional rescue of mapped
failures where native succeeds, and regressions on native-correct cases. Replacing
keys or values changes coupled computations; a rescue indicates sensitivity and
does not uniquely prove causality. Native-cache hybrids require target prefill and
are not serving optimizations. No latency or accepted-quality claim comes from
this diagnostic, and all79 gates and the untouched final-set firewall stay fixed.
The next scientific change must be justified from this completed evidence and
recorded prospectively; no margin/weight sweep is authorized by this plan.

Admit only after full independent completed-development validation, source/hash
checks and emptyGPU0–3 verification under h100-campaign.lock. Child inherits the
lock. Preserve unrelatedGPU4–7jobs and the entire host192.222.52.111. No service
stops, data deletion or private tensor/checkpoint transfer. Completed generated
result rows and hash/count metadata may be retrieved for independent validation.
This remains adaptive synthetic eight-record recall development analysis.
