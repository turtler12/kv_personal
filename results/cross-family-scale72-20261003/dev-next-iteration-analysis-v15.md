# Prospective candidate: expand unique training facts

Run one development-only candidate, `expanded-facts-v1`, from immutable source
`expanded-facts-src-v1`. Its evaluation uses `expanded-facts-evaluation-v1` and
`expanded-facts-evaluation-src-v1`. Increase the training pool from 128 to 512
unique bases by retaining the existing 128 and adding 384 independently generated
bases. Train for 512 updates, with one visit per base. Keep the hardest-record-color
objective, four-context recipe and mapper architecture. This is a joint increase
in fact diversity and optimization exposure, not a matched-compute causal test.
It authorizes no final evaluation or further candidate-size/seed sweep.

The completed early-layer diagnostic is independently protocol-valid. Its
canonical audit is `early-layer-paired-v1/independent-validation.json`, SHA256
`a86be4c7551b1fc1720ddeea10394ebecf304bbfc063af542ba6560915acfc11`.
Across original and swapped contexts, native answers are correct on 506/512,
mapped answers on 493/512, and the first-20-native paired-cache hybrid on 482/512.
The hybrid rescues one mapped failure and regresses twelve mapped successes.
Original-context 8K recall is 59/64 for the hybrid, 60/64 for mapped and 64/64 for
native. Both the source-zero and early-native-only controls score 0/512. For the
64 changed-answer source-only swaps, the mixed cache follows the original answer
zero times, the swapped answer 57 times, and neither seven times. These results
do not support another layer-cut search or a partial-native serving implementation.
The diagnostic used full native prefills and establishes no serving-speed result.

The predecessor hardest-record-color candidate remains rejected at 75/79 gates;
its canonical audit SHA256 is
`47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da`.
Its sparse and swapped outputs did not improve over record-order. Earlier
attention-response matching, neighbor margin, rank expansion and precision changes
also failed to produce acceptance. The alignment diagnostic found no exact FP32
sparse-row collisions across 2,213,472 rows, while endpoint mismatch did not
separate most neighbor-color errors from successes. None of these observations
proves sufficient mapper capacity or rules out alignment/representation defects.
They make another loss or cache-substitution adjustment poorly supported now.

There is a positive, limited precedent for broader facts. The recorded v3-to-v4
change increased 64 to 128 unique bases at a fixed 512-update budget. Selector
accuracy rose from 455/512 to 483/512; sparse recall at 1K/2K/4K/8K rose from
60/58/58/59 to 61/61/61/62 out of 64. That older recipe differed from the current
one and still failed a counterfactual gate, so the gain is not a prediction for
this candidate. Importantly, V13's 512 training rows represent 128 bases at four
short lengths, not 512 independent fact sets. Subsequent long-context adaptations
still used those 128 bases, with only 32 assigned to each trained length.

The next hypothesis is that more independent name-color co-occurrences will
reduce reliance on incidental record associations and improve generalization.
The existing mapper consumes causal source features but applies its learned
affine and residual functions independently at each aligned token. Broader
supervision can change that mapping without adding a serving-time operation.
It cannot add a representation that the current architecture cannot express.
The synthetic task and repeatedly inspected development pool limit any conclusion.

Preserve the first 128 schedule entries exactly as objects, including their
update order, assigned lengths, prefixes, labels and metadata. Their schedule is
bound by SHA256
`6ff8a0d44ef26c7d5c3c03e7607948c5fee641d2bd1487bb02786af48baca4fb`.
Preserve their existing permutations and candidate sets; the original augmentation
file is bound by SHA256
`a9959ae7f7c1184fd45390baaff61b8157bfe27485369048671954cd0496dc9c`.
Do not recompute a different length assignment for these bases. The new combined
512-entry files necessarily have new hashes; audit the exact retained prefix
against the immutable predecessor, rather than claiming whole-file byte identity.

Generate exactly 384 new bases on the original host, using the frozen
`cross_family_scale_data.generate_splits` with seed `202610061`,
`train_count=384`, `dev_count=0`, `test_count=0`, `warmup_count=0`, and
`buckets=(128,)`. This invokes the existing eight-record generator, vocabulary,
prompt, counterfactual construction and predetermined identity/token-geometry
rejection rule. Candidate attempt `a` uses seed `202610061 + a`, beginning at
`a=1`; accept in that order, with the existing cap of 38,500 attempts. Do not call the full
campaign preparation path, which would generate development/test/final sets.
Do not use model outcomes, loss, selected development errors or similarity to
development examples to admit or rank a generated base.

Before generation, reserve both original and counterfactual factual identities
for every existing training, development, test and warmup base, all historical
exclusions, and the frozen final pool. Identity means the existing SHA256 of
JSON-serialized sorted eight `(name, color)` records; an order permutation is not
a new identity. Every new original and counterfactual identity must be distinct
from this union and from every previously accepted addition. The completed pool
must contain 512 unique bases and 1,024 distinct original/counterfactual factual
identities. Counting four arrangements as four independent facts is forbidden.

Use an original-host CPU identity projection from exactly the hash-bound
campaign-v10 `data/train.json`, `data/dev.json`, `data/test.json` and
`data/warmup.json`, collecting only their stored `original_identity` and
`wrong_identity` fields. These pools contribute 424 factual identities:
128 training, 16 development, 64 test and four warmup bases, each with original
and counterfactual identity. Union them with the 1,004 historical excluded
identities, recording the measured union size rather than assuming disjointness.
The historical list alone does not cover these current pools. Require the exact
file hashes from frozen data/adoption manifests and the existing preparation
proof before accepting the stored fields. The frozen preparation code derives
final cases solely from the test pool, and its independent proof binds final
identities as test-owned. Excluding the entire test identity set therefore covers
the final pool without opening `final.json`. Recheck that provenance claim from
the bound proof; do not assume an unrelated final pool is covered.

The projection receipt must truthfully record each filename, input hash and byte
count, including held-out development/test file bytes read solely for identity
extraction. Those JSON files contain private text even though only their stored
identity fields influence this exclusion. Report final-file bytes read, model
inference, outcome access, held-out-based ranking, training on held-out examples
and private payload transfer as absent. No prefix, suffix, answer, token array or
raw example identifier may appear in logs or transferable metadata. The generator
receives only the exclusion hashes; keep that registry on the original host and
transfer only its digest/count audit. Do not open or copy `final.json` or create a
final output directory. Missing coverage, invalid identity fields or an input
hash mismatch rejects CPU preparation; no text-based identity fallback or new
evaluation-data generation is authorized by this plan.

For the additions, sort bases by their generated `base_id`. Using one local
`random.Random(202610062)`, shuffle that list, then shuffle a length list containing
96 copies each of 1024, 2048, 4096 and 8192. Zip them. Shuffle the resulting pairs
with `random.Random(202610063)` and append them as updates 129 through 512. Use
the frozen `build_length_diagnostics` for each assigned length, exactly as in the
predecessor. Total coverage is 128 bases at each length; old assignments remain
32 per length. Once additions are generated and assigned, any long-context,
question, candidate or permutation geometry failure rejects preparation. Do not
replace a failing assigned base or resample its permutation. No global RNG state
is changed by preparation.

Use the unchanged record-order permutation contract, including the literal
`record-order-v1:202610052:{identity_sha}` seed material, first structurally valid
draw, 100,000-draw cap, no fixed positions or retained original directed
adjacencies, and preservation of every byte outside the eight FACT spans. Apply
the same permutation to original and counterfactual contexts. Independently audit
all four contexts for every base and all suffix/gold/negative/EOS production
packer boundaries. Reject inconsistent color token IDs, token collisions, empty
negative sets or changed retained data. The aggregate geometry is 512 updates,
2,048 contexts, 16,384 question forwards and 32,768 supervised answer/EOS tokens.
Negative candidate totals are measured, not extrapolated from the old corpus.

Start from a fresh load of the same V13 step-1024 checkpoint, SHA256
`3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5`, with a fresh
optimizer. Do not resume the selected hardest checkpoint or its optimizer. Keep
rank-64 residual `down`/`up` parameters as the only trainable tensors, frozen
affine/statistic tensors and language models, BF16 models, FP32 trainable mapper,
the frozen placement and production cache/alignment/rotation implementations.
Use AdamW with learning rate 3.75e-6, epsilon 1e-6, weight decay 0.001,
`foreach=False`, and clipping norm 1. Each update retains
`mean_context(CE + 0.05*MSE + 0.1*max_non_gold_color_hinge)` with margin 1,
eight questions per context and weight 0.25 per context. Capture and backpropagate
one context at a time, then clip once and step once. No attention-response loss,
new native path, mapper architecture, precision, alignment or loss-weight change.

Save checkpoints only at 0, 128, 256, 384 and 512. This preserves five selector
candidates while scaling the checkpoint cadence with the larger update budget.
Step 128 uses the predecessor's nominal data sequence, but prior training
nondeterminism means its tensors need not reproduce an older run bit for bit.
Do not turn that checkpoint into an unplanned restart or stopping-rule search.
For the independent largest-context smoke, choose the assigned-8K entry with the
largest maximum target-token count across its four contexts, breaking ties by
earliest update; record only the update and hashes. It must establish finite gradients,
residual updates, frozen-state equality and bounded memory; discard smoke state.

Preparation, independent audit, smoke, training and evaluation each require the
shared `h100-campaign.lock`, immutable reservations/terminal receipts and exact
source/policy/input hashes. GPU phases use only idle GPUs 0–3 under the established
74,000-MiB admission threshold; preserve unrelated jobs and all prior evidence.
Freeze a new policy and source manifest before running. Reuse the frozen objective
bytes and helpers where possible; changes to training/preparation code should
only implement the new data, schedule/counts and lineage. Keep private generated
cases, schedules, permutations and candidates on the original host. Transfer only
hashes, counts, audits and already permitted evaluation rows; training events use
one-way identity hashes. This plan alone is not a completed preparation proof.

Serving work is unchanged, so no new inference cost is designed in. Training
uses four times the current updates and context captures: approximately five
hours on the existing four-H100 placement, extrapolated from the roughly
73-minute 128-update run, plus CPU preparation, smoke and evaluation. This is an
estimate, not a measured completion or latency guarantee. Sequential captures
keep the intended peak memory comparable; retained private text/audit storage and
total compute grow. Capture no training tensors for export or persistent reuse.

Use the unchanged 512-question selector and its accuracy/NLL/earliest-step rule,
then the same 256 paired development cases, 3,840 rows, three timing repeats,
literal controls, exact dense/sparse parity and all 79 acceptance gates. Keep the
fresh-source/cold-metadata to first-answer-logit timing boundary and native
three-H100 versus transfer four-H100 placement explicit. All lengths are trained;
the eight fact sets per length yield dependent questions, not 64 independent
tasks. Earlier reference rows omit terminal EOS IDs, so retain the existing
decode-audit limitation instead of claiming stronger historical parity.

The practical hypothesis fails for this fixed candidate if any gate fails; do
not promote an accuracy gain that loses controls, parity or measured savings.
After independent complete validation, report rescues and regressions relative
to the hardest candidate, especially 8K and changed-answer wrong-source cases,
without selecting a new checkpoint from those paired outcomes. If outputs do not
improve, that is evidence against this particular expansion, not proof that more
data can never help. If they improve, the additional optimization, fact diversity
and changed checkpoint cadence remain inseparable causes. Final inference stays
forbidden until every development gate passes independent validation. No outcome
of this experiment authorizes a size, seed, layer or loss sweep.
