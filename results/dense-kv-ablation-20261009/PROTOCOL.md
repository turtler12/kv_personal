# K/V attribution in the frozen Qwen ladder pilot

This experiment answers whether translated keys or translated values cause more
downstream accuracy loss in each of the ten already-trained adjacent ladder
directions. It does not train or select new adapters.

Each direction uses the original 128 held-out questions (32 each from ARC
Challenge, MMLU Redux, MedQA, and OpenBookQA), the same receiver checkpoint and
canonical chat wire, and the same teacher-forced summed-log-probability choice
scorer. The adapter checkpoints have 256 Phase I and 32 Phase II updates. This
diagnostic does not cover the separate full-budget replication checkpoints or
the zero-shot Base/Instruct endpoint substitutions.

The four conditions are native K/native V, translated K/translated V,
translated K/native V, and native K/translated V. Components are selected in
unrotated content space and then receive the target model's actual RoPE.
Source and receiver token IDs must match exactly. Native receiver components
are diagnostic oracles requiring receiver prefill, not a deployable acceleration.

Cache files are checked against the frozen pilot's SHA-256 ledgers. Adapter
exports are checked against completion receipts and original evaluation
provenance. Both native and fully translated conditions are replayed and
compared with the original per-question predictions and candidate log scores.

The main comparison is `accuracy(K translated, V native) - accuracy(K native,
V translated)`. Positive values indicate more harm from value translation;
negative values indicate more harm from key translation. The same difference
also compares the accuracy gains from replacing translated V versus replacing
translated K with its native counterpart. The joint translated condition can
exhibit interactions, so the experiment does not assume additive error effects.

Confidence intervals use 10,000 paired bootstrap draws of questions, stratified
by task. The aggregate first averages the ten directions for each question,
then resamples question IDs together across directions. The 1,280 direction–
question observations are not treated as independent samples. These intervals
describe question uncertainty for fixed adapters, not uncertainty across
training seeds or unseen model pairs. Per-direction intervals are unadjusted
for multiple comparisons.

Conditional answer-choice KL and gold-choice NLL are also retained. These
normalize the four candidate continuation scores; they are not full-vocabulary
language-model KL or perplexity.

Execution uses the existing GPU 3 lease. The owned original campaign is stopped
at a resumable evaluation boundary. The launcher resumes that immutable
campaign automatically on diagnostic success or failure. Attempts v001 and
v002 stopped during startup (path type and multi-arm reference-reader errors);
both resumed the original campaign. The corrected frozen source is v003, with
the full four-condition loop covered by a CPU integration test.
