# Qwen2.5-72B development: next-iteration analysis

Scope: development evidence from `campaign-v2` only. The held-out final set has not been evaluated and must remain unused for tuning. This note proposes a contingency only if the unchanged-checkpoint `campaign-v3` run fails a quality or control gate; a latency-only failure calls for a runtime optimization, not retraining.

## Evidence

- Development selection improved from **394/512 (76.95%)** at step 0 to **442/512 (86.33%)** at step 128, then **442/512**, **451/512**, and **455/512 (88.87%)** at steps 256, 384, and 512. Step 512 is the frozen selected checkpoint. The last 128 updates added only 4 correct answers, while reaching 95% over these 512 selection rows would require at least 487 correct answers.
- The typical training answer loss was still falling at step 512: median CE decreased from **3.41e-4** over steps 257–384 to **5.11e-5** over steps 385–512 and **8.14e-6** over the final 64 updates. Median total loss decreased only slightly, from **0.00571** to **0.00512** over the same two 128-step windows. Rare CE/gradient spikes make the mean noisy: 16/128 late updates still had CE above 0.01, including a step-507 gradient norm of 231.5 before clipping.
- Cache reconstruction did **not** show a matching late improvement. Median normalized MSE was **0.0921** over steps 257–384 and **0.0963** over steps 385–512 (0.0939 over the final 64). Development first-token NLL was also non-monotonic: **0.581, 1.256, 0.664, 1.165** at steps 128, 256, 384, and 512. Thus the near-zero median training CE does not establish converged development behavior.
- Errors are strongly associated with question/record enumeration position. At step 512, positions q0 and q1 were **64/64** each; q2–q7 were respectively **57, 59, 60, 53, 47, and 51 correct out of 64**. The weakest positions were q6 (73.4%), q7 (79.7%), and q5 (82.8%).
- The same failures recur across lengths. Eleven base/question pairs were wrong at all four evaluated lengths and three more were wrong at three of four lengths, accounting for **53/57 errors**. Accuracy by length was nearly flat: **113/128, 113/128, 114/128, 115/128** at 128, 256, 512, and 1,024 tokens. This argues against context length as the main cause within the trained range.
- Errors also concentrate in a few development fact sets: bases 0009, 0003, 0012, and 0013 account for **35/57 errors**. Five of sixteen bases have zero errors. Fact identity and record position are confounded because each fact remains at the same enumerated position across its four length variants, so this evidence cannot attribute the failures exclusively to either one.
- There is no EOS/termination signal. Every row at every selected checkpoint terminated, and all 512 step-512 rows emitted exactly one generated token.

## Interpretation

**Supported by the evidence:** ordinary continuation of the same 64-base stream has diminishing development returns. The model sees 256 distinct training cases (64 bases at four lengths) and 512 updates, so every case is revisited. Training CE is already near zero for most updates, yet development accuracy remains 88.9% and errors are stable across lengths.

**Hypothesis:** the mapper is fitting the limited training identities/context layouts more readily than it is learning a position-robust cache translation. Later records may be harder because small key/value translation errors compound with position, but the present evidence does not isolate positional geometry from particular fact identities. The MSE plateau also suggests that extra updates with the same captures may not repair the remaining cache mismatch.

Additional same-data updates could still help the rare high-CE cases, but they are less likely than broader training coverage to supply the roughly 32 additional correct selection answers needed to reach 95%. A longer run would also require a new immutable protocol: the current driver fixes 512 updates, and checkpoints contain no optimizer state, so it cannot truthfully resume step 512 in place.

## Minimal next development-only experiment

Run one new immutable training campaign with **128 training bases instead of 64**, retaining the original 64 and adding 64 deterministic, identity-disjoint bases. Keep the four training lengths, mapper architecture, ridge initialization, loss weights, optimizer, learning rate, 512 updates, checkpoint schedule, frozen development cases, six control gates, 95% per-length sparse-quality threshold, 5 percentage-point native gap, and positive paired 8K savings threshold unchanged.

This produces 512 distinct training cases (128 bases × four lengths), so the 512-update budget gives one shuffled pass rather than two passes over 256 captures. It isolates broader fact/layout coverage at the same update count and avoids confounding the result with additional optimization time. New training identities must be checked against all frozen train/development/final original and counterfactual identities; final examples and outcomes remain unread.

Select among the same development checkpoints using the existing rule. In addition to the fixed acceptance gates, report accuracy by q0–q7 and recurrence of each base/question error across lengths. The experiment is useful only if `campaign-v3` fails a quality/control gate. If `campaign-v3` fails only paired 8K savings, preserve step 512 and optimize the runtime path instead.

Stop after this single development comparison. Advance to final only if the predeclared development quality, all six controls, and paired 8K latency gates pass; otherwise record the rejection and design a separate experiment from development evidence.
