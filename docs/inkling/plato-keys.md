# Can a rotation improve Inkling’s key cache?

The compact Mini → Small service translates 32 virtual positions at eight global visits. This experiment changes keys only. Values, retrieval, document and question tokenization, and answer generation stay fixed for paired comparisons.

## Training and selection

Use aligned Mini and native Small cached keys at global visits 6, 12, …, 48 (one-based). Fit one centered 1,024-dimensional orthogonal Procrustes transform per visit on the nearest compatible Mini visit. Use the SVD of the centered donor–receiver cross-product and match the target’s centered RMS scale. Fit an ordinary centered ridge to the identical donor rows. Both receive 18 documents. The existing serving ridge and richer lexical ridge are additional controls. Check whether rescaling the richer or deployed mapper alone is enough. The prior checkpoints fitted 24 documents, including the six used for scale calibration. The six separate evaluation documents were excluded from all these fits.

Choose one mapping family for all eight visits on equal-document, equal-visit calibration attention KL; use native-value readout error to break ties. Fit any attention-based scalar on calibration queries only. Keep all scores, including losses to simpler controls. These calibration documents overlap the older checkpoints’ fits, so the final comparison uses different documents. Existing experiments have used those six evaluation documents for reporting. A fresh QA panel is necessary for confirmation.

## Validation

1. Measure key squared error normalized by native key energy, cosine similarity, and key RMS. Record per-visit and per-document results.
2. Replay native Small queries against exactly the same sampled causal keys, relative-position biases, attention sink and native values. Measure attention KL, top-token agreement, probability assigned to the native top token, and relative attention-output error. Grouping token probabilities into 32 bins is only a coarse diagnostic.
3. Advance a Plato-inspired candidate if it beats the deployed mapper on both held-out KL and native-value readout error. For scale changes also compare to the same unscaled predictor; for the rotation compare to same-input ridge. Reject a change with no incremental functional improvement. No substitution of the best test-set scorer after opening the test metrics.
4. For a qualifying candidate, replay the 32 genuine development transfers at the existing budget. Compare key-only changes against the exact archived mapper, passages alone, and native Small. Preserve all answers with paired correctness flags. Recheck end-to-end time to first token on identical inputs. A gain on the existing development questions needs independent, newly drawn questions (at most 100) before claiming better answer retention. Previously opened confirmation questions can be regression checks only.

[Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) studies subject-token hidden states in factual recall. The experiment here tests projected attention keys and actual Small attention behavior.

## Global key results

The calibrated serving ridge won on calibration attention KL. The chosen scales in layer order were 1.00, 1.05, 1.05, 1.05, 1.05, 1.10, 1.10 and 1.10. On the six test documents, both attention KL and relative readout MSE improved on five documents and worsened on the web document. Top-token agreement barely changed (52.51% to 52.57%).

| Mapping | Held-out attention KL | Held-out native-value readout error |
|---|---:|---:|
| Deployed ridge | 0.47618 | 0.16400 |
| Calibrated deployed ridge | 0.47382 | 0.16017 |
| Ridge, Mini keys only | 0.56896 | 0.21422 |
| Scaled rotation, same Mini keys | 0.73781 | 0.27063 |

The rotation lost to its same-input control. The modest benefit of scaling is consistent with a change in attention concentration. Scores average equally across the six documents and eight global visits, using one sampled query head per KV head. See [all seven candidates and metrics](plato-query-results.csv). Serving replay scales the archived BF16 keys and rounds again; the offline diagnostic applies the scale just before BF16 rounding. This is a small numerical difference between the two paths.

The checkpoints, per-document measurements and query probes’ evaluation reports for this run are archived under `r2:onetriangle-research/inkling-2/mini-to-small/day2-20261208/plato-keys-20261208/`.

## Paired 32-question development replay

All 32 genuine transfer items used the original passages and output budgets. Average task scores were 75.74% for calibrated keys, 69.87% for original keys, 73.66% for passages alone, 73.51% for native Small and 68.60% for native Mini. Both translated arms preserved 20/22 native Small full-credit answers. Four item scores improved, two declined and 26 tied. Five changes came from a single LoCoMo conversation; LongBench v2 contributed the sixth. No score changed on QuALITY or RULER. All 32 outputs were scored with the original scorer and checked against physical receiver-load receipts. The full paired answers and flags are in `results/plato-scored.json` under the run’s R2 prefix.

## End-to-end time to first token

On three distinct cold RULER prompts per window, 128K native Small averaged 4.803 s versus 3.025 s with scaled transfer (1.59×). At 256K, native Small averaged 11.991 s versus 3.423 s (3.50×). Both include the first request and use the original prompt IDs and frozen selector. The previous unscaled measurements were 3.021 s and 3.235 s respectively, in a different run. These small samples support a speedup over native Small; they do not resolve a small speed difference between mapper variants.

## Prospective confirmation

We froze the eight scale values before generating any answers on the prospective 16. All five arms ran on identical questions (four per task), with greedy decoding and the original per-question output budget. The scale-strength evaluation reused no questions from development. Four LoCoMo questions reuse historical conversation sources. This pilot estimates performance on forced transfers only.

| Path | Mean score | Native Small full-credit answers retained |
|---|---:|---:|
| Native Small | 73.31% | 11/11 |
| Original mapped keys | 73.14% | 9/11 |
| Scaled mapped keys | 72.32% | 10/11 |
| Same passages, no translated slots | 86.61% | 11/11 |
| Native Mini | 76.79% | — |

Scaling recovered a native-correct LongBench v2 item and lost a different baseline-only LongBench v2 win. Two LoCoMo items lost partial credit. The average change versus the deployed mapper was −0.82 points. The prospective run did not replicate the development gain, and passages alone had the highest observed score. Keep the deployed mapper as the reference; treat query-calibrated key scaling as an ablation. The 16 questions provide limited precision and must be treated as already opened in future experiments.
