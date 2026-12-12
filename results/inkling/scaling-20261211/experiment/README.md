# Do scalar gains improve the Inkling Mini → Small cache?

**Keep the original ridge at unit scale for this fixed-tail recipe.** Scaling the keys, values, or both changed generated text but left every question’s score unchanged. Six previously examined questions are enough to see the output differences. A quality claim across any of these benchmarks would require more independent questions.

## Generated answers

| Decoder and cache | Mean task score | Native Small full-credit answers retained |
| --- | ---: | ---: |
| Native Mini, archived | 0.778 | 4/5 |
| Native Small, freshly generated | 0.944 | 5/5 |
| Small with original unscaled Mini → Small ridge | 0.500 | 3/5 |
| Small with scaled keys | 0.500 | 3/5 |
| Small with scaled values | 0.500 | 3/5 |
| Small with scaled keys and values | 0.500 | 3/5 |
| Small with keys and values scaled to minimize coordinate error | 0.500 | 3/5 |

The six prompts came from ARC, LoCoMo, LongBench v2, QuALITY, RULER and ZebraLogic, one per task. Every transfer earned full credit on ARC, QuALITY and ZebraLogic and zero on the other three. The scorer gives partial credit on LoCoMo. On the LongBench v2 item, native Small returned D. Unscaled transfer returned A after 2,046 generated tokens. Scaling keys alone or values alone returned A in seven. Across all six questions, mean generated tokens were 1,011 unscaled, 663 with scaled keys, 619 with scaled values, 791 with both and 422 with coordinate-fitted gains. Length counts include all generated token IDs.

The experiment used eight H100s, the original ridge, a native 12-token opening and a deterministic document tail capped at 1,024 tokens and half the document. The decoder received the same question, input token IDs and generation budget for every variant. Only the mapped global cache rows between the opening and tail were scaled. The first three scaling variants used previously frozen gains from attention calibration, one per global visit for keys and one per visit and KV head for values. The last variant used new least-squares gains fitted to paired vectors from six separate 32K-token documents. The native Mini comparison uses a previously saved answer with matching inputs and budget. This run measured answer outcomes and lengths. It did not benchmark time to first token.

[All paired outputs, references and flags](qa/paired-answers.jsonl) · [Scorer results and model provenance](qa/summary.json)

## Attention and vector measurements

With both K and V supplied by the ridge, baseline attention-output error was 0.31320. Frozen attention gains produced 0.31291 for K alone, 0.31348 for V alone and 0.31517 for both. Paired intervals over six documents include zero for each change. All eight global visits were replayed using native Small queries, sampled causal cache positions, relative biases and the attention sink. The metric pools squared output error and native output energy within each document and visit. [Replay and controls](replay/README.md)

Fitting a scalar per head directly to coordinates on five documents and holding out the sixth reduced vector error from 0.28767 to 0.28493 for keys and from 0.49985 to 0.48615 for values. Applying both cross-fitted gains raised pooled attention-output error from 0.31320 to 0.33377. A scalar can make coordinates closer while changing how Small weights or mixes them. [Coordinate fit](vectors/summary.json) · [Attention replay using those gains](replay/coordinate-gains/README.md)

The newer compact-grid mapper preserves Small’s compact keys and corrects the values. On 12 documents held out from a new eight-document scalar fit, its output error was 0.20857 at baseline, 0.21179 scaling keys, 0.20958 scaling values and 0.21331 scaling both. Those documents had previously been used in selecting the parent mapper. These measurements cover attention replay. The generated answers above belong to the original ridge. [Compact-grid experiment](current-grid/README.md)
