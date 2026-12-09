# Inkling Mini → Small on the reference benchmarks

## Results on 1,100 questions

Forced transfer averaged **70.5%**, compared with **76.1%** for native Mini, **81.5%** for native Small and **72.4%** for Small reading the retained passages alone. Each of the eleven benchmarks contributes equally. On the 853 questions where native Small earned full credit, transfer kept full credit on **711 (83.4%)**. These figures measure the original trained mapper and selector together.

| Benchmark, 100 questions each | Native Mini | Mini → Small | Native Small | Passages only |
|---|---:|---:|---:|---:|
| ARC-Challenge | 97.0% | 81.0% | 99.0% | 86.0% |
| HellaSwag | 80.0% | 82.0% | 83.0% | 82.0% |
| PIQA | 82.0% | 88.0% | 91.0% | 86.0% |
| ZebraLogic | 79.0% | 82.0% | 87.0% | 85.0% |
| QuALITY | 86.0% | 84.0% | 82.0% | 86.0% |
| ContractNLI | 67.0% | 67.0% | 74.0% | 73.0% |
| BAMBOO PaperQA | 87.0% | 85.0% | 87.0% | 85.0% |
| LongBench v2 | 51.0% | 42.0% | 48.0% | 44.0% |
| RULER | 84.0% | 90.5% | 95.0% | 92.3% |
| MRCR | 78.3% | 19.0% | 90.2% | 20.8% |
| LoCoMo | 46.2% | 55.1% | 60.4% | 56.2% |

**MRCR drove 6.5 points of the 11.0-point overall gap.** On this conversation-recall task, transfer hit the 2,048-token limit on 79 questions and returned an empty final answer on 78. Native Small hit the limit on 10 and returned six empty finals. The passages-only control also returned 74 empty finals. The design measures the combined effect of selecting passages, compressing memory and generating under a fixed budget. It cannot attribute this gap to key prediction alone. Across the other ten benchmarks, transfer averaged 5.0 points below native Small.

**The measured gain from adding mapped memory was narrow.** Transfer beat the passages-only control on PIQA by two points, tied it on HellaSwag and BAMBOO, and scored lower on the other eight benchmarks. Every comparison uses the same selected questions and graded answers. Reported scores use each task's metric, including partial credit on RULER, MRCR and LoCoMo.

[Quality by benchmark](figures/chart100-quality.png) · [Scores and paired 95% intervals](figures/chart100-quality.csv) · [Quality by context length](figures/chart100-quality-by-context.png) · [Length buckets, sample sizes and intervals](figures/chart100-quality-by-context.csv)

The benchmark bars show native Mini, forced Mini → Small transfer and native Small from left to right. Gray lines mark the expected score from a uniform random choice, averaged over each question’s answer options. The context-length figure includes the five tasks from the reference length graph. It uses the original context piece in receiver tokens and the median observed length per bucket. BAMBOO’s aggregate interval in the benchmark CSV resamples source documents within each of its two length splits at the fixed 84/16 mix. GPU timings for the earlier context sweep are available separately in the [latency results](figures/README.md#time-to-first-token-by-context-length).

## Evaluation protocol

This evaluation tests the original trained key/value mapper on every selected question. Native Mini, native Small, and Small reading the same retained passages without translated memory are the paired controls. Every arm receives the same original benchmark question. A correct native fallback never counts as a transfer.

**Panel.** The union of the supplied accuracy and context-length figures contains eleven benchmarks. The frozen manifests select 100 questions per benchmark without replacement. The canonical BAMBOO PaperQA 16K split supplies 84; a separately scored sample of 16 distinct PaperQA 4K questions from the same release brings the total to 100. LongBench v2 uses all 77 eligible unused questions up to 32,768 input tokens plus 23 in the next length band through 65,536. Other quality panels use a 32,768-token input ceiling. Eligibility uses complete rendered inputs. The token cap and selection policy make this a bounded quality test rather than a reproduction of the reference charts’ sample populations. Repeated questions are excluded using available prior panel manifests. Questions can share a source document or conversation, including historical LoCoMo conversations.

**Scoring.** HellaSwag and PIQA choose the continuation with the smallest mean token negative log-likelihood. ContractNLI and BAMBOO compare probabilities of the answer letters. The remaining tasks use the repository's generated-answer definitions, prompt templates, output budgets and graders. The Q/A exports contain the chosen option and scores for likelihood tasks, and the actual model output for generated tasks. Rows flag cases where the mapper lost or recovered credit against each control.

**Transfer path.** The large model’s opening tokens stay native. On source contexts of at least 1,024 tokens, the repeated-phrase selector chooses donor input and native passages, and the mapper supplies compact global K/V slots. For shorter contexts the original compact policy maps the leading quarter and replays the remainder; the slot count adapts to length, up to 32. On raw, non-chat prompts, the first real token supplies the native opening. The archived mapper uses the original ridge weights without the later experimental key scaling. Physical hashes and all eight Small receiver-rank receipts verify that the translated state was loaded and the remaining suffix processed.

**Outputs.** Each task has a frozen input plan, a per-question answer file, a file of flagged examples and a scored summary with a paired document-cluster bootstrap interval. BAMBOO retains both source-split summaries. The repo commits scripts and aggregate results; Cloudflare R2 holds per-question answers and verification records.
