# Benchmark quality versus latency

Compiled from existing local experiment artifacts on 2026-10-06. No models or benchmarks were rerun.

The figure includes three public-benchmark experiments with answer-quality metrics and latency recorded on the same benchmark questions. It includes negative results. The seven plotted points use **median first-token latency across questions**, consistently across panels. Earlier conversational summaries used mean latency for the Llama LongBench run; those mean values are retained separately in the data file but are not plotted.

## Included experiments

- **HELMET / InfiniteBench LongQA:** 229 questions, approximately 54.8–61.2K document tokens. Official 10-token greedy audit: native Llama 3.3 70B NF4 105/229 (45.85%), selected-context system 137/229 (59.83%). Median recorded TTFT: 55.464 versus 19.636 seconds. Uses the official greedy score, not the auxiliary constrained-choice 106/229 versus 141/229 scores.
- **LongBench v2 clean2 holdout:** 60 questions, approximately 9.9–130.6K document tokens; constrained A–D choice scoring. Native 70B NF4 17/60 (28.33%), selected context 20/60 (33.33%). Median recorded TTFT: 168.954 versus 52.439 seconds. This is a selected holdout, not the full LongBench dataset; the five-point observed difference is a point estimate.
- **QASPER:** 32 questions, 1,198–9,040 document-prefix tokens. Native Qwen3-8B: 42.01 Answer F1 at 0.177 seconds; native Qwen3-32B: 42.57 at 0.577 seconds; V4 mapped 8B→32B: 23.57 at 0.262 seconds. All arms have zero truncated answers. Shared-host/GPU timing is descriptive. The experiment failed its native-headroom gate, and the mapped arm lost quality; these negative outcomes remain in the plot.

For the first two panels, the 8B source selects original text and the 70B target computes native KV on that selected text. The method also blends source-choice logits for QA. No learned KV mapper is used. The QASPER mapped arm actually uses learned KV transfer.

## Timing scope

Llama candidate timings include full source prefill, source query scoring, selection, target prefill on selected text, and target query/answer-logit work. QASPER mapped timing includes fresh source prefill, transfer, and receiver first-token work. Model loading, transport, and process scheduling are excluded. The sequential source/target Llama artifacts record phase compute times; these are not production service latency measurements including model swapping. Choice tasks measure time to answer logits.

The x scales differ by panel, and quality metrics differ between answer accuracy and token F1. Compare methods within each panel rather than ranking points across different models, datasets, or inference configurations. Arrows connect discrete tested methods; they do not represent measured continuous tradeoff curves.

## Exclusions and correction to the earlier summary

- **RULER “clean256”:** the raw paired artifact contains **14/80 candidate (17.5%) and 6/80 native (7.5%) output-limit stops**. Its saved manifest records these counts but marks `truncation_passed` true; acceptance checks the declared boolean and containment protocol rather than enforcing a numeric zero-truncation threshold. It can support a explicitly capped retrieval result, but it is not an uncensored result. The earlier description of this run as clean was too strong; it is excluded from this main figure.
- **Older Minitron and Qwen4B LongBench pilots:** valid quality rows exist, but no per-question matched TTFT was recorded. The separate fixed-length timing microbenchmarks cannot be combined with those quality scores. Minitron source+NN/native: 16.7%/25.0%; Qwen4B mapped/native/direct: 35.0%/33.3%/38.3%.
- **Older RULER mapping campaigns:** reported generation-truncation validity failures, so excluded.
- **DeepSeek LongBench BM25 API baseline:** paired rows exist, but four full-context and two BM25 answers are unparseable four-token completions, and cache-hit metadata is missing. It is excluded from this conservative main figure; its 51.7%/51.7% scored accuracies include those outputs as wrong.
- **MuSiQue:** no mapped arm was run after the native-headroom gate failed; native/no-context placement and timing also differ. No transfer tradeoff is inferred.
- **Custom box-color recall, planning estimates, and unmatched timing sweeps:** outside the public-benchmark comparison.

## Artifacts and reproducibility

- `benchmark-quality-vs-latency.png`, `.pdf`, `.svg`: identical figures in preview, vector print, and editable-vector formats.
- `plot-data.json`: exact values, source artifact paths, and SHA-256 hashes.
- `plot-data.csv`: seven plotted observations, with both median and available mean TTFT stored explicitly.
- `plot_benchmarks.py`: extraction, paired-case checks, numeric reconciliation, and plotting.

Run `MPLCONFIGDIR=/private/tmp/kv-benchmark-mpl python3 results/benchmark-quality-latency-20261006/plot_benchmarks.py` from the repository root.

Primary sources:

- `results/llama-8b-to-70b-kv-transfer/remote/helmet-longqa-full229-target.json`
- `results/llama-8b-to-70b-kv-transfer/remote/helmet-longqa-full229-report.json`
- `results/llama-8b-to-70b-kv-transfer/remote/sparse-exact-longbench-v2-holdout-clean2-131k-final.json`
- `results/onetriangle-qwen-generalization-20261004/qasper-report.json`
- `results/onetriangle-qwen-generalization-20261004/QASPER-RESULTS.md`

Exclusion evidence:

- `results/llama-8b-to-70b-kv-transfer/remote/sparse-exact-ruler-full80-b1536-halo8-clean256.json`
- `results/llama-8b-to-70b-kv-transfer/final/manifest-v2.json`
- `results/llama-8b-to-70b-kv-transfer/final/acceptance-v2.json`
- `results/minitron-llama-blog-20260819T000500Z/longbench/final/results.jsonl`
- `results/kv-transfer/qwen3-4b-sibling-controls-20260819T000200Z/longbench-v2-final-results.jsonl`
- `results/deepseek-v4-ssm-prefill-20260904/raw/longbench-v2-60-bm25-20260905.json`
