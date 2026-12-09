# Inkling 2 Mini → Small in three figures

The [1,100-question forced-transfer evaluation](../chart100.md) reports native Mini, native Small, translated memory and the passages-only control on all eleven reference benchmarks. Its [benchmark plot](chart100-quality.png) and [context-length plot](chart100-quality-by-context.png) use 100 questions per benchmark. The earlier 64-question routed evaluation appears below.

## Quality on the 64 held-out questions

The confirmation panel is an internal sample drawn from eight public benchmarks. It contains eight questions each from ARC-Challenge, BigCodeBench, MATH-500, ZebraLogic, LoCoMo, LongBench v2, QuALITY and RULER. The team chose the questions before seeing outputs, screened for overlap with adapter training and selection, and froze the transfer policy on a separate development panel. There are 57 distinct document IDs. All eight LoCoMo questions share one held-out conversation. Confirmation prompts ranged from 55 to 28,513 input tokens.

![Mean task scores for native Mini, the routed system and native Small on eight benchmarks](quality-by-benchmark.png)

Mini averaged **76.30%**, the routed system **76.04%**, and native Small **77.60%**. Transfer ran on two LongBench v2 questions, four QuALITY questions and all eight RULER questions. The other 50 used native Small. The single lost native win was on QuALITY. One question accounts for the entire **1.56 percentage-point** overall gap. Eight items per task gives limited precision. [Plotted scores and route counts](quality-by-benchmark.csv) · [Panel sampling code](../../../scripts/inkling_fresh_panels.py)

## Time to first token by context length

![Measured service and native Small time to first token by original context length](latency-by-context.png)

The raw-input sweep measures scaling for an earlier bounded service. The separate long-prompt comparison uses the repeated-phrase selector from the confirmation experiment. An end-to-end first-token clock includes work to select evidence, construct or move cache state, and run Small. [Timing data](latency-by-context.csv)

## Quality by context length

![Native Mini, genuine transfer and native Small quality grouped by original input length](quality-by-context.png)

These panels show actual transfer on development and long-context diagnostics. Different selectors and output budgets are labeled separately. Each point’s sample count matters, particularly at the longest lengths. [Plotted observations and counts](quality-by-context.csv) · [Experiment results and controls](../../INKLING_RETENTION.md)
