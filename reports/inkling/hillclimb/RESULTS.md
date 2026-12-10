# Inkling Mini → Small transfer results

The December 10 session pursued a 3× reduction in end-to-end time to the first Small token at 65,536 input tokens, with benchmark quality within two points of native Small. The two-point tolerance was the working definition of near-native. No measured recipe met both thresholds. All accelerated routes used fixed, deterministic token positions.

## Official benchmarks

The 17-layer Small-assisted route produced 1,300 verified answer triples. The mean across the 13 complete benchmarks is **74.3 for Mini, 60.9 for transfer and 81.0 for Small**. Each task has equal weight. Scores are points on that task's original metric. The 11 historical datasets are regression samples. MATH-500 and DevEval used separately drawn questions.

| Benchmark, 100 questions each | Mini | 17-layer transfer | Small |
| --- | ---: | ---: | ---: |
| ARC-Challenge | 97.0 | 94.0 | 99.0 |
| HellaSwag | 80.0 | 80.0 | 83.0 |
| PIQA | 82.0 | 92.0 | 91.0 |
| ZebraLogic | 79.0 | 61.0 | 87.0 |
| QuALITY | 86.0 | 55.0 | 82.0 |
| ContractNLI | 67.0 | 69.0 | 74.0 |
| BAMBOO PaperQA | 87.0 | 85.0 | 87.0 |
| LongBench v2 | 51.0 | 25.0 | 48.0 |
| RULER | 84.0 | 71.9 | 95.0 |
| MRCR | 78.3 | 5.5 | 90.2 |
| LoCoMo | 46.2 | 20.0 | 60.4 |
| MATH-500 | 95.0 | 78.0 | 95.0 |
| DevEval | 33.0 | 55.0 | 61.0 |

On DevEval, transfer solved 26 of the 29 questions that Small solved and Mini missed. On MRCR, when the fixed tail lacked a unique eight-word sequence from the requested turn, transfer reproduced at least half of the answer on 0/63 questions, versus 62/63 for Small. [Official three-arm results and intervals](../../../docs/inkling/figures/official-hillclimb-current.html) · [All questions, answers and flags](../../../../inkling-results/2026-12-10/hillclimb-official/candidates/aux17-mixed-tail1024/answers.html)

## First-token speed versus tuned native Small

Each cell is the matched speedup followed by the number of timed prompts. A dash means the matched comparison is unavailable. Models were resident. Timing used separate cold document requests and included the first Small token.

| Cache construction | 64K | 128K | 256K | 512K | 1,048,575 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17-layer Small-assisted | 0.84× (3) | 1.12× (3) | — | — | — |
| Distilled vocabulary features | 3.89× (3) | 4.80× (3) | 5.75× (1) | 7.50× (1) | 10.33× (1) |
| Genuine Mini V-only | 1.32× (3) | 1.80× (3) | 2.00× (1) | 3.74× (1) | 5.45× (1) |

Genuine Mini read all original prefix positions. Small read a fixed opening, eight tokens from each older block of 64, and a fixed 1,024-token document tail. This V-only recipe scored **57/100 on QuALITY**, versus 86 for Mini and 82 for Small. Its median output was 779 tokens, versus 327.5 for Small. At 524,288 tokens transfer took 9.575 seconds versus 35.791 seconds for native Small. At 1,048,575 input tokens it took 21.489 seconds versus 117.055 seconds. Each of these two lengths was timed once. The long runs reused the exact native input embedding table and still computed contextual Mini K/V for every older token. Long-context quality at those lengths is unmeasured. The faster vocabulary student skipped the live Mini transformer and scored **3/12 on development**, versus 10/12 for native Small. Quality was measured on the original benchmark prompts. [Matched speed and quality](../../../docs/inkling/figures/quality-speed-frontier.html) · [Timing, warmups and first-use trials through maximum context](../../../docs/inkling/figures/compact-long-speed.html)

## What changed when we trained the keys and values

Both models repeat five local attention layers and one global attention layer eight times. Only the global cache retains the whole prefix. In three retrieval diagnostics, substituting exact Small keys alone or exact Small values alone recovered zero native answers. Substituting both in all eight global layers recovered all three token for token. This teacher-assisted check isolates a failure in the global K/V pair. It uses native Small computation and is a diagnostic.

On 32 calibration documents, aligning keys per global Small KV head lowered attention KL from 0.829 to 0.702. Holding those keys fixed and refitting values reduced readout error from 0.1725 to 0.1648 on all 32 documents. Mixing in compact Small K/V only at fixed anchor positions lowered it to 0.1523. These are readout measurements under native queries. The table below uses actual Small generations on the same four QuALITY, four RULER and four LongBench v2 development questions with 2,048-token budgets. RULER permits partial credit.

| Cache construction | Question points | Mean output tokens | Hit budget |
| --- | ---: | ---: | ---: |
| Original fixed quarter blocks | 5.5/12 | 532 | 2 |
| Same blocks, new Mini K/V in the gaps | 4.5/12 | 747 | 3 |
| Mini, aligned keys and previous values | 4/12 | 833 | 2 |
| Same aligned keys with refitted values | 3/12 | 930 | 3 |
| Fixed 8/64 Small anchors with fitted K/V gains | 3/12 | 1171 | 6 |
| Compact Mini with refitted V | 3/12 | 1177 | 6 |

The aligned-key value refit lost one development answer. Changing the gap K/V between identical quarter blocks also lost one. The learned fixed-anchor gains reached 3/12 on development, the same total as the original-position Mini map with refitted values. They gained one QuALITY answer and lost one LongBench v2 answer. Refitting the compact values under a uniform loss left all 12 scores identical to the compact parent. Both hosts finished before 17:44 UTC. Two separate block-gap variants were staged but had insufficient time to start before the cutoff. Each comparison held token access and generation budgets fixed. [All development variants and paired answers](../../../docs/inkling/figures/fixed-grid-development.html) · [Training details](../../../docs/inkling/OVERNIGHT_HILLCLIMB.md) · [HTML report](index.html)
