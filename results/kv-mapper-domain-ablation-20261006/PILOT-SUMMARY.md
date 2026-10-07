# KV mapper domain-ablation pilot

Development-only descriptive diagnostics. Lower teacher KL and mapped NLL are better within this fixed protocol.

## Run status

| Arm | Host | State | Logged updates | Last train step | Best dev step | Final observed step |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| G | experiments | complete | 192 | 192 | 144 | 192 |
| D | — | missing | 0 | — | — | — |
| C | lily | complete | 192 | 192 | 144 | 192 |
| M | — | missing | 0 | — | — | — |

## Development continuation metrics by domain and step

| Arm | Step | Checkpoint | Eval domain | Records | Teacher KL | Mapped NLL | Native NLL | NLL gap |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G | 0 | untrained | C | 12 | 1.10412 | 2.32242 | 1.43111 | 0.89131 |
| G | 0 | untrained | D | 12 | 1.63371 | 2.98294 | 1.51611 | 1.46683 |
| G | 0 | untrained | G | 12 | 1.05076 | 3.12584 | 2.24236 | 0.88347 |
| G | 48 | intermediate | C | 12 | 1.06562 | 2.28176 | 1.43111 | 0.85064 |
| G | 48 | intermediate | D | 12 | 1.31647 | 2.63268 | 1.51611 | 1.11656 |
| G | 48 | intermediate | G | 12 | 1.23782 | 3.29364 | 2.24236 | 1.05128 |
| G | 96 | intermediate | C | 12 | 1.03510 | 2.23218 | 1.43111 | 0.80106 |
| G | 96 | intermediate | D | 12 | 1.25369 | 2.56143 | 1.51611 | 1.04531 |
| G | 96 | intermediate | G | 12 | 0.87733 | 2.93393 | 2.24236 | 0.69157 |
| G | 144 | selected_best | C | 12 | 1.02395 | 2.21495 | 1.43111 | 0.78384 |
| G | 144 | selected_best | D | 12 | 1.24337 | 2.54876 | 1.51611 | 1.03265 |
| G | 144 | selected_best | G | 12 | 0.85041 | 2.90662 | 2.24236 | 0.66426 |
| G | 192 | final | C | 12 | 1.05368 | 2.22862 | 1.43111 | 0.79751 |
| G | 192 | final | D | 12 | 1.27474 | 2.56644 | 1.51611 | 1.05032 |
| G | 192 | final | G | 12 | 0.85031 | 2.90771 | 2.24236 | 0.66534 |
| C | 0 | untrained | C | 12 | 1.10412 | 2.32242 | 1.43111 | 0.89131 |
| C | 0 | untrained | D | 12 | 1.63371 | 2.98294 | 1.51611 | 1.46683 |
| C | 0 | untrained | G | 12 | 1.05076 | 3.12584 | 2.24236 | 0.88347 |
| C | 48 | intermediate | C | 12 | 1.76613 | 2.97861 | 1.43111 | 1.54750 |
| C | 48 | intermediate | D | 12 | 3.01889 | 4.28361 | 1.51611 | 2.76750 |
| C | 48 | intermediate | G | 12 | 1.98839 | 4.03061 | 2.24236 | 1.78825 |
| C | 96 | intermediate | C | 12 | 0.90420 | 2.12252 | 1.43111 | 0.69141 |
| C | 96 | intermediate | D | 12 | 1.22785 | 2.51466 | 1.51611 | 0.99854 |
| C | 96 | intermediate | G | 12 | 0.91609 | 2.97977 | 2.24236 | 0.73741 |
| C | 144 | selected_best | C | 12 | 0.86728 | 2.08007 | 1.43111 | 0.64896 |
| C | 144 | selected_best | D | 12 | 1.20877 | 2.49226 | 1.51611 | 0.97614 |
| C | 144 | selected_best | G | 12 | 0.92428 | 2.98728 | 2.24236 | 0.74492 |
| C | 192 | final | C | 12 | 0.86615 | 2.07437 | 1.43111 | 0.64325 |
| C | 192 | final | D | 12 | 1.22455 | 2.50582 | 1.51611 | 0.98971 |
| C | 192 | final | G | 12 | 0.99085 | 3.05032 | 2.24236 | 0.80796 |

## Collected command timings

| Host | Queue index | Arm | Stage | Exit | Timed out | Wall seconds |
| --- | ---: | --- | --- | ---: | --- | ---: |
| experiments | 0 | G | capture | 0 | False | 172.34316 |
| lily | 0 | C | capture | 0 | False | 168.14152 |
| lily | 1 | C | train | 0 | False | 661.36549 |

## Interpretation limits

- All reported quality metrics are from the shared development set; sealed test data is not summarized.
- The selected-best step is chosen on this same development set and is not an unbiased estimate of generalization.
- This pilot uses one seed and reports descriptive values without confidence intervals or significance claims.
- Teacher KL and continuation NLL are cache-transfer diagnostics, not end-task quality or product-value measurements.
- Raw NLL differs with intrinsic domain difficulty; compare mapped NLL with its paired native-target NLL and gap before comparing domains.
- Per-domain rows share model checkpoints and corpus construction choices; treat them as descriptive slices, not independent experiments.
- Command wall times include the complete queued command and host conditions; they are operational durations, not isolated training throughput benchmarks.
