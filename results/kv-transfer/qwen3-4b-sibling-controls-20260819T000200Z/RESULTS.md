# Qwen3-4B Instruct to Thinking sibling controls

**Conclusion: `inconclusive`.** Experiment status: `invalid_experiment`. validity check failed: ruler_truncation_gate (observed 0.9319444444444445, requires <= 0.01). validity check failed: ruler_acceptance_candidate_not_invalid (observed 'invalid_experiment', requires outcome != invalid_experiment). validity check failed: ruler_acceptance_direct_not_invalid (observed 'invalid_experiment', requires outcome != invalid_experiment).

This document is generated from frozen evidence artifacts only. No number below was computed outside the pinned inputs listed at the end.

## Models

| Role | Model | Revision |
|---|---|---|
| Source | Qwen/Qwen3-4B-Instruct-2507 | cdbee75f17c01a7cc42f958dc650907174af0554 |
| Target | Qwen/Qwen3-4B-Thinking-2507 | 768f209d9ea81521153ed38c47d515654e938aea |

## Mapper and rationale

k=8 static ridge minimized held-out prefix NLL among k={1,2,4,8} on 100 calibration prompts. The rank-8 ridge-input residual at step 80 minimized validation-only KL32 under the frozen learning-rate sweep. No final benchmark output was used for selection.
- Static mapper: standardized float64 ridge, k=8, lambda=1.0, per-layer/per-KV-head=True, SHA-256 `d30d77e86b3f98891a12847c230d5f59f9486794427ec97c19bf6c1061fe8eb7`.
- Learned residual: per-layer per-KV-head rank-8 linear residual on ridge output, base=ridge, feature=base, rank=8, step=80, scale=1.0, SHA-256 `76b13ca0ea521393a685a511a1c7d5c21b59c6268222092c2e607535e85bd128`.
- Compatibility: tokenizer artifacts byte-identical=True; raw token IDs compatible=True; chat templates identical=False.

## Audit validity

Prior sibling-pair artifacts were inventoried and hash-checked. Complete mapper and calibration provenance is reusable. The previous 40-case strict functional score is excluded from final evidence because 35 of 40 Thinking outputs truncated at 512 tokens and its scorer misclassified reasoning traces.
- exact model IDs and revisions verified
- tokenizer artifacts and architecture verified
- static mapper and residual checkpoint SHA-256 verified
- mapper selection traced only to calibration and validation data
- prior strict trajectory campaign retained as a NO-GO result at 34.7% versus the 80% recovery gate
- previous 40-case strict functional score excluded

## Protocol

Frozen six-arm RULER evaluation, frozen four-arm constrained-choice LongBench v2 pilot, and split-H100 TTFT/cost benchmark. Final acceptance fails closed on recall controls, truncation, missing rows, malformed quality output, wide confidence intervals, or absent systems wins.
- amendments: `['configs/kv-transfer/qwen3-4b-sibling-controls-protocol-amendment-001.json', 'configs/kv-transfer/qwen3-4b-sibling-controls-protocol-amendment-002.json', 'configs/kv-transfer/qwen3-4b-sibling-controls-protocol-amendment-003.json', 'configs/kv-transfer/qwen3-4b-sibling-controls-protocol-amendment-004.json', 'configs/kv-transfer/qwen3-4b-sibling-controls-protocol-amendment-005.json']`
- decision_thresholds: `{'ruler_noninferiority_margin': 0.05, 'longbench_noninferiority_margin': 0.1, 'maximum_ci_width': 0.15, 'maximum_malformed_rate': 0.05, 'maximum_longbench_truncation_rate': 0.05}`
- path: `configs/kv-transfer/qwen3-4b-sibling-controls-protocol-20260819.json`

### Reproduction commands

```bash
See REPRODUCE.md for the exact frozen-case RULER generation, split-H100 execution, merge, validation, and acceptance commands.
PYTHONPATH=research python -m router.research.real_kv_transfer.longbench_v2 run --cases $RUN/longbench-v2-final-v5/cases.jsonl --results $RUN/longbench-v2-final-results.jsonl --config configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml --run-dir /home/ubuntu/kv-runs/sibling-20260815T053200Z/instruct-to-thinking --residual-checkpoint $RESIDUAL --source-device cuda:0 --target-device cuda:1 --max-new-tokens 1
PYTHONPATH=research python -m router.research.real_kv_transfer.longbench_v2 score --cases $RUN/longbench-v2-final-v5/cases.jsonl --results $RUN/longbench-v2-final-results.jsonl --report $RUN/longbench-v2-final-report.json --bootstrap-seed 20260819 --bootstrap-samples 10000
PYTHONPATH=research python -m router.research.real_kv_transfer.split_gpu_ttft_cost --config configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml --ridge-mapper $MAPPER --ridge-nn-checkpoint $RESIDUAL --output $RUN/ttft-cost-final.json --prefix-lengths 128 512 2048 4096 8192 16384 --warmups 10 --repetitions 30 --source-device cuda:0 --target-device cuda:1 --dtype bfloat16 --h100-hourly-price 3.5 --sample-offset 1024
```

### Frozen input hashes

| Artifact | SHA-256 |
|---|---|
| amendment_001 | `e4c9d6efc95aa7efbadf3a8071e2e5f08554d6c120e477bc3b507d00ad9c6b94` |
| amendment_002 | `9069255a7e0e436757c75841c528186c5a6386633f69df041329e34682f6e0ee` |
| amendment_003 | `6c751acc221c6925bf94e1735c32f75543eab37a64aa2325700162261e9d8ad2` |
| amendment_004 | `e84323ba15f93f198d5b9af28be70a12076ec614e43e7f1932c36718d94673c0` |
| amendment_005 | `d920c272220cf091392d0a80b16445f3e078b1eacf709f95dc19a88e81c53cc5` |
| config | `9e214316c3f7a7ace1178b734614889d85aa335ba4f0582fd62029b2f1ce41b6` |
| longbench_cases | `95323679397dad15de5ee104a213bec936727e10d2c43d65ac9c4c1553d47f12` |
| longbench_manifest | `9ff11ca267aeba5c01f6906eb399d8b37ffc00bfddb2cc457e2d1211f628f25e` |
| protocol | `50915509090639b3884e1f70dabbf08680048d600575af11698b9612f0d1931a` |
| residual_checkpoint | `76b13ca0ea521393a685a511a1c7d5c21b59c6268222092c2e607535e85bd128` |
| ruler_cases | `3f15d8922969e7fcd179abd6bc60c6912e4576c4f0837f63a152270d8349c7f8` |
| ruler_selection_manifest | `318bd73e08d391189450dc2caae4e2c8baa960f4402132cbe494a80cade47326` |
| static_mapper | `d30d77e86b3f98891a12847c230d5f59f9486794427ec97c19bf6c1061fe8eb7` |

## RULER recall

### By variant

| Variant | n | Exact set | F1 | Precision | Recall | Hallucination rate | Missing | Truncation |
|---|---|---|---|---|---|---|---|---|
| direct | 240 | 0.8875 | 0.9499 | 0.9410 | 0.9927 | 0.0833 | 7 | 0.9167 |
| mapped | 240 | 0.8875 | 0.9575 | 0.9535 | 0.9885 | 0.0667 | 11 | 0.9208 |
| no_context | 240 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 600 | 0.8958 |
| optimized_mapped | 240 | 0.8625 | 0.9446 | 0.9365 | 0.9885 | 0.0917 | 11 | 0.9167 |
| shuffled_cache | 240 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 600 | 1.0000 |
| target_native | 240 | 0.7542 | 0.8923 | 0.8767 | 0.9812 | 0.1708 | 18 | 0.9417 |

### By task

| Variant | Task | n | Exact set | F1 | Precision | Recall | Hallucination rate |
|---|---|---|---|---|---|---|---|
| direct | niah_multikey_1 | 60 | 0.6667 | 0.8161 | 0.7639 | 1.0000 | 0.3333 |
| direct | niah_multiquery | 60 | 0.9833 | 0.9976 | 1.0000 | 0.9958 | 0.0000 |
| direct | niah_multivalue | 60 | 0.9000 | 0.9857 | 1.0000 | 0.9750 | 0.0000 |
| direct | niah_single_2 | 60 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| mapped | niah_multikey_1 | 60 | 0.7333 | 0.8561 | 0.8139 | 1.0000 | 0.2667 |
| mapped | niah_multiquery | 60 | 0.8833 | 0.9833 | 1.0000 | 0.9708 | 0.0000 |
| mapped | niah_multivalue | 60 | 0.9333 | 0.9905 | 1.0000 | 0.9833 | 0.0000 |
| mapped | niah_single_2 | 60 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| no_context | niah_multikey_1 | 60 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| no_context | niah_multiquery | 60 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| no_context | niah_multivalue | 60 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| no_context | niah_single_2 | 60 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| optimized_mapped | niah_multikey_1 | 60 | 0.6333 | 0.8044 | 0.7458 | 1.0000 | 0.3667 |
| optimized_mapped | niah_multiquery | 60 | 0.9000 | 0.9857 | 1.0000 | 0.9750 | 0.0000 |
| optimized_mapped | niah_multivalue | 60 | 0.9167 | 0.9881 | 1.0000 | 0.9792 | 0.0000 |
| optimized_mapped | niah_single_2 | 60 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| shuffled_cache | niah_multikey_1 | 60 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| shuffled_cache | niah_multiquery | 60 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| shuffled_cache | niah_multivalue | 60 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| shuffled_cache | niah_single_2 | 60 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| target_native | niah_multikey_1 | 60 | 0.3167 | 0.6122 | 0.5069 | 1.0000 | 0.6833 |
| target_native | niah_multiquery | 60 | 0.8167 | 0.9738 | 1.0000 | 0.9542 | 0.0000 |
| target_native | niah_multivalue | 60 | 0.8833 | 0.9833 | 1.0000 | 0.9708 | 0.0000 |
| target_native | niah_single_2 | 60 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

### By context length

| Variant | Context | n | Exact set | F1 | Precision | Recall | Hallucination rate |
|---|---|---|---|---|---|---|---|
| direct | 16,384 | 80 | 0.8125 | 0.9105 | 0.8927 | 0.9906 | 0.1500 |
| direct | 4,096 | 80 | 0.9500 | 0.9782 | 0.9740 | 0.9969 | 0.0375 |
| direct | 8,192 | 80 | 0.9000 | 0.9609 | 0.9563 | 0.9906 | 0.0625 |
| mapped | 16,384 | 80 | 0.7625 | 0.9107 | 0.9031 | 0.9750 | 0.1375 |
| mapped | 4,096 | 80 | 0.9625 | 0.9865 | 0.9844 | 0.9969 | 0.0250 |
| mapped | 8,192 | 80 | 0.9375 | 0.9752 | 0.9729 | 0.9938 | 0.0375 |
| no_context | 16,384 | 80 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| no_context | 4,096 | 80 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| no_context | 8,192 | 80 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| optimized_mapped | 16,384 | 80 | 0.7500 | 0.9045 | 0.8948 | 0.9750 | 0.1500 |
| optimized_mapped | 4,096 | 80 | 0.9500 | 0.9803 | 0.9760 | 0.9969 | 0.0375 |
| optimized_mapped | 8,192 | 80 | 0.8875 | 0.9489 | 0.9385 | 0.9938 | 0.0875 |
| shuffled_cache | 16,384 | 80 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| shuffled_cache | 4,096 | 80 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| shuffled_cache | 8,192 | 80 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| target_native | 16,384 | 80 | 0.6750 | 0.8794 | 0.8740 | 0.9625 | 0.1750 |
| target_native | 4,096 | 80 | 0.8250 | 0.9057 | 0.8823 | 0.9969 | 0.1625 |
| target_native | 8,192 | 80 | 0.7625 | 0.8919 | 0.8740 | 0.9844 | 0.1750 |

### By needle position

| Variant | Position | n | Exact set | F1 | Precision | Recall | Hallucination rate |
|---|---|---|---|---|---|---|---|
| direct | early | 125 | 0.9280 | 0.9710 | 0.9667 | 0.9940 | 0.0480 |
| direct | late | 121 | 0.8678 | 0.9472 | 0.9415 | 0.9876 | 0.0826 |
| direct | middle | 130 | 0.9231 | 0.9757 | 0.9776 | 0.9885 | 0.0308 |
| mapped | early | 125 | 0.9040 | 0.9712 | 0.9727 | 0.9860 | 0.0400 |
| mapped | late | 121 | 0.8843 | 0.9592 | 0.9587 | 0.9855 | 0.0579 |
| mapped | middle | 130 | 0.8846 | 0.9718 | 0.9788 | 0.9788 | 0.0308 |
| no_context | early | 125 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| no_context | late | 121 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| no_context | middle | 130 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| optimized_mapped | early | 125 | 0.8720 | 0.9557 | 0.9547 | 0.9840 | 0.0640 |
| optimized_mapped | late | 121 | 0.8678 | 0.9518 | 0.9483 | 0.9855 | 0.0744 |
| optimized_mapped | middle | 130 | 0.8769 | 0.9687 | 0.9744 | 0.9788 | 0.0385 |
| shuffled_cache | early | 125 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| shuffled_cache | late | 121 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| shuffled_cache | middle | 130 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| target_native | early | 125 | 0.8000 | 0.9210 | 0.9167 | 0.9780 | 0.1120 |
| target_native | late | 121 | 0.7273 | 0.8964 | 0.8884 | 0.9711 | 0.1570 |
| target_native | middle | 130 | 0.8077 | 0.9472 | 0.9564 | 0.9673 | 0.0615 |

Position slices use each needle's exact tokenized location. A multi-needle case contributes once to every occupied position bin, so slice counts can sum above the 240 unique cases. Frozen selection balance used one outcome-blind representative position per case.

### Paired native-relative intervals

| Variant | F1 delta | Paired 95% CI | Floor-normalized retention |
|---|---|---|---|
| direct | 0.0575 | [+0.0341, +0.0801] | 1.0645 |
| mapped | 0.0651 | [+0.0411, +0.0900] | 1.0730 |
| no_context | -0.8923 | [-0.9176, -0.8637] | 0.0000 |
| optimized_mapped | 0.0522 | [+0.0297, +0.0766] | 1.0585 |
| shuffled_cache | -0.8923 | [-0.9176, -0.8637] | 0.0000 |
| target_native | 0.0000 | [+0.0000, +0.0000] | 1.0000 |

### Acceptance verdicts

- Candidate (`optimized_mapped`): `invalid_experiment`
- Direct baseline: `invalid_experiment`

## LongBench v2

| Variant | n | Accuracy | Malformed | Malformed rate | Truncation rate |
|---|---|---|---|---|---|
| direct | 60 | 0.3833 | 0 | 0.0000 | 0.0000 |
| mapped | 60 | 0.3500 | 0 | 0.0000 | 0.0000 |
| optimized_mapped | 60 | 0.3500 | 0 | 0.0000 | 0.0000 |
| target_native | 60 | 0.3333 | 0 | 0.0000 | 0.0000 |

Candidate-minus-native paired accuracy 95% CI: [-0.1000, +0.1167].
Improvement over direct injection: -0.0333.

### Accuracy by category

| Category | direct | mapped | optimized_mapped | target_native |
|---|---|---|---|---|
| Code Repository Understanding | 0.6667 | 0.5000 | 0.5000 | 0.5000 |
| Long In-context Learning | 0.5385 | 0.5385 | 0.5385 | 0.3846 |
| Long Structured Data Understanding | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Long-dialogue History Understanding | 0.2308 | 0.4615 | 0.4615 | 0.3077 |
| Multi-Document QA | 0.3846 | 0.1538 | 0.1538 | 0.3077 |
| Single-Document QA | 0.3077 | 0.2308 | 0.2308 | 0.3077 |

### Accuracy by length

| Length | direct | mapped | optimized_mapped | target_native |
|---|---|---|---|---|
| medium | 0.3529 | 0.2647 | 0.2647 | 0.2353 |
| short | 0.4231 | 0.4615 | 0.4615 | 0.4615 |

### Cross-arm disagreements (25)

- `{'answers': {'direct': 'D', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'C'}, 'case_id': '66ebd9895a08c7b9b35e0c7c', 'category': 'Single-Document QA', 'correct': {'direct': False, 'mapped': False, 'optimized_mapped': False, 'target_native': True}, 'expected_answer': 'C', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'C', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'D'}, 'case_id': '66ec052a5a08c7b9b35e29c7', 'category': 'Single-Document QA', 'correct': {'direct': True, 'mapped': False, 'optimized_mapped': False, 'target_native': False}, 'expected_answer': 'C', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'C', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'B'}, 'case_id': '66ed3ae5821e116aacb1f729', 'category': 'Single-Document QA', 'correct': {'direct': True, 'mapped': False, 'optimized_mapped': False, 'target_native': False}, 'expected_answer': 'C', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'C', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'D'}, 'case_id': '66f37635821e116aacb2d017', 'category': 'Single-Document QA', 'correct': {'direct': False, 'mapped': True, 'optimized_mapped': True, 'target_native': True}, 'expected_answer': 'D', 'length_bucket': 'short'}`
- `{'answers': {'direct': 'D', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'B'}, 'case_id': '66ec0874821e116aacb194a4', 'category': 'Multi-Document QA', 'correct': {'direct': False, 'mapped': False, 'optimized_mapped': False, 'target_native': True}, 'expected_answer': 'B', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'D', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'B'}, 'case_id': '66f2a557821e116aacb2a510', 'category': 'Multi-Document QA', 'correct': {'direct': False, 'mapped': False, 'optimized_mapped': False, 'target_native': False}, 'expected_answer': 'C', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'D', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'A'}, 'case_id': '66f3de02821e116aacb2f73b', 'category': 'Multi-Document QA', 'correct': {'direct': True, 'mapped': True, 'optimized_mapped': True, 'target_native': False}, 'expected_answer': 'D', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'A', 'mapped': 'A', 'optimized_mapped': 'A', 'target_native': 'D'}, 'case_id': '66f41348821e116aacb30c89', 'category': 'Multi-Document QA', 'correct': {'direct': False, 'mapped': False, 'optimized_mapped': False, 'target_native': True}, 'expected_answer': 'D', 'length_bucket': 'short'}`
- `{'answers': {'direct': 'C', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'C'}, 'case_id': '66f7aa19bb02136c067c327e', 'category': 'Multi-Document QA', 'correct': {'direct': True, 'mapped': False, 'optimized_mapped': False, 'target_native': True}, 'expected_answer': 'C', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'C', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'D'}, 'case_id': '66f8c6b4bb02136c067c4480', 'category': 'Multi-Document QA', 'correct': {'direct': True, 'mapped': False, 'optimized_mapped': False, 'target_native': False}, 'expected_answer': 'C', 'length_bucket': 'short'}`
- `{'answers': {'direct': 'D', 'mapped': 'B', 'optimized_mapped': 'B', 'target_native': 'B'}, 'case_id': '66f96115bb02136c067c541c', 'category': 'Multi-Document QA', 'correct': {'direct': True, 'mapped': False, 'optimized_mapped': False, 'target_native': False}, 'expected_answer': 'D', 'length_bucket': 'short'}`
- `{'answers': {'direct': 'B', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'D'}, 'case_id': '66f118e1821e116aacb26b79', 'category': 'Long In-context Learning', 'correct': {'direct': False, 'mapped': False, 'optimized_mapped': False, 'target_native': False}, 'expected_answer': 'A', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'C', 'mapped': 'C', 'optimized_mapped': 'C', 'target_native': 'D'}, 'case_id': '66f2aac2821e116aacb2a9de', 'category': 'Long In-context Learning', 'correct': {'direct': False, 'mapped': False, 'optimized_mapped': False, 'target_native': False}, 'expected_answer': 'B', 'length_bucket': 'short'}`
- `{'answers': {'direct': 'C', 'mapped': 'C', 'optimized_mapped': 'C', 'target_native': 'D'}, 'case_id': '66f53f2b821e116aacb3335a', 'category': 'Long In-context Learning', 'correct': {'direct': True, 'mapped': True, 'optimized_mapped': True, 'target_native': False}, 'expected_answer': 'C', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'D', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'B'}, 'case_id': '66f67c1bbb02136c067c21b9', 'category': 'Long In-context Learning', 'correct': {'direct': True, 'mapped': True, 'optimized_mapped': True, 'target_native': False}, 'expected_answer': 'D', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'C', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'D'}, 'case_id': '66f6909bbb02136c067c2380', 'category': 'Long In-context Learning', 'correct': {'direct': False, 'mapped': False, 'optimized_mapped': False, 'target_native': False}, 'expected_answer': 'B', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'C', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'D'}, 'case_id': '671b17d5bb02136c067d4f7d', 'category': 'Long-dialogue History Understanding', 'correct': {'direct': False, 'mapped': True, 'optimized_mapped': True, 'target_native': True}, 'expected_answer': 'D', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'B', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'B'}, 'case_id': '671b2c67bb02136c067d50f7', 'category': 'Long-dialogue History Understanding', 'correct': {'direct': False, 'mapped': True, 'optimized_mapped': True, 'target_native': False}, 'expected_answer': 'D', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'B', 'mapped': 'B', 'optimized_mapped': 'B', 'target_native': 'D'}, 'case_id': '671b3cabbb02136c067d5252', 'category': 'Long-dialogue History Understanding', 'correct': {'direct': True, 'mapped': True, 'optimized_mapped': True, 'target_native': False}, 'expected_answer': 'B', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'C', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'D'}, 'case_id': '671b3d9fbb02136c067d52b2', 'category': 'Long-dialogue History Understanding', 'correct': {'direct': False, 'mapped': True, 'optimized_mapped': True, 'target_native': True}, 'expected_answer': 'D', 'length_bucket': 'short'}`
- `{'answers': {'direct': 'C', 'mapped': 'B', 'optimized_mapped': 'B', 'target_native': 'C'}, 'case_id': '66ed3e90821e116aacb1f82f', 'category': 'Code Repository Understanding', 'correct': {'direct': True, 'mapped': False, 'optimized_mapped': False, 'target_native': True}, 'expected_answer': 'C', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'C', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'D'}, 'case_id': '66f530ce821e116aacb32f09', 'category': 'Code Repository Understanding', 'correct': {'direct': True, 'mapped': False, 'optimized_mapped': False, 'target_native': False}, 'expected_answer': 'C', 'length_bucket': 'medium'}`
- `{'answers': {'direct': 'D', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'B'}, 'case_id': '66fcfb5fbb02136c067c93ae', 'category': 'Code Repository Understanding', 'correct': {'direct': True, 'mapped': True, 'optimized_mapped': True, 'target_native': False}, 'expected_answer': 'D', 'length_bucket': 'short'}`
- `{'answers': {'direct': 'B', 'mapped': 'D', 'optimized_mapped': 'D', 'target_native': 'D'}, 'case_id': '6708a096bb02136c067d1789', 'category': 'Code Repository Understanding', 'correct': {'direct': False, 'mapped': True, 'optimized_mapped': True, 'target_native': True}, 'expected_answer': 'D', 'length_bucket': 'short'}`
- `{'answers': {'direct': 'A', 'mapped': 'A', 'optimized_mapped': 'D', 'target_native': 'B'}, 'case_id': '67062a63bb02136c067cf5ac', 'category': 'Long Structured Data Understanding', 'correct': {'direct': False, 'mapped': False, 'optimized_mapped': False, 'target_native': False}, 'expected_answer': 'C', 'length_bucket': 'medium'}`

## TTFT and cost

Pricing assumption: $3.50/GPU-hour, summed GPU-seconds, not multiplied by GPU count.

### TTFT by prefix length

| Prefix | Method | Mean ms | p50 ms | p95 ms | Saved vs native p50 ms | Speedup p50 |
|---|---|---|---|---|---|---|
| 128 | target_native | 24.726 | 24.616 | 25.474 | 0.000 | 1.000 |
| 128 | direct | 50.741 | 50.624 | 51.272 | -26.008 | 0.486 |
| 128 | ridge_mapped | 138.989 | 138.908 | 140.114 | -114.292 | 0.177 |
| 128 | optimized_mapped | 163.374 | 163.349 | 164.509 | -138.733 | 0.151 |
| 512 | target_native | 24.994 | 24.922 | 25.346 | 0.000 | 1.000 |
| 512 | direct | 50.597 | 50.487 | 51.256 | -25.565 | 0.494 |
| 512 | ridge_mapped | 139.001 | 138.794 | 140.387 | -113.872 | 0.180 |
| 512 | optimized_mapped | 165.721 | 166.091 | 167.611 | -141.168 | 0.150 |
| 2,048 | target_native | 52.157 | 52.131 | 52.315 | 0.000 | 1.000 |
| 2,048 | direct | 79.954 | 79.920 | 80.191 | -27.789 | 0.652 |
| 2,048 | ridge_mapped | 168.159 | 167.935 | 169.118 | -115.804 | 0.310 |
| 2,048 | optimized_mapped | 192.981 | 192.851 | 194.424 | -140.720 | 0.270 |
| 4,096 | target_native | 107.769 | 107.794 | 108.198 | 0.000 | 1.000 |
| 4,096 | direct | 135.136 | 135.116 | 135.619 | -27.322 | 0.798 |
| 4,096 | ridge_mapped | 249.014 | 248.957 | 249.741 | -141.163 | 0.433 |
| 4,096 | optimized_mapped | 263.698 | 263.638 | 264.354 | -155.844 | 0.409 |
| 8,192 | target_native | 238.569 | 238.692 | 240.235 | 0.000 | 1.000 |
| 8,192 | direct | 264.252 | 264.263 | 265.075 | -25.571 | 0.903 |
| 8,192 | ridge_mapped | 472.889 | 472.881 | 473.551 | -234.189 | 0.505 |
| 8,192 | optimized_mapped | 496.925 | 496.841 | 497.743 | -258.149 | 0.480 |
| 16,384 | target_native | 583.765 | 583.684 | 586.740 | 0.000 | 1.000 |
| 16,384 | direct | 606.399 | 606.446 | 608.731 | -22.762 | 0.962 |
| 16,384 | ridge_mapped | 1001.530 | 1001.471 | 1002.800 | -417.787 | 0.583 |
| 16,384 | optimized_mapped | 1045.717 | 1045.628 | 1047.564 | -461.943 | 0.558 |

### Mapping-only latency (`optimized_mapped`, excludes prefill/transfer/inject)

| Prefix | Mean ms | p50 ms | p95 ms |
|---|---|---|---|
| 128 | 110.875 | 110.696 | 112.207 |
| 512 | 113.470 | 113.228 | 114.588 |
| 2,048 | 112.401 | 112.206 | 113.413 |
| 4,096 | 127.250 | 127.236 | 127.361 |
| 8,192 | 233.463 | 233.457 | 233.523 |
| 16,384 | 444.378 | 444.374 | 444.421 |

### Cost per request

| Prefix | Method | Source GPU s | Target GPU s | Total GPU s | Transferred bytes | Peak GPU memory bytes | $/1000 (active) | $/1000 (reserved 2 GPUs) |
|---|---|---|---|---|---|---|---|---|
| 128 | target_native | 0.000000 | 0.024726 | 0.024726 | 0 | {'cuda:0': 8135959552, 'cuda:1': 9454225920} | 0.0240 | 0.0481 |
| 128 | direct | 0.024180 | 0.026561 | 0.050741 | 18,726,912 | {'cuda:0': 8193928704, 'cuda:1': 9432761344} | 0.0493 | 0.0987 |
| 128 | ridge_mapped | 0.024180 | 0.114808 | 0.138989 | 18,726,912 | {'cuda:0': 8193928704, 'cuda:1': 9470413312} | 0.1351 | 0.2703 |
| 128 | optimized_mapped | 0.024180 | 0.139194 | 0.163374 | 18,726,912 | {'cuda:0': 8193928704, 'cuda:1': 9499705856} | 0.1588 | 0.3177 |
| 512 | target_native | 0.000000 | 0.024994 | 0.024994 | 0 | {'cuda:0': 8309269504, 'cuda:1': 9914160640} | 0.0243 | 0.0486 |
| 512 | direct | 0.023667 | 0.026930 | 0.050597 | 75,350,016 | {'cuda:0': 8542514688, 'cuda:1': 9832382464} | 0.0492 | 0.0984 |
| 512 | ridge_mapped | 0.023667 | 0.115334 | 0.139001 | 75,350,016 | {'cuda:0': 8542514688, 'cuda:1': 9933002240} | 0.1351 | 0.2703 |
| 512 | optimized_mapped | 0.023667 | 0.142054 | 0.165721 | 75,350,016 | {'cuda:0': 8542514688, 'cuda:1': 10095463936} | 0.1611 | 0.3222 |
| 2,048 | target_native | 0.000000 | 0.052157 | 0.052157 | 0 | {'cuda:0': 9003448832, 'cuda:1': 11762996736} | 0.0507 | 0.1014 |
| 2,048 | direct | 0.051854 | 0.028100 | 0.079954 | 301,842,432 | {'cuda:0': 9938742784, 'cuda:1': 11435872256} | 0.0777 | 0.1555 |
| 2,048 | ridge_mapped | 0.051854 | 0.116304 | 0.168159 | 301,842,432 | {'cuda:0': 9938742784, 'cuda:1': 11788273152} | 0.1635 | 0.3270 |
| 2,048 | optimized_mapped | 0.051854 | 0.141127 | 0.192981 | 301,842,432 | {'cuda:0': 9938742784, 'cuda:1': 12482543104} | 0.1876 | 0.3752 |
| 4,096 | target_native | 0.000000 | 0.107769 | 0.107769 | 0 | {'cuda:0': 9926910976, 'cuda:1': 14227160576} | 0.1048 | 0.2096 |
| 4,096 | direct | 0.106223 | 0.028914 | 0.135136 | 603,832,320 | {'cuda:0': 11796163072, 'cuda:1': 13572882432} | 0.1314 | 0.2628 |
| 4,096 | ridge_mapped | 0.106223 | 0.142791 | 0.249014 | 603,832,320 | {'cuda:0': 11796163072, 'cuda:1': 14260831744} | 0.2421 | 0.4842 |
| 4,096 | optimized_mapped | 0.106223 | 0.157475 | 0.263698 | 603,832,320 | {'cuda:0': 11796163072, 'cuda:1': 15663955968} | 0.2564 | 0.5127 |
| 8,192 | target_native | 0.000000 | 0.238569 | 0.238569 | 0 | {'cuda:0': 11775834624, 'cuda:1': 19151308288} | 0.2319 | 0.4639 |
| 8,192 | direct | 0.235140 | 0.029113 | 0.264252 | 1,207,812,096 | {'cuda:0': 15514904064, 'cuda:1': 17844809728} | 0.2569 | 0.5138 |
| 8,192 | ridge_mapped | 0.235140 | 0.237750 | 0.472889 | 1,207,812,096 | {'cuda:0': 15514904064, 'cuda:1': 19203724800} | 0.4598 | 0.9195 |
| 8,192 | optimized_mapped | 0.235140 | 0.261785 | 0.496925 | 1,207,812,096 | {'cuda:0': 15514904064, 'cuda:1': 22024480256} | 0.4831 | 0.9662 |
| 16,384 | target_native | 0.000000 | 0.583765 | 0.583765 | 0 | {'cuda:0': 15473113600, 'cuda:1': 29003814400} | 0.5675 | 1.1351 |
| 16,384 | direct | 0.577414 | 0.028984 | 0.606399 | 2,415,771,648 | {'cuda:0': 22951443968, 'cuda:1': 26390913024} | 0.5896 | 1.1791 |
| 16,384 | ridge_mapped | 0.577414 | 0.424115 | 1.001530 | 2,415,771,648 | {'cuda:0': 22951443968, 'cuda:1': 29091845632} | 0.9737 | 1.9474 |
| 16,384 | optimized_mapped | 0.577414 | 0.468303 | 1.045717 | 2,415,771,648 | {'cuda:0': 22951443968, 'cuda:1': 34747714048} | 1.0167 | 2.0333 |

Break-even by method (latency): `{"direct": {"best_observed_prefix_length": 16384, "best_observed_saved_ms": -22.76184849324636, "status": "no_crossover"}, "optimized_mapped": {"best_observed_prefix_length": 128, "best_observed_saved_ms": -138.73285151203163, "status": "no_crossover"}, "ridge_mapped": {"best_observed_prefix_length": 512, "best_observed_saved_ms": -113.8715929700993, "status": "no_crossover"}}`
Break-even by method (GPU-seconds cost): `{"direct": {"best_observed_prefix_length": 16384, "best_observed_saved_ms": -0.02263317843123036, "status": "no_crossover"}, "optimized_mapped": {"best_observed_prefix_length": 128, "best_observed_saved_ms": -0.1386483873667506, "status": "no_crossover"}, "ridge_mapped": {"best_observed_prefix_length": 512, "best_observed_saved_ms": -0.11400698983343319, "status": "no_crossover"}}`

## Limitations

- RULER retention is uninterpretable if native, no-context, shuffled-cache, or truncation controls fail.
- The 60-item LongBench v2 pilot is category-imbalanced because only 6 Code Repository Understanding and 2 Long Structured Data Understanding questions fit both models under 64K tokens.
- Neither checkpoint exposes a consistent non-thinking chat-template switch, so LongBench uses frozen constrained A/B/C/D next-token scoring rather than free-form reasoning generation.
- TTFT and cost measurements apply to this split-H100 host, software stack, and an illustrative configurable USD 3.50 per H100-hour assumption.
- Prior strict trajectory evidence did not meet the 80% recovery gate even though mapping improved KL.
- LongBench v2 uses a 60-item balanced pilot subset, not the full benchmark.
- TTFT and cost numbers are hardware- and pricing-assumption-specific; they do not transfer to other GPUs or serving stacks without remeasurement.
- A pilot-scale pass still requires the pre-registered confirmation campaign before any production promotion claim.

## Decision

Conclusion: **`inconclusive`** (experiment status: `invalid_experiment`). A pass requires every validity gate, the frozen RULER acceptance verdict, and both paired confidence intervals to clear their margins with acceptable width. Validity failures or wide intervals can never be accepted.

Failed checks:

- `ruler_truncation_gate`: observed `0.9319444444444445`, requires <= 0.01
- `ruler_acceptance_candidate_not_invalid`: observed `invalid_experiment`, requires outcome != invalid_experiment
- `ruler_acceptance_direct_not_invalid`: observed `invalid_experiment`, requires outcome != invalid_experiment
- `ruler_acceptance_candidate_passed`: observed `invalid_experiment`, requires pass_ruler_pilot
- `longbench_accuracy_ci_width`: observed `0.21666666666666667`, requires width <= 0.15

## Inputs

| Role | Path | SHA-256 |
|---|---|---|
| metadata | `results/kv-transfer/qwen3-4b-sibling-controls-20260819T000200Z/metadata.json` | `b4437dd89cc661744a0193d4b5d364fb12549c6583ddcc31e089d6f2b6bb6087` |
| ruler_report | `results/kv-transfer/qwen3-4b-sibling-controls-20260819T000200Z/ruler-report-final.json` | `9da2c818cd557a0cb0ea3f941709aeabb91f961ad4f09c5600f99e14633a3154` |
| ruler_acceptance_candidate | `results/kv-transfer/qwen3-4b-sibling-controls-20260819T000200Z/ruler-acceptance-optimized-final.json` | `321ead81d19c662fa7c0acdcff64f45910dd60a199a00c4091850ad9a2f3f2a0` |
| ruler_acceptance_direct | `results/kv-transfer/qwen3-4b-sibling-controls-20260819T000200Z/ruler-acceptance-direct-final.json` | `c1b4896c60360841116194a60141ed2caf3ab7f4594251e9b9180e7ea6e71144` |
| longbench_report | `results/kv-transfer/qwen3-4b-sibling-controls-20260819T000200Z/longbench-v2-final-report.json` | `bc7a0461167a12308045f500128f158f0b5aca2cd365377e100ead50ce9c00f9` |
| ttft_cost | `results/kv-transfer/qwen3-4b-sibling-controls-20260819T000200Z/ttft-cost-final.json` | `c185e0ed39c7978ad4e384aeb8ee6070595216e9f88ecc2e3d3eeb01c7106549` |
