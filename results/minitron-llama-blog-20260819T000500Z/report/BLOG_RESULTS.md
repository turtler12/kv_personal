# KV-transfer campaign report

Conclusion: **inconclusive**

## Executive summary

- RULER acceptance outcome: **invalid_experiment**. Failed checks: native_truncation_rate, candidate_truncation_rate, critical_task_context_noninferiority.
- Descriptive RULER exact-set F1: optimized_mapped 0.929119, target_native 0.860893.
- LongBench v2 60-item pilot accuracy: optimized_mapped 0.166667, target_native 0.25; paired delta -0.0833333 with 95% CI `[-0.21666666666666667, 0.06666666666666667]`.
- Optimized end-to-end TTFT savings at 4K/8K/16K: 11.1292 / 49.8457 / 124.478 ms p50.
- `mapped` in RULER and LongBench raw artifacts is the ridge-only baseline. `optimized_mapped` is the stable learned-candidate name.
- Because a validity control failed, all RULER recall numbers are descriptive and cannot establish mapper acceptance.

**Decision: INCONCLUSIVE. Do not accept the optimized mapper from this campaign. The timing result is positive above roughly 3.1K prefix tokens, but recall validity failed and the 60-item LongBench pilot did not establish quality non-inferiority.**

## Frozen amendments and execution notes

- Before final RULER inference, the outcome-blind position allocation was amended from 7/7/6 to 7 early, 6 middle, and 7 late cases per task-length cell. The public selector assigns both edge bins the extra cases. The final frozen set contains 240 cases and uses exact tokenized answer-atom positions.
- The shuffled-cache control was corrected before the final run to keep position-encoded keys fixed while independently permuting values. Earlier joint key/value permutation outputs were excluded because that operation is attention-permutation invariant.
- Before LongBench evaluation, exact-fit scarcity forced an outcome-blind category allocation of 13/13/13/13/6/2 rather than 10 per category. The 60 retained prompts all fit both pinned tokenizers without benchmark-evidence truncation. There are 26 short and 34 medium cases, with 10,685 to 64,788 tokens.
- The final LongBench protocol superseded the earlier free-form 8-token proposal with constrained one-token greedy A/B/C/D decoding. Therefore malformed-answer and generation-truncation rates are structurally zero and should not be interpreted as an independent robustness result.
- RULER resumed once after 504 complete rows. Final evaluation used exactly 1,440 unique rows, 240 for each of six arms. Partial invalid attempts were excluded.
- The TTFT producer retains the historical schema label qwen3-4b-split-gpu-ttft-cost/v1. This is a naming defect only. The artifact embeds the pinned Llama source and target IDs and revisions, and all six measured cells use those checkpoints.
- The active-compute cost view uses synchronized per-stage timing to attribute GPU-seconds, not sampled SM-utilization or power telemetry. The reserved-capacity view separately charges both GPUs for the full end-to-end request interval.

## Provenance

| Role | Path | SHA256 | Bytes |
|---|---|---|---:|
| protocol | `results/minitron-llama-blog-20260819T000500Z/frozen/campaign-protocol.json` | `b7423f8e5b1381116583f6dd7ff558b04cf95b812ebd97916f89f29e89c8163d` | 5347 |
| notes | `results/minitron-llama-blog-20260819T000500Z/report/execution-notes.json` | `f55e9c3ce6a42260dd38358f8f88083eaab6b9340a339481f78f3f5cd8813d58` | 2164 |
| audit | `results/minitron-llama-blog-20260819T000500Z/audit/candidate-audit.json` | `eb851833641e2dfaae2d320e9819bc0d45f54fd838a627979d8c89ca486e3df0` | 146681 |
| ruler_eval | `results/minitron-llama-blog-20260819T000500Z/ruler/final/evaluation.json` | `a900f2e1e68ce747a45c690916d32be5b4d6615dec7232600a6ce0fbee101d0f` | 1140336 |
| ruler_acceptance | `results/minitron-llama-blog-20260819T000500Z/ruler/final/acceptance.json` | `bb4bcfe8deb35d239d78395bdcbdac710f7b7df7f9c16fbb35146cb567785aa9` | 11209 |
| longbench | `results/minitron-llama-blog-20260819T000500Z/longbench/final/report.json` | `6ce21280ea723cb93bfa90f52bdb8f83d53d138127ad9fc8d661230d8726e2a9` | 23226 |
| ttft_cost | `results/minitron-llama-blog-20260819T000500Z/ttft/final/ttft-cost.json` | `2a466145535e96b0c469e028d5f633b04d07cccc3700daaf8995fffe023ec845` | 89593 |

### Model and checkpoint details
| model | id | revision |
|---|---|---|
| source | nvidia/Llama-3.1-Minitron-4B-Width-Base | 5205ef7d36204947e3b973cb8b147a816ccd7e6a |
| target | NousResearch/Meta-Llama-3.1-8B | 1f47e50cdbe801ad8a5174156ec3a0655108fb9f |

### Frozen protocol and tokenizer identity
| run_id | tokenizer_vocab_sha256 | tokenizer_identity_required | source_context | target_context | source_original_context | target_original_context | ruler_revision | hardware |
|---|---|---|---|---|---|---|---|---|
| minitron-llama-blog-20260819T000500Z | eb58f0e94d29822ac1c2055c2f72e0cdb162119e0db3bc23729e6d2bf4174edf | True | 131072 | 131072 | 8192 | 8192 | c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a | `{"driver": "580.105.08", "gpu_count": 2, "gpu_model": "NVIDIA H100 80GB HBM3", "host": "192.222.53.114"}` |

### Artifact checkpoints
| artifact | mapper_digest | mapper_path | path | sha256 |
|---|---|---|---|---|
| ridge_mapper | 52a3880f12ea5907493820fa95cfc9cc766d2afa2877cb8069ffa93bcd586c50 | /home/ubuntu/kv-runs/llama31-minitron-bidirectional-20260817T235930Z/minitron-4b-to-llama-8b/ridge/fit/mapper-k1.safetensors | /home/ubuntu/kv-runs/llama31-minitron-bidirectional-20260817T235930Z/minitron-4b-to-llama-8b/ridge/fit/mapper-k1.safetensors | 52a3880f12ea5907493820fa95cfc9cc766d2afa2877cb8069ffa93bcd586c50 |
| ridge_nn_checkpoint | not reported | not reported | /home/ubuntu/kv-runs/minitron-llama-blog-20260819T000500Z/frozen/optimized_mapped-checkpoint-step-00120-scale-0.75.pt | 08823ce07f75815d1b628eebc3a78fea910ffefb3201506938e2458de6b3e32f |

## Audit selection

### Optimized parameters
| arm_id | base_mode | checkpoint_source_path | checkpoint_source_sha256 | checkpoint_weights_sha256 | feature_mode | gpu | host | kv_mse_warmup_steps | learning_rate | learning_rate_schedule | mean_validation_base_kl32 | mean_validation_kl32 | mean_validation_top1 | minimum_learning_rate | optimizer_warmup_steps | packaged_checkpoint_path | packaged_checkpoint_sha256 | per_seed | phase | rank | residual_kind | residual_scale | ridge_k | seed | seed_count | selected_step | stable_name | weight_decay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s03 | direct | /home/ubuntu/kv-runs/minitron-llama-four-way-20260818T012200Z/confirmation/s03-seed-20260818/checkpoint-step-00120.pt | cf48109e20114b028d42df4132441dad7b7be28e8d2926fc4e17d19d148f43ca | f96b7206a72167d12df6c4fe77c382d2243af061949aabcbb637c8ebd4289430 | base | 0 | 192-222-53-114 | 20 | 0.001 | cosine | 0.0817566 | 0.0700022 | 0.855469 | 0.0001 | 5 | /home/ubuntu/kv-runs/minitron-llama-blog-20260819T000500Z/frozen/optimized_mapped-checkpoint-step-00120-scale-0.75.pt | 08823ce07f75815d1b628eebc3a78fea910ffefb3201506938e2458de6b3e32f | `[{"scale_sweep": "/Users/medha/Desktop/yc/kv_cache/results/minitron-llama-four-way-20260818T012200Z/confirmation-validation/s03-seed-20260818-step-120/validation_scale_sweep.json", "seed": 20260818, "validation_base_kl32": 0.081756591796875, "validation_kl32": 0.06976318359375, "validation_top1": 0.853515625}, {"scale_sweep": "/Users/medha/Desktop/yc/kv_cache/results/minitron-llama-four-way-20260818T012200Z/confirmation-validation/s03-seed-20260819-step-120/validation_scale_sweep.json", "seed": 20260819, "validation_base_kl32": 0.081756591796875, "validation_kl32": 0.0708465576171875, "validation_top1": 0.853515625}, {"scale_sweep": "/Users/medha/Desktop/yc/kv_cache/results/minitron-llama-four-way-20260818T012200Z/confirmation-validation/s03-seed-20260820-step-120/validation_scale_sweep.json", "seed": 20260820, "validation_base_kl32": 0.081756591796875, "validation_kl32": 0.06939697265625, "validation_top1": 0.859375}]` | confirmation | 8 | linear | 0.75 | 1 | 20260820 | 3 | 120 | optimized_mapped | 1e-05 |

### Direct baseline
| description | name | preserved |
|---|---|---|
| shape-compatible source cache injection without a fitted mapper | direct | True |

### Ridge selected baseline
| bytes | k | path | rule | sha256 |
|---|---|---|---|---|
| 270998168 | 1 | /home/ubuntu/kv-transfer-assets/minitron-to-llama/ridge/mapper-k1.safetensors | lowest prefix NLL, then highest attention cosine, then mapping time | 52a3880f12ea5907493820fa95cfc9cc766d2afa2877cb8069ffa93bcd586c50 |

Justification: `["Ridge k=1 had the lowest frozen selection NLL (0.89923095703125) and highest attention-output cosine (0.826948543007426) among k=1,2,4.", "The six-arm learned screen ranked direct-base s03 first at KL32 0.1173095703125; the best ridge-base screen arm s09 was worse at 0.15362548828125.", "On the disjoint three-seed confirmation, s03 step 120 scale 0.75 had the lowest mean KL32, 0.07000223795572917, improving on its direct base 0.081756591796875 for every seed.", "The three selected-scale seed KL32 values were 0.06976318359375, 0.0708465576171875, and 0.06939697265625, so the choice is consistent rather than a single-seed win.", "It also uses fewer parameters than rank-16 s04 and avoids the extra cost of a quadratic residual. Final benchmark outcomes were not used to select it."]`

Selection firewall: `{"selection_excluded": ["RULER", "LongBench v2", "final held-out blog tests"], "selection_used": ["ridge calibration selection", "screen validation", "disjoint validation scale sweep", "three-seed confirmation validation"]}`

## RULER evaluation

Acceptance verdict: invalid_experiment

### Acceptance checks
| category | details | name | observed | passed | threshold |
|---|---|---|---|---|---|
| validity |  | evaluation_schema | kv-transfer-ruler-recall-evaluation/v1 | True | kv-transfer-ruler-recall-evaluation/v1 |
| validity |  | complete_required_arms | `[]` | True | no missing required rows |
| validity |  | canonical_token_hashes | 0 | True | 0 mismatches |
| validity |  | native_recall_suitability | 0.860893 | True | >= 0.8 |
| validity |  | no_context_floor | 0 | True | <= 0.1 |
| validity | A high shuffled-cache score means the recall task does not isolate cache position/content. | shuffled_cache_negative_control | 0 | True | <= 0.2 |
| validity |  | complete_candidate_pairs | `{"candidate": 240, "native": 240}` | True | both == 240 |
| validity |  | native_truncation_rate | 0.7875 | False | <= 0.01 |
| validity |  | candidate_truncation_rate | 0.558333 | False | <= 0.01 |
| validity | Same-item KL and behavior metrics calibrate whether diagnostics predict task failure. | complete_same_item_fidelity_metrics | `{"continuation_token_agreement": 240, "first_token_kl": 240, "first_token_top1_agreement": 240, "kl32": 240}` | True | 240 observations per metric |
| recall |  | aggregate_f1_noninferiority | `{"ci95": [0.034648102536033565, 0.1060978835978836], "delta": 0.06822614486407585}` | True | 95% lower bound >= -0.05 |
| recall |  | floor_normalized_f1_retention | 1.07925 | True | >= 0.9 |
| validity |  | task_context_cell_sample_sizes | `{"cells": [{"context_length": 4096, "n": 20, "task": "niah_multikey_1"}, {"context_length": 8192, "n": 20, "task": "niah_multikey_1"}, {"context_length": 16384, "n": 20, "task": "niah_multikey_1"}, {"context_length": 4096, "n": 20, "task": "niah_multiquery"}, {"context_length": 8192, "n": 20, "task": "niah_multiquery"}, {"context_length": 16384, "n": 20, "task": "niah_multiquery"}, {"context_length": 4096, "n": 20, "task": "niah_multivalue"}, {"context_length": 8192, "n": 20, "task": "niah_multivalue"}, {"context_length": 16384, "n": 20, "task": "niah_multivalue"}, {"context_length": 4096, "n": 20, "task": "niah_single_2"}, {"context_length": 8192, "n": 20, "task": "niah_single_2"}, {"context_length": 16384, "n": 20, "task": "niah_single_2"}], "missing_cells": [], "unexpected_cells": []}` | True | exactly 12 frozen cells and >= 20 examples per cell |
| recall | Aggregate quality must not hide a long-context or task-specific collapse. | critical_task_context_noninferiority | `{"cells": [{"candidate_f1": 0.76, "context_length": 4096, "delta": 0.36, "n": 20, "native_f1": 0.4, "paired_delta_bootstrap_95ci": [0.24, 0.48], "task": "niah_multikey_1"}, {"candidate_f1": 0.9099999999999999, "context_length": 8192, "delta": 0.445, "n": 20, "native_f1": 0.465, "paired_delta_bootstrap_95ci": [0.325, 0.5399999999999999], "task": "niah_multikey_1"}, {"candidate_f1": 0.725, "context_length": 16384, "delta": 0.24499999999999997, "n": 20, "native_f1": 0.48, "paired_delta_bootstrap_95ci": [-0.010000000000000014, 0.46499999999999997], "task": "niah_multikey_1"}, {"candidate_f1": 0.9628571428571429, "context_length": 4096, "delta": -0.037142857142857144, "n": 20, "native_f1": 1.0, "paired_delta_bootstrap_95ci": [-0.10428571428571429, 0.0], "task": "niah_multiquery"}, {"candidate_f1": 0.9833333333333334, "context_length": 8192, "delta": -0.01666666666666667, "n": 20, "native_f1": 1.0, "paired_delta_bootstrap_95ci": [-0.05, 0.0], "task": "niah_multiquery"}, {"candidate_f1": 0.9642857142857142, "context_length": 16384, "delta": -0.02857142857142858, "n": 20, "native_f1": 0.9928571428571429, "paired_delta_bootstrap_95ci": [-0.05714285714285716, 0.0], "task": "niah_multiquery"}, {"candidate_f1": 0.9928571428571429, "context_length": 4096, "delta": 0.0, "n": 20, "native_f1": 0.9928571428571429, "paired_delta_bootstrap_95ci": [-0.021428571428571436, 0.021428571428571436], "task": "niah_multivalue"}, {"candidate_f1": 0.8923645320197044, "context_length": 8192, "delta": -0.10763546798029558, "n": 20, "native_f1": 1.0, "paired_delta_bootstrap_95ci": [-0.20098522167487687, -0.038095238095238106], "task": "niah_multivalue"}, {"candidate_f1": 0.9587301587301587, "context_length": 16384, "delta": -0.041269841269841276, "n": 20, "native_f1": 1.0, "paired_delta_bootstrap_95ci": [-0.06984126984126986, -0.01428571428571429], "task": "niah_multivalue"}, {"candidate_f1": 1.0, "context_length": 4096, "delta": 0.0, "n": 20, "native_f1": 1.0, "paired_delta_bootstrap_95ci": [0.0, 0.0], "task": "niah_single_2"}, {"candidate_f1": 1.0, "context_length": 8192, "delta": 0.0, "n": 20, "native_f1": 1.0, "paired_delta_bootstrap_95ci": [0.0, 0.0], "task": "niah_single_2"}, {"candidate_f1": 1.0, "context_length": 16384, "delta": 0.0, "n": 20, "native_f1": 1.0, "paired_delta_bootstrap_95ci": [0.0, 0.0], "task": "niah_single_2"}], "failing_cells": [{"candidate_f1": 0.9628571428571429, "context_length": 4096, "delta": -0.037142857142857144, "n": 20, "native_f1": 1.0, "paired_delta_bootstrap_95ci": [-0.10428571428571429, 0.0], "task": "niah_multiquery"}, {"candidate_f1": 0.8923645320197044, "context_length": 8192, "delta": -0.10763546798029558, "n": 20, "native_f1": 1.0, "paired_delta_bootstrap_95ci": [-0.20098522167487687, -0.038095238095238106], "task": "niah_multivalue"}]}` | False | every cell 95% lower bound >= -0.1 |
| recall |  | not_worse_than_direct_transfer | 0.0722666 | True | >= 0.0 |
| recall |  | hallucinated_atoms_per_example_delta | -0.420833 | True | <= 0.01 |

### Validity
| generation_truncation_gate_passed | generation_truncation_rate | generation_truncation_rate_max | missing_required_rows | retention_interpretable | token_hash_mismatches |
|---|---|---|---|---|---|
| False | 0.8 | 0.01 | `[]` | True | 0 |

### Aggregate by variant
| count | exact_set_match | f1 | generation_truncation_rate | hallucinated_count | hallucination_rate | mean_continuation_token_agreement | mean_first_token_kl | mean_first_token_top1_agreement | mean_hallucinated_count | mean_kl32 | missing_count | official_ruler_containment_score | precision | recall | variant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 240 | 0.716667 | 0.856852 | 0.758333 | 161 | 0.2 | 0.278022 | 0.0902321 | 0.8 | 0.670833 | 0.089538 | 36 | 95.3125 | 0.844736 | 0.953125 | direct |
| 240 | 0.704167 | 0.856587 | 0.9875 | 135 | 0.229167 | 0.340687 | 0.0991765 | 0.895833 | 0.5625 | 0.118753 | 20 | 96.6667 | 0.832986 | 0.966667 | mapped |
| 240 | 0 | 0 | 0.716667 | 4 | 0.0166667 | 0.0313986 | 0.45902 | 0.541667 | 0.0166667 | 1.95122 | 600 | 0 | 0 | 0 | no_context |
| 240 | 0.8375 | 0.929119 | 0.558333 | 62 | 0.0791667 | 0.216963 | 0.0725596 | 0.858333 | 0.258333 | 0.0709261 | 31 | 95.2083 | 0.937681 | 0.952083 | optimized_mapped |
| 240 | 0 | 0 | 0.991667 | 0 | 0 | 0.0199341 | 5.91331 | 0.00833333 | 0 | 10.0483 | 600 | 0 | 0 | 0 | shuffled_cache |
| 240 | 0.758333 | 0.860893 | 0.7875 | 163 | 0.233333 | 1 | 0 | 1 | 0.679167 | 0 | 2 | 99.7917 | 0.826736 | 0.997917 | target_native |

### By task
| count | exact_set_match | f1 | generation_truncation_rate | hallucinated_count | hallucination_rate | mean_continuation_token_agreement | mean_first_token_kl | mean_first_token_top1_agreement | mean_hallucinated_count | mean_kl32 | missing_count | official_ruler_containment_score | precision | recall | task | variant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 60 | 0.25 | 0.552222 | 0.85 | 118 | 0.75 | 0.436012 | 0.0518674 | 1 | 1.96667 | 0.0622902 | 3 | 95 | 0.444444 | 0.95 | niah_multikey_1 | direct |
| 60 | 0.866667 | 0.950595 | 0.716667 | 1 | 0.0166667 | 0.0743136 | 0.119572 | 0.333333 | 0.0166667 | 0.0998222 | 14 | 94.1667 | 0.9625 | 0.941667 | niah_multiquery | direct |
| 60 | 0.75 | 0.924592 | 0.983333 | 42 | 0.0333333 | 0.331141 | 0.0777634 | 0.866667 | 0.7 | 0.104781 | 19 | 92.0833 | 0.972 | 0.920833 | niah_multivalue | direct |
| 60 | 1 | 1 | 0.483333 | 0 | 0 | 0.270623 | 0.111726 | 1 | 0 | 0.091259 | 0 | 100 | 1 | 1 | niah_single_2 | direct |
| 60 | 0.0833333 | 0.464444 | 1 | 135 | 0.916667 | 0.456653 | 0.0971612 | 0.95 | 2.25 | 0.100325 | 4 | 93.3333 | 0.331944 | 0.933333 | niah_multikey_1 | mapped |
| 60 | 0.9 | 0.985714 | 1 | 0 | 0 | 0.286291 | 0.0863302 | 0.916667 | 0 | 0.135602 | 6 | 97.5 | 1 | 0.975 | niah_multiquery | mapped |
| 60 | 0.833333 | 0.97619 | 0.95 | 0 | 0 | 0.193651 | 0.100462 | 0.716667 | 0 | 0.120632 | 10 | 95.8333 | 1 | 0.958333 | niah_multivalue | mapped |
| 60 | 1 | 1 | 1 | 0 | 0 | 0.426155 | 0.112752 | 1 | 0 | 0.118454 | 0 | 100 | 1 | 1 | niah_single_2 | mapped |
| 60 | 0 | 0 | 0.533333 | 0 | 0 | 0.0278584 | 0.498036 | 1 | 0 | 1.5464 | 60 | 0 | 0 | 0 | niah_multikey_1 | no_context |
| 60 | 0 | 0 | 0.65 | 0 | 0 | 0.0377329 | 0.390009 | 0.133333 | 0 | 2.47872 | 240 | 0 | 0 | 0 | niah_multiquery | no_context |
| 60 | 0 | 0 | 1 | 4 | 0.0666667 | 0.0234801 | 0.492872 | 0.0333333 | 0.0666667 | 2.31939 | 240 | 0 | 0 | 0 | niah_multivalue | no_context |
| 60 | 0 | 0 | 0.683333 | 0 | 0 | 0.036523 | 0.455161 | 1 | 0 | 1.46035 | 60 | 0 | 0 | 0 | niah_single_2 | no_context |
| 60 | 0.716667 | 0.798333 | 0.25 | 40 | 0.283333 | 0.177114 | 0.0629992 | 1 | 0.666667 | 0.0513294 | 5 | 91.6667 | 0.768056 | 0.916667 | niah_multikey_1 | optimized_mapped |
| 60 | 0.866667 | 0.970159 | 0.65 | 0 | 0 | 0.167037 | 0.0877434 | 0.533333 | 0 | 0.0733833 | 11 | 95.4167 | 1 | 0.954167 | niah_multiquery | optimized_mapped |
| 60 | 0.766667 | 0.947984 | 0.966667 | 22 | 0.0333333 | 0.343121 | 0.053477 | 0.9 | 0.366667 | 0.0862197 | 15 | 93.75 | 0.982667 | 0.9375 | niah_multivalue | optimized_mapped |
| 60 | 1 | 1 | 0.366667 | 0 | 0 | 0.180579 | 0.0860187 | 1 | 0 | 0.0727721 | 0 | 100 | 1 | 1 | niah_single_2 | optimized_mapped |
| 60 | 0 | 0 | 1 | 0 | 0 | 0.00559896 | 5.5311 | 0.0166667 | 0 | 10.6109 | 60 | 0 | 0 | 0 | niah_multikey_1 | shuffled_cache |
| 60 | 0 | 0 | 1 | 0 | 0 | 0.0181813 | 6.37089 | 0 | 0 | 10.2134 | 240 | 0 | 0 | 0 | niah_multiquery | shuffled_cache |
| 60 | 0 | 0 | 1 | 0 | 0 | 0.0411884 | 6.307 | 0.0166667 | 0 | 10.0115 | 240 | 0 | 0 | 0 | niah_multivalue | shuffled_cache |
| 60 | 0 | 0 | 0.966667 | 0 | 0 | 0.0147675 | 5.44426 | 0 | 0 | 9.35752 | 60 | 0 | 0 | 0 | niah_single_2 | shuffled_cache |
| 60 | 0.0666667 | 0.448333 | 0.95 | 163 | 0.933333 | 1 | 0 | 1 | 2.71667 | 0 | 0 | 100 | 0.306944 | 1 | niah_multikey_1 | target_native |
| 60 | 0.983333 | 0.997619 | 0.633333 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 99.5833 | 1 | 0.995833 | niah_multiquery | target_native |
| 60 | 0.983333 | 0.997619 | 0.95 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 99.5833 | 1 | 0.995833 | niah_multivalue | target_native |
| 60 | 1 | 1 | 0.616667 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 100 | 1 | 1 | niah_single_2 | target_native |

### By length
| context_length | count | exact_set_match | f1 | generation_truncation_rate | hallucinated_count | hallucination_rate | mean_continuation_token_agreement | mean_first_token_kl | mean_first_token_top1_agreement | mean_hallucinated_count | mean_kl32 | missing_count | official_ruler_containment_score | precision | recall | variant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16384 | 80 | 0.7125 | 0.863538 | 0.625 | 38 | 0.1375 | 0.197309 | 0.107039 | 0.7 | 0.475 | 0.109905 | 25 | 89.375 | 0.875958 | 0.89375 | direct |
| 4096 | 80 | 0.7625 | 0.866964 | 0.8 | 51 | 0.225 | 0.295705 | 0.077152 | 0.85 | 0.6375 | 0.071055 | 1 | 99.6875 | 0.834375 | 0.996875 | direct |
| 8192 | 80 | 0.675 | 0.840055 | 0.85 | 72 | 0.2375 | 0.341053 | 0.0865052 | 0.85 | 0.9 | 0.0876545 | 10 | 96.875 | 0.823875 | 0.96875 | direct |
| 16384 | 80 | 0.7125 | 0.880714 | 1 | 29 | 0.1875 | 0.343601 | 0.143239 | 0.8875 | 0.3625 | 0.146899 | 10 | 95 | 0.86875 | 0.95 | mapped |
| 4096 | 80 | 0.7125 | 0.848393 | 0.975 | 57 | 0.25 | 0.335728 | 0.0619367 | 0.85 | 0.7125 | 0.0921269 | 3 | 99.0625 | 0.815625 | 0.990625 | mapped |
| 8192 | 80 | 0.6875 | 0.840655 | 0.9875 | 49 | 0.25 | 0.342733 | 0.092354 | 0.95 | 0.6125 | 0.117233 | 7 | 95.9375 | 0.814583 | 0.959375 | mapped |
| 16384 | 80 | 0 | 0 | 0.7125 | 2 | 0.025 | 0.033499 | 0.452987 | 0.5625 | 0.025 | 1.90305 | 200 | 0 | 0 | 0 | no_context |
| 4096 | 80 | 0 | 0 | 0.7375 | 1 | 0.0125 | 0.0284325 | 0.459505 | 0.55 | 0.0125 | 1.95899 | 200 | 0 | 0 | 0 | no_context |
| 8192 | 80 | 0 | 0 | 0.7 | 1 | 0.0125 | 0.0322642 | 0.464567 | 0.5125 | 0.0125 | 1.99161 | 200 | 0 | 0 | 0 | no_context |
| 16384 | 80 | 0.7875 | 0.912004 | 0.4625 | 8 | 0.0875 | 0.166784 | 0.0976325 | 0.725 | 0.1 | 0.0868609 | 15 | 90.625 | 0.926667 | 0.90625 | optimized_mapped |
| 4096 | 80 | 0.8625 | 0.928929 | 0.55 | 24 | 0.1 | 0.212575 | 0.0586448 | 0.8875 | 0.3 | 0.0535523 | 5 | 98.4375 | 0.925 | 0.984375 | optimized_mapped |
| 8192 | 80 | 0.8625 | 0.946424 | 0.6625 | 30 | 0.05 | 0.27153 | 0.0614014 | 0.9625 | 0.375 | 0.0723652 | 11 | 96.5625 | 0.961375 | 0.965625 | optimized_mapped |
| 16384 | 80 | 0 | 0 | 0.975 | 0 | 0 | 0.0186275 | 6.26289 | 0 | 0 | 9.96878 | 200 | 0 | 0 | 0 | shuffled_cache |
| 4096 | 80 | 0 | 0 | 1 | 0 | 0 | 0.0157209 | 5.87712 | 0.0125 | 0 | 10.2713 | 200 | 0 | 0 | 0 | shuffled_cache |
| 8192 | 80 | 0 | 0 | 1 | 0 | 0 | 0.0254538 | 5.59992 | 0.0125 | 0 | 9.90488 | 200 | 0 | 0 | 0 | shuffled_cache |
| 16384 | 80 | 0.7625 | 0.868214 | 0.625 | 50 | 0.225 | 1 | 0 | 1 | 0.625 | 0 | 1 | 99.6875 | 0.835417 | 0.996875 | target_native |
| 4096 | 80 | 0.7375 | 0.848214 | 0.9125 | 60 | 0.25 | 1 | 0 | 1 | 0.75 | 0 | 1 | 99.6875 | 0.8125 | 0.996875 | target_native |
| 8192 | 80 | 0.775 | 0.86625 | 0.825 | 53 | 0.225 | 1 | 0 | 1 | 0.6625 | 0 | 0 | 100 | 0.832292 | 1 | target_native |

### By task and length
| context_length | count | exact_set_match | f1 | generation_truncation_rate | hallucinated_count | hallucination_rate | mean_continuation_token_agreement | mean_first_token_kl | mean_first_token_top1_agreement | mean_hallucinated_count | mean_kl32 | missing_count | official_ruler_containment_score | precision | recall | task | variant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16384 | 20 | 0.55 | 0.706667 | 0.6 | 16 | 0.45 | 0.164546 | 0.067261 | 1 | 0.8 | 0.098892 | 3 | 85 | 0.658333 | 0.85 | niah_multikey_1 | direct |
| 4096 | 20 | 0.1 | 0.475 | 1 | 51 | 0.9 | 0.535937 | 0.0451167 | 1 | 2.55 | 0.0365168 | 0 | 100 | 0.3375 | 1 | niah_multikey_1 | direct |
| 8192 | 20 | 0.1 | 0.475 | 0.95 | 51 | 0.9 | 0.607552 | 0.0432244 | 1 | 2.55 | 0.0514617 | 0 | 100 | 0.3375 | 1 | niah_multikey_1 | direct |
| 16384 | 20 | 0.65 | 0.858929 | 0.6 | 1 | 0.05 | 0.0511261 | 0.111487 | 0.1 | 0.05 | 0.121532 | 13 | 83.75 | 0.8875 | 0.8375 | niah_multiquery | direct |
| 4096 | 20 | 1 | 1 | 0.7 | 0 | 0 | 0.0742656 | 0.120753 | 0.4 | 0 | 0.086743 | 0 | 100 | 1 | 1 | niah_multiquery | direct |
| 8192 | 20 | 0.95 | 0.992857 | 0.85 | 0 | 0 | 0.0975491 | 0.126476 | 0.5 | 0 | 0.0911912 | 1 | 98.75 | 1 | 0.9875 | niah_multiquery | direct |
| 16384 | 20 | 0.65 | 0.888555 | 1 | 21 | 0.05 | 0.313645 | 0.0826759 | 0.7 | 1.05 | 0.104793 | 9 | 88.75 | 0.958 | 0.8875 | niah_multivalue | direct |
| 4096 | 20 | 0.95 | 0.992857 | 0.95 | 0 | 0 | 0.312983 | 0.0648999 | 1 | 0 | 0.0963614 | 1 | 98.75 | 1 | 0.9875 | niah_multivalue | direct |
| 8192 | 20 | 0.65 | 0.892365 | 1 | 21 | 0.05 | 0.366797 | 0.0857143 | 0.9 | 1.05 | 0.113188 | 9 | 88.75 | 0.958 | 0.8875 | niah_multivalue | direct |
| 16384 | 20 | 1 | 1 | 0.3 | 0 | 0 | 0.259921 | 0.166733 | 1 | 0 | 0.114402 | 0 | 100 | 1 | 1 | niah_single_2 | direct |
| 4096 | 20 | 1 | 1 | 0.55 | 0 | 0 | 0.259633 | 0.0778384 | 1 | 0 | 0.0645986 | 0 | 100 | 1 | 1 | niah_single_2 | direct |
| 8192 | 20 | 1 | 1 | 0.6 | 0 | 0 | 0.292315 | 0.0906059 | 1 | 0 | 0.0947768 | 0 | 100 | 1 | 1 | niah_single_2 | direct |
| 16384 | 20 | 0.25 | 0.58 | 1 | 29 | 0.75 | 0.369048 | 0.131756 | 1 | 1.45 | 0.13636 | 2 | 90 | 0.475 | 0.9 | niah_multikey_1 | mapped |
| 4096 | 20 | 0 | 0.415 | 1 | 57 | 1 | 0.476953 | 0.0751788 | 0.9 | 2.85 | 0.0670276 | 0 | 100 | 0.2625 | 1 | niah_multikey_1 | mapped |
| 8192 | 20 | 0 | 0.398333 | 1 | 49 | 1 | 0.523958 | 0.0845489 | 0.95 | 2.45 | 0.0975879 | 2 | 90 | 0.258333 | 0.9 | niah_multikey_1 | mapped |
| 16384 | 20 | 0.9 | 0.985714 | 1 | 0 | 0 | 0.483411 | 0.133723 | 1 | 0 | 0.160876 | 2 | 97.5 | 1 | 0.975 | niah_multiquery | mapped |
| 4096 | 20 | 0.95 | 0.992857 | 1 | 0 | 0 | 0.164062 | 0.0487437 | 0.75 | 0 | 0.105981 | 1 | 98.75 | 1 | 0.9875 | niah_multiquery | mapped |
| 8192 | 20 | 0.85 | 0.978571 | 1 | 0 | 0 | 0.211399 | 0.0765235 | 1 | 0 | 0.139948 | 3 | 96.25 | 1 | 0.9625 | niah_multiquery | mapped |
| 16384 | 20 | 0.7 | 0.957143 | 1 | 0 | 0 | 0.214062 | 0.133752 | 0.55 | 0 | 0.146175 | 6 | 92.5 | 1 | 0.925 | niah_multivalue | mapped |
| 4096 | 20 | 0.9 | 0.985714 | 0.9 | 0 | 0 | 0.153999 | 0.0575104 | 0.75 | 0 | 0.103544 | 2 | 97.5 | 1 | 0.975 | niah_multivalue | mapped |
| 8192 | 20 | 0.9 | 0.985714 | 0.95 | 0 | 0 | 0.212891 | 0.110125 | 0.85 | 0 | 0.112177 | 2 | 97.5 | 1 | 0.975 | niah_multivalue | mapped |
| 16384 | 20 | 1 | 1 | 1 | 0 | 0 | 0.307882 | 0.173724 | 1 | 0 | 0.144187 | 0 | 100 | 1 | 1 | niah_single_2 | mapped |
| 4096 | 20 | 1 | 1 | 1 | 0 | 0 | 0.547897 | 0.0663139 | 1 | 0 | 0.0919552 | 0 | 100 | 1 | 1 | niah_single_2 | mapped |
| 8192 | 20 | 1 | 1 | 1 | 0 | 0 | 0.422685 | 0.0982185 | 1 | 0 | 0.11922 | 0 | 100 | 1 | 1 | niah_single_2 | mapped |
| 16384 | 20 | 0 | 0 | 0.5 | 0 | 0 | 0.0244606 | 0.480751 | 1 | 0 | 1.56267 | 20 | 0 | 0 | 0 | niah_multikey_1 | no_context |
| 4096 | 20 | 0 | 0 | 0.6 | 0 | 0 | 0.03125 | 0.512503 | 1 | 0 | 1.47017 | 20 | 0 | 0 | 0 | niah_multikey_1 | no_context |
| 8192 | 20 | 0 | 0 | 0.5 | 0 | 0 | 0.0278646 | 0.500856 | 1 | 0 | 1.60637 | 20 | 0 | 0 | 0 | niah_multikey_1 | no_context |
| 16384 | 20 | 0 | 0 | 0.7 | 0 | 0 | 0.0619932 | 0.374584 | 0.2 | 0 | 2.51655 | 80 | 0 | 0 | 0 | niah_multiquery | no_context |
| 4096 | 20 | 0 | 0 | 0.65 | 0 | 0 | 0.0279219 | 0.402003 | 0.15 | 0 | 2.51787 | 80 | 0 | 0 | 0 | niah_multiquery | no_context |
| 8192 | 20 | 0 | 0 | 0.6 | 0 | 0 | 0.0232834 | 0.393441 | 0.05 | 0 | 2.40174 | 80 | 0 | 0 | 0 | niah_multiquery | no_context |
| 16384 | 20 | 0 | 0 | 1 | 2 | 0.1 | 0.0285156 | 0.490881 | 0.05 | 0.1 | 2.23192 | 80 | 0 | 0 | 0 | niah_multivalue | no_context |
| 4096 | 20 | 0 | 0 | 1 | 1 | 0.05 | 0.0192685 | 0.467809 | 0.05 | 0.05 | 2.41321 | 80 | 0 | 0 | 0 | niah_multivalue | no_context |
| 8192 | 20 | 0 | 0 | 1 | 1 | 0.05 | 0.0226562 | 0.519926 | 0 | 0.05 | 2.31305 | 80 | 0 | 0 | 0 | niah_multivalue | no_context |
| 16384 | 20 | 0 | 0 | 0.65 | 0 | 0 | 0.0190268 | 0.465731 | 1 | 0 | 1.30105 | 20 | 0 | 0 | 0 | niah_single_2 | no_context |
| 4096 | 20 | 0 | 0 | 0.7 | 0 | 0 | 0.0352896 | 0.455704 | 1 | 0 | 1.43472 | 20 | 0 | 0 | 0 | niah_single_2 | no_context |
| 8192 | 20 | 0 | 0 | 0.7 | 0 | 0 | 0.0552526 | 0.444047 | 1 | 0 | 1.64529 | 20 | 0 | 0 | 0 | niah_single_2 | no_context |
| 16384 | 20 | 0.7 | 0.725 | 0.2 | 7 | 0.3 | 0.0543899 | 0.0786193 | 1 | 0.35 | 0.0786988 | 5 | 75 | 0.716667 | 0.75 | niah_multikey_1 | optimized_mapped |
| 4096 | 20 | 0.6 | 0.76 | 0.4 | 24 | 0.4 | 0.321875 | 0.0410811 | 1 | 1.2 | 0.0242062 | 0 | 100 | 0.7 | 1 | niah_multikey_1 | optimized_mapped |
| 8192 | 20 | 0.85 | 0.91 | 0.15 | 9 | 0.15 | 0.155078 | 0.0692972 | 1 | 0.45 | 0.051083 | 0 | 100 | 0.8875 | 1 | niah_multikey_1 | optimized_mapped |
| 16384 | 20 | 0.75 | 0.964286 | 0.45 | 0 | 0 | 0.101432 | 0.118293 | 0.1 | 0 | 0.0822272 | 5 | 93.75 | 1 | 0.9375 | niah_multiquery | optimized_mapped |
| 4096 | 20 | 0.9 | 0.962857 | 0.55 | 0 | 0 | 0.135984 | 0.0853496 | 0.65 | 0 | 0.0628886 | 4 | 95 | 1 | 0.95 | niah_multiquery | optimized_mapped |
| 8192 | 20 | 0.95 | 0.983333 | 0.95 | 0 | 0 | 0.263696 | 0.0595878 | 0.85 | 0 | 0.0750342 | 2 | 97.5 | 1 | 0.975 | niah_multiquery | optimized_mapped |
| 16384 | 20 | 0.7 | 0.95873 | 1 | 1 | 0.05 | 0.419113 | 0.0772335 | 0.8 | 0.05 | 0.0920494 | 5 | 93.75 | 0.99 | 0.9375 | niah_multivalue | optimized_mapped |
| 4096 | 20 | 0.95 | 0.992857 | 0.9 | 0 | 0 | 0.237202 | 0.0359787 | 0.9 | 0 | 0.074873 | 1 | 98.75 | 1 | 0.9875 | niah_multivalue | optimized_mapped |
| 8192 | 20 | 0.65 | 0.892365 | 1 | 21 | 0.05 | 0.373047 | 0.0472188 | 1 | 1.05 | 0.0917367 | 9 | 88.75 | 0.958 | 0.8875 | niah_multivalue | optimized_mapped |
| 16384 | 20 | 1 | 1 | 0.2 | 0 | 0 | 0.0921998 | 0.116384 | 1 | 0 | 0.094468 | 0 | 100 | 1 | 1 | niah_single_2 | optimized_mapped |
| 4096 | 20 | 1 | 1 | 0.35 | 0 | 0 | 0.155238 | 0.0721698 | 1 | 0 | 0.0522414 | 0 | 100 | 1 | 1 | niah_single_2 | optimized_mapped |
| 8192 | 20 | 1 | 1 | 0.55 | 0 | 0 | 0.294298 | 0.0695018 | 1 | 0 | 0.0716069 | 0 | 100 | 1 | 1 | niah_single_2 | optimized_mapped |
| 16384 | 20 | 0 | 0 | 1 | 0 | 0 | 0.00703125 | 5.67386 | 0 | 0 | 9.86784 | 20 | 0 | 0 | 0 | niah_multikey_1 | shuffled_cache |
| 4096 | 20 | 0 | 0 | 1 | 0 | 0 | 0.00390625 | 5.82187 | 0 | 0 | 11.1222 | 20 | 0 | 0 | 0 | niah_multikey_1 | shuffled_cache |
| 8192 | 20 | 0 | 0 | 1 | 0 | 0 | 0.00585938 | 5.09757 | 0.05 | 0 | 10.8426 | 20 | 0 | 0 | 0 | niah_multikey_1 | shuffled_cache |
| 16384 | 20 | 0 | 0 | 1 | 0 | 0 | 0.0181758 | 6.40714 | 0 | 0 | 10.6595 | 80 | 0 | 0 | 0 | niah_multiquery | shuffled_cache |
| 4096 | 20 | 0 | 0 | 1 | 0 | 0 | 0.01875 | 6.36629 | 0 | 0 | 10.3109 | 80 | 0 | 0 | 0 | niah_multiquery | shuffled_cache |
| 8192 | 20 | 0 | 0 | 1 | 0 | 0 | 0.0176181 | 6.33925 | 0 | 0 | 9.67 | 80 | 0 | 0 | 0 | niah_multiquery | shuffled_cache |
| 16384 | 20 | 0 | 0 | 1 | 0 | 0 | 0.034375 | 6.46971 | 0 | 0 | 10.2308 | 80 | 0 | 0 | 0 | niah_multivalue | shuffled_cache |
| 4096 | 20 | 0 | 0 | 1 | 0 | 0 | 0.0196591 | 6.56145 | 0.05 | 0 | 10.4405 | 80 | 0 | 0 | 0 | niah_multivalue | shuffled_cache |
| 8192 | 20 | 0 | 0 | 1 | 0 | 0 | 0.0695313 | 5.88983 | 0 | 0 | 9.36315 | 80 | 0 | 0 | 0 | niah_multivalue | shuffled_cache |
| 16384 | 20 | 0 | 0 | 0.9 | 0 | 0 | 0.0149281 | 6.50084 | 0 | 0 | 9.11704 | 20 | 0 | 0 | 0 | niah_single_2 | shuffled_cache |
| 4096 | 20 | 0 | 0 | 1 | 0 | 0 | 0.0205681 | 4.75888 | 0 | 0 | 9.21175 | 20 | 0 | 0 | 0 | niah_single_2 | shuffled_cache |
| 8192 | 20 | 0 | 0 | 1 | 0 | 0 | 0.00880644 | 5.07305 | 0 | 0 | 9.74377 | 20 | 0 | 0 | 0 | niah_single_2 | shuffled_cache |
| 16384 | 20 | 0.1 | 0.48 | 0.9 | 50 | 0.9 | 1 | 0 | 1 | 2.5 | 0 | 0 | 100 | 0.341667 | 1 | niah_multikey_1 | target_native |
| 4096 | 20 | 0 | 0.4 | 1 | 60 | 1 | 1 | 0 | 1 | 3 | 0 | 0 | 100 | 0.25 | 1 | niah_multikey_1 | target_native |
| 8192 | 20 | 0.1 | 0.465 | 0.95 | 53 | 0.9 | 1 | 0 | 1 | 2.65 | 0 | 0 | 100 | 0.329167 | 1 | niah_multikey_1 | target_native |
| 16384 | 20 | 0.95 | 0.992857 | 0.1 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 98.75 | 1 | 0.9875 | niah_multiquery | target_native |
| 4096 | 20 | 1 | 1 | 0.95 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 100 | 1 | 1 | niah_multiquery | target_native |
| 8192 | 20 | 1 | 1 | 0.85 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 100 | 1 | 1 | niah_multiquery | target_native |
| 16384 | 20 | 1 | 1 | 0.9 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 100 | 1 | 1 | niah_multivalue | target_native |
| 4096 | 20 | 0.95 | 0.992857 | 0.95 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 98.75 | 1 | 0.9875 | niah_multivalue | target_native |
| 8192 | 20 | 1 | 1 | 1 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 100 | 1 | 1 | niah_multivalue | target_native |
| 16384 | 20 | 1 | 1 | 0.6 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 100 | 1 | 1 | niah_single_2 | target_native |
| 4096 | 20 | 1 | 1 | 0.75 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 100 | 1 | 1 | niah_single_2 | target_native |
| 8192 | 20 | 1 | 1 | 0.5 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 100 | 1 | 1 | niah_single_2 | target_native |

### By position
| count | exact_set_match | f1 | generation_truncation_rate | hallucinated_count | hallucination_rate | mean_continuation_token_agreement | mean_first_token_kl | mean_first_token_top1_agreement | mean_hallucinated_count | mean_kl32 | missing_count | official_ruler_containment_score | position_bin | precision | recall | variant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 126 | 0.761905 | 0.891985 | 0.81746 | 59 | 0.119048 | 0.254259 | 0.0846208 | 0.722222 | 0.468254 | 0.0873788 | 26 | 94.8413 | early | 0.896772 | 0.948413 | direct |
| 123 | 0.756098 | 0.886309 | 0.756098 | 79 | 0.138211 | 0.226957 | 0.102421 | 0.764228 | 0.642276 | 0.101704 | 22 | 94.3089 | late | 0.888103 | 0.943089 | direct |
| 132 | 0.719697 | 0.873209 | 0.80303 | 87 | 0.151515 | 0.265823 | 0.0928997 | 0.727273 | 0.659091 | 0.0940606 | 30 | 93.75 | middle | 0.876793 | 0.9375 | direct |
| 126 | 0.769841 | 0.906311 | 0.984127 | 49 | 0.142857 | 0.309353 | 0.0870823 | 0.904762 | 0.388889 | 0.118894 | 11 | 97.8175 | early | 0.896825 | 0.978175 | mapped |
| 123 | 0.747967 | 0.900697 | 0.97561 | 44 | 0.154472 | 0.304511 | 0.108932 | 0.853659 | 0.357724 | 0.124281 | 13 | 96.748 | late | 0.891599 | 0.96748 | mapped |
| 132 | 0.765152 | 0.899567 | 0.992424 | 42 | 0.136364 | 0.299204 | 0.0943495 | 0.825758 | 0.318182 | 0.124715 | 16 | 95.2652 | middle | 0.895833 | 0.952652 | mapped |
| 126 | 0 | 0 | 0.714286 | 1 | 0.00793651 | 0.0353623 | 0.45249 | 0.380952 | 0.00793651 | 2.20342 | 381 | 0 | early | 0 | 0 | no_context |
| 123 | 0 | 0 | 0.845528 | 3 | 0.0243902 | 0.0342369 | 0.456691 | 0.414634 | 0.0243902 | 2.0603 | 366 | 0 | late | 0 | 0 | no_context |
| 132 | 0 | 0 | 0.75 | 4 | 0.030303 | 0.0246712 | 0.45008 | 0.310606 | 0.030303 | 2.07642 | 417 | 0 | middle | 0 | 0 | no_context |
| 126 | 0.825397 | 0.94874 | 0.650794 | 10 | 0.0396825 | 0.232972 | 0.0654155 | 0.801587 | 0.0793651 | 0.0704696 | 24 | 94.6429 | early | 0.97328 | 0.946429 | optimized_mapped |
| 123 | 0.796748 | 0.914928 | 0.674797 | 46 | 0.097561 | 0.223706 | 0.079678 | 0.804878 | 0.373984 | 0.0772412 | 19 | 94.3089 | late | 0.924472 | 0.943089 | optimized_mapped |
| 132 | 0.871212 | 0.95969 | 0.651515 | 29 | 0.0378788 | 0.229368 | 0.0709934 | 0.818182 | 0.219697 | 0.0753033 | 16 | 96.4015 | middle | 0.973182 | 0.964015 | optimized_mapped |
| 126 | 0 | 0 | 1 | 0 | 0 | 0.0245436 | 5.96203 | 0.015873 | 0 | 9.9278 | 381 | 0 | early | 0 | 0 | shuffled_cache |
| 123 | 0 | 0 | 0.99187 | 0 | 0 | 0.0182505 | 6.16509 | 0.00813008 | 0 | 10.1929 | 366 | 0 | late | 0 | 0 | shuffled_cache |
| 132 | 0 | 0 | 0.992424 | 0 | 0 | 0.0253464 | 6.15367 | 0 | 0 | 9.97116 | 417 | 0 | middle | 0 | 0 | shuffled_cache |
| 126 | 0.849206 | 0.919161 | 0.753968 | 48 | 0.134921 | 1 | 0 | 1 | 0.380952 | 0 | 2 | 99.6032 | early | 0.900794 | 0.996032 | target_native |
| 123 | 0.829268 | 0.902904 | 0.780488 | 58 | 0.162602 | 1 | 0 | 1 | 0.471545 | 0 | 1 | 99.7967 | late | 0.879404 | 0.997967 | target_native |
| 132 | 0.840909 | 0.911472 | 0.833333 | 57 | 0.143939 | 1 | 0 | 1 | 0.431818 | 0 | 2 | 99.6212 | middle | 0.892045 | 0.996212 | target_native |

### By task and position
| count | exact_set_match | f1 | generation_truncation_rate | hallucinated_count | hallucination_rate | mean_continuation_token_agreement | mean_first_token_kl | mean_first_token_top1_agreement | mean_hallucinated_count | mean_kl32 | missing_count | official_ruler_containment_score | position_bin | precision | recall | task | variant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 0.3 | 0.6 | 0.95 | 38 | 0.7 | 0.330432 | 0.0525988 | 1 | 1.9 | 0.0465887 | 0 | 100 | early | 0.491667 | 1 | niah_multikey_1 | direct |
| 21 | 0.333333 | 0.571429 | 0.714286 | 36 | 0.666667 | 0.409474 | 0.0557534 | 1 | 1.71429 | 0.0801484 | 2 | 90.4762 | late | 0.484127 | 0.904762 | niah_multikey_1 | direct |
| 19 | 0.105263 | 0.480702 | 0.894737 | 44 | 0.894737 | 0.57648 | 0.0468023 | 1 | 2.31579 | 0.0590801 | 1 | 94.7368 | middle | 0.350877 | 0.947368 | niah_multikey_1 | direct |
| 44 | 0.863636 | 0.941558 | 0.75 | 0 | 0 | 0.0767055 | 0.114782 | 0.295455 | 0 | 0.0949187 | 12 | 93.1818 | early | 0.954545 | 0.931818 | niah_multiquery | direct |
| 39 | 0.871795 | 0.95696 | 0.666667 | 1 | 0.025641 | 0.0853611 | 0.126137 | 0.384615 | 0.025641 | 0.104378 | 8 | 94.8718 | late | 0.967949 | 0.948718 | niah_multiquery | direct |
| 45 | 0.844444 | 0.937302 | 0.711111 | 1 | 0.0222222 | 0.0770501 | 0.120539 | 0.377778 | 0.0222222 | 0.0983033 | 13 | 92.7778 | middle | 0.95 | 0.927778 | niah_multiquery | direct |
| 41 | 0.756098 | 0.925892 | 0.97561 | 21 | 0.0243902 | 0.339412 | 0.0722677 | 0.902439 | 0.512195 | 0.10433 | 14 | 91.4634 | early | 0.979512 | 0.914634 | niah_multivalue | direct |
| 42 | 0.738095 | 0.9213 | 1 | 42 | 0.047619 | 0.279793 | 0.0820673 | 0.880952 | 1 | 0.109241 | 12 | 92.8571 | late | 0.96 | 0.928571 | niah_multivalue | direct |
| 50 | 0.74 | 0.919034 | 0.98 | 42 | 0.04 | 0.336083 | 0.0780679 | 0.84 | 0.84 | 0.103717 | 16 | 92 | middle | 0.9664 | 0.92 | niah_multivalue | direct |
| 21 | 1 | 1 | 0.52381 | 0 | 0 | 0.387476 | 0.0760399 | 1 | 0 | 0.0773324 | 0 | 100 | early | 1 | 1 | niah_single_2 | direct |
| 21 | 1 | 1 | 0.47619 | 0 | 0 | 0.201729 | 0.145753 | 1 | 0 | 0.103219 | 0 | 100 | late | 1 | 1 | niah_single_2 | direct |
| 18 | 1 | 1 | 0.444444 | 0 | 0 | 0.214671 | 0.11366 | 1 | 0 | 0.0935533 | 0 | 100 | middle | 1 | 1 | niah_single_2 | direct |
| 20 | 0.1 | 0.488333 | 1 | 49 | 0.9 | 0.447954 | 0.0927114 | 1 | 2.45 | 0.0939802 | 0 | 100 | early | 0.35 | 1 | niah_multikey_1 | mapped |
| 21 | 0.0952381 | 0.5 | 1 | 44 | 0.904762 | 0.418651 | 0.103657 | 0.952381 | 2.09524 | 0.10295 | 1 | 95.2381 | late | 0.365079 | 0.952381 | niah_multikey_1 | mapped |
| 19 | 0.0526316 | 0.4 | 1 | 42 | 0.947368 | 0.507812 | 0.0946661 | 0.894737 | 2.21053 | 0.104103 | 3 | 84.2105 | middle | 0.276316 | 0.842105 | niah_multikey_1 | mapped |
| 44 | 0.863636 | 0.980519 | 1 | 0 | 0 | 0.313145 | 0.0821285 | 0.931818 | 0 | 0.129582 | 6 | 96.5909 | early | 1 | 0.965909 | niah_multiquery | mapped |
| 39 | 0.871795 | 0.981685 | 1 | 0 | 0 | 0.272302 | 0.0962208 | 0.897436 | 0 | 0.147052 | 5 | 96.7949 | late | 1 | 0.967949 | niah_multiquery | mapped |
| 45 | 0.888889 | 0.984127 | 1 | 0 | 0 | 0.281846 | 0.0801654 | 0.911111 | 0 | 0.134411 | 5 | 97.2222 | middle | 1 | 0.972222 | niah_multiquery | mapped |
| 41 | 0.878049 | 0.982578 | 0.95122 | 0 | 0 | 0.226036 | 0.0847667 | 0.780488 | 0 | 0.116167 | 5 | 96.9512 | early | 1 | 0.969512 | niah_multivalue | mapped |
| 42 | 0.833333 | 0.97619 | 0.928571 | 0 | 0 | 0.148481 | 0.106034 | 0.690476 | 0 | 0.123577 | 7 | 95.8333 | late | 1 | 0.958333 | niah_multivalue | mapped |
| 50 | 0.84 | 0.977143 | 0.98 | 0 | 0 | 0.2075 | 0.106555 | 0.66 | 0 | 0.123293 | 8 | 96 | middle | 1 | 0.96 | niah_multivalue | mapped |
| 21 | 1 | 1 | 1 | 0 | 0 | 0.332077 | 0.0966215 | 1 | 0 | 0.125549 | 0 | 100 | early | 1 | 1 | niah_single_2 | mapped |
| 21 | 1 | 1 | 1 | 0 | 0 | 0.562247 | 0.143609 | 1 | 0 | 0.104732 | 0 | 100 | late | 1 | 1 | niah_single_2 | mapped |
| 18 | 1 | 1 | 1 | 0 | 0 | 0.377138 | 0.0955724 | 1 | 0 | 0.126185 | 0 | 100 | middle | 1 | 1 | niah_single_2 | mapped |
| 20 | 0 | 0 | 0.5 | 0 | 0 | 0.0217262 | 0.494907 | 1 | 0 | 1.68803 | 20 | 0 | early | 0 | 0 | niah_multikey_1 | no_context |
| 21 | 0 | 0 | 0.619048 | 0 | 0 | 0.0455109 | 0.515839 | 1 | 0 | 1.52125 | 21 | 0 | late | 0 | 0 | niah_multikey_1 | no_context |
| 19 | 0 | 0 | 0.473684 | 0 | 0 | 0.0148026 | 0.481654 | 1 | 0 | 1.42512 | 19 | 0 | middle | 0 | 0 | niah_multikey_1 | no_context |
| 44 | 0 | 0 | 0.636364 | 0 | 0 | 0.043366 | 0.390207 | 0.159091 | 0 | 2.4872 | 176 | 0 | early | 0 | 0 | niah_multiquery | no_context |
| 39 | 0 | 0 | 0.717949 | 0 | 0 | 0.0425606 | 0.381675 | 0.179487 | 0 | 2.47021 | 156 | 0 | late | 0 | 0 | niah_multiquery | no_context |
| 45 | 0 | 0 | 0.688889 | 0 | 0 | 0.0297549 | 0.401895 | 0.0444444 | 0 | 2.45335 | 180 | 0 | middle | 0 | 0 | niah_multiquery | no_context |
| 41 | 0 | 0 | 1 | 1 | 0.0243902 | 0.0229282 | 0.499069 | 0 | 0.0243902 | 2.342 | 164 | 0 | early | 0 | 0 | niah_multivalue | no_context |
| 42 | 0 | 0 | 1 | 3 | 0.0714286 | 0.0227543 | 0.48996 | 0.047619 | 0.0714286 | 2.32269 | 168 | 0 | late | 0 | 0 | niah_multivalue | no_context |
| 50 | 0 | 0 | 1 | 4 | 0.08 | 0.0251563 | 0.484512 | 0.04 | 0.08 | 2.29958 | 200 | 0 | middle | 0 | 0 | niah_multivalue | no_context |
| 21 | 0 | 0 | 0.52381 | 0 | 0 | 0.0558552 | 0.451651 | 1 | 0 | 1.82911 | 21 | 0 | early | 0 | 0 | niah_single_2 | no_context |
| 21 | 0 | 0 | 1 | 0 | 0 | 0.0304695 | 0.47032 | 1 | 0 | 1.3133 | 21 | 0 | late | 0 | 0 | niah_single_2 | no_context |
| 18 | 0 | 0 | 0.5 | 0 | 0 | 0.0210311 | 0.44157 | 1 | 0 | 1.20169 | 18 | 0 | middle | 0 | 0 | niah_single_2 | no_context |
| 20 | 0.8 | 0.865 | 0.2 | 9 | 0.2 | 0.118583 | 0.0655492 | 1 | 0.45 | 0.0432002 | 1 | 95 | early | 0.841667 | 0.95 | niah_multikey_1 | optimized_mapped |
| 21 | 0.52381 | 0.657143 | 0.428571 | 24 | 0.47619 | 0.276662 | 0.0608143 | 1 | 1.14286 | 0.0549373 | 3 | 85.7143 | late | 0.607143 | 0.857143 | niah_multikey_1 | optimized_mapped |
| 19 | 0.842105 | 0.884211 | 0.105263 | 7 | 0.157895 | 0.128701 | 0.06273 | 1 | 0.368421 | 0.0558986 | 1 | 94.7368 | middle | 0.868421 | 0.947368 | niah_multikey_1 | optimized_mapped |
| 44 | 0.840909 | 0.962554 | 0.704545 | 0 | 0 | 0.179639 | 0.0814305 | 0.522727 | 0 | 0.0735476 | 10 | 94.3182 | early | 1 | 0.943182 | niah_multiquery | optimized_mapped |
| 39 | 0.871795 | 0.976801 | 0.641026 | 0 | 0 | 0.139159 | 0.101453 | 0.487179 | 0 | 0.0759689 | 6 | 96.1538 | late | 1 | 0.961538 | niah_multiquery | optimized_mapped |
| 45 | 0.911111 | 0.983069 | 0.644444 | 0 | 0 | 0.193747 | 0.0835816 | 0.6 | 0 | 0.07134 | 5 | 97.2222 | middle | 1 | 0.972222 | niah_multiquery | optimized_mapped |
| 41 | 0.731707 | 0.948509 | 0.95122 | 1 | 0.0243902 | 0.348559 | 0.0467685 | 0.902439 | 0.0243902 | 0.0835648 | 13 | 92.0732 | early | 0.995122 | 0.920732 | niah_multivalue | optimized_mapped |
| 42 | 0.761905 | 0.943832 | 1 | 22 | 0.047619 | 0.282211 | 0.057039 | 0.904762 | 0.52381 | 0.0893657 | 10 | 94.0476 | late | 0.975238 | 0.940476 | niah_multivalue | optimized_mapped |
| 50 | 0.8 | 0.952819 | 0.96 | 22 | 0.04 | 0.349833 | 0.0571779 | 0.88 | 0.44 | 0.0857019 | 10 | 95 | middle | 0.9792 | 0.95 | niah_multivalue | optimized_mapped |
| 21 | 1 | 1 | 0.380952 | 0 | 0 | 0.22799 | 0.0681387 | 1 | 0 | 0.0644246 | 0 | 100 | early | 1 | 1 | niah_single_2 | optimized_mapped |
| 21 | 1 | 1 | 0.333333 | 0 | 0 | 0.210755 | 0.103381 | 1 | 0 | 0.0776589 | 0 | 100 | late | 1 | 1 | niah_single_2 | optimized_mapped |
| 18 | 1 | 1 | 0.388889 | 0 | 0 | 0.0900595 | 0.0866221 | 1 | 0 | 0.0768095 | 0 | 100 | middle | 1 | 1 | niah_single_2 | optimized_mapped |
| 20 | 0 | 0 | 1 | 0 | 0 | 0.00898437 | 5.66781 | 0.05 | 0 | 9.48237 | 20 | 0 | early | 0 | 0 | niah_multikey_1 | shuffled_cache |
| 21 | 0 | 0 | 1 | 0 | 0 | 0.00372024 | 5.24336 | 0 | 0 | 11.4336 | 21 | 0 | late | 0 | 0 | niah_multikey_1 | shuffled_cache |
| 19 | 0 | 0 | 1 | 0 | 0 | 0.00411184 | 5.70521 | 0 | 0 | 10.8894 | 19 | 0 | middle | 0 | 0 | niah_multikey_1 | shuffled_cache |
| 44 | 0 | 0 | 1 | 0 | 0 | 0.0168107 | 6.16986 | 0 | 0 | 10.2687 | 176 | 0 | early | 0 | 0 | niah_multiquery | shuffled_cache |
| 39 | 0 | 0 | 1 | 0 | 0 | 0.0154347 | 6.43927 | 0 | 0 | 9.99218 | 156 | 0 | late | 0 | 0 | niah_multiquery | shuffled_cache |
| 45 | 0 | 0 | 1 | 0 | 0 | 0.0212904 | 6.3703 | 0 | 0 | 9.99856 | 180 | 0 | middle | 0 | 0 | niah_multiquery | shuffled_cache |
| 41 | 0 | 0 | 1 | 0 | 0 | 0.0417925 | 6.28323 | 0.0243902 | 0 | 10.1158 | 164 | 0 | early | 0 | 0 | niah_multivalue | shuffled_cache |
| 42 | 0 | 0 | 1 | 0 | 0 | 0.0316829 | 6.54001 | 0.0238095 | 0 | 9.933 | 168 | 0 | late | 0 | 0 | niah_multivalue | shuffled_cache |
| 50 | 0 | 0 | 1 | 0 | 0 | 0.0423437 | 6.43444 | 0 | 0 | 9.98657 | 200 | 0 | middle | 0 | 0 | niah_multivalue | shuffled_cache |
| 21 | 0 | 0 | 1 | 0 | 0 | 0.021888 | 5.17969 | 0 | 0 | 9.27071 | 21 | 0 | early | 0 | 0 | niah_single_2 | shuffled_cache |
| 21 | 0 | 0 | 0.952381 | 0 | 0 | 0.0111455 | 5.82776 | 0 | 0 | 9.84453 | 21 | 0 | late | 0 | 0 | niah_single_2 | shuffled_cache |
| 18 | 0 | 0 | 0.944444 | 0 | 0 | 0.0106861 | 5.30551 | 0 | 0 | 8.89061 | 18 | 0 | middle | 0 | 0 | niah_single_2 | shuffled_cache |
| 20 | 0.15 | 0.505 | 0.9 | 48 | 0.85 | 1 | 0 | 1 | 2.4 | 0 | 0 | 100 | early | 0.375 | 1 | niah_multikey_1 | target_native |
| 21 | 0.047619 | 0.438095 | 0.952381 | 58 | 0.952381 | 1 | 0 | 1 | 2.7619 | 0 | 0 | 100 | late | 0.293651 | 1 | niah_multikey_1 | target_native |
| 19 | 0 | 0.4 | 1 | 57 | 1 | 1 | 0 | 1 | 3 | 0 | 0 | 100 | middle | 0.25 | 1 | niah_multikey_1 | target_native |
| 44 | 0.977273 | 0.996753 | 0.613636 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 99.4318 | early | 1 | 0.994318 | niah_multiquery | target_native |
| 39 | 0.974359 | 0.996337 | 0.615385 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 99.359 | late | 1 | 0.99359 | niah_multiquery | target_native |
| 45 | 0.977778 | 0.996825 | 0.666667 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 99.4444 | middle | 1 | 0.994444 | niah_multiquery | target_native |
| 41 | 0.97561 | 0.996516 | 0.95122 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 99.3902 | early | 1 | 0.993902 | niah_multivalue | target_native |
| 42 | 1 | 1 | 0.928571 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 100 | late | 1 | 1 | niah_multivalue | target_native |
| 50 | 0.98 | 0.997143 | 0.96 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 1 | 99.5 | middle | 1 | 0.995 | niah_multivalue | target_native |
| 21 | 1 | 1 | 0.52381 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 100 | early | 1 | 1 | niah_single_2 | target_native |
| 21 | 1 | 1 | 0.619048 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 100 | late | 1 | 1 | niah_single_2 | target_native |
| 18 | 1 | 1 | 0.722222 | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 100 | middle | 1 | 1 | niah_single_2 | target_native |

### Native deltas and CIs
| floor_normalized_retention | native_delta | native_ratio | paired_f1_delta_bootstrap_95ci | variant |
|---|---|---|---|---|
| 0.995307 | -0.00404044 | 0.995307 | `[-0.03232416529830324, 0.021268472906403938]` | direct |
| 0.994999 | -0.00430556 | 0.994999 | `[-0.019047619047619053, 0.010654761904761898]` | mapped |
| 0 | -0.860893 | 0 | `[-0.8910714285714286, -0.8285714285714286]` | no_context |
| 1.07925 | 0.0682261 | 1.07925 | `[0.034648102536033565, 0.1060978835978836]` | optimized_mapped |
| 0 | -0.860893 | 0 | `[-0.8910714285714286, -0.8285714285714286]` | shuffled_cache |
| 1 | 0 | 1 | `[0.0, 0.0]` | target_native |

### Representative optimized successes
| case_id | task | context_length | position_bins | f1 | precision | recall | exact_set_match | hallucinated_count | missing_count | predicted_answer_atoms |
|---|---|---|---|---|---|---|---|---|---|---|
| niah_multikey_1-4096-00000 | niah_multikey_1 | 4096 | `["early"]` | 1 | 1 | 1 | True | 0 | 0 | `["4694634"]` |
| niah_multikey_1-4096-00001 | niah_multikey_1 | 4096 | `["middle"]` | 1 | 1 | 1 | True | 0 | 0 | `["2626229"]` |
| niah_multikey_1-4096-00002 | niah_multikey_1 | 4096 | `["late"]` | 1 | 1 | 1 | True | 0 | 0 | `["2642635"]` |
| niah_multikey_1-4096-00003 | niah_multikey_1 | 4096 | `["early"]` | 1 | 1 | 1 | True | 0 | 0 | `["8633773"]` |
| niah_multikey_1-4096-00005 | niah_multikey_1 | 4096 | `["late"]` | 1 | 1 | 1 | True | 0 | 0 | `["6304573"]` |

### Representative optimized failures
| case_id | task | context_length | position_bins | f1 | precision | recall | exact_set_match | hallucinated_count | missing_count | predicted_answer_atoms |
|---|---|---|---|---|---|---|---|---|---|---|
| niah_multikey_1-4096-00004 | niah_multikey_1 | 4096 | `["late"]` | 0.4 | 0.25 | 1 | False | 3 | 0 | `["2149597", "3011363", "2140194", "4946066"]` |
| niah_multikey_1-4096-00006 | niah_multikey_1 | 4096 | `["middle"]` | 0.4 | 0.25 | 1 | False | 3 | 0 | `["4533779", "3607983", "2936571", "5727085"]` |
| niah_multikey_1-4096-00007 | niah_multikey_1 | 4096 | `["late"]` | 0.4 | 0.25 | 1 | False | 3 | 0 | `["1604451", "1162230", "3500715", "2262382"]` |
| niah_multikey_1-4096-00008 | niah_multikey_1 | 4096 | `["middle"]` | 0.4 | 0.25 | 1 | False | 3 | 0 | `["7907400", "7917152", "4009172", "3726327"]` |
| niah_multikey_1-4096-00010 | niah_multikey_1 | 4096 | `["late"]` | 0.4 | 0.25 | 1 | False | 3 | 0 | `["4188992", "1744682", "8315831", "9722815"]` |

## LongBench pilot

This is a 60-item no-judge pilot, not the full 503-question benchmark.

### Frozen sample composition
| case_count | selection_seed | dataset_revision | category_counts | length_counts |
|---|---|---|---|---|
| 60 | 20260819 | 2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9 | `{"Code Repository Understanding": 6, "Long In-context Learning": 13, "Long Structured Data Understanding": 2, "Long-dialogue History Understanding": 13, "Multi-Document QA": 13, "Single-Document QA": 13}` | `{"medium": 34, "short": 26}` |

### Variants
| variant | accuracy | correct | malformed | malformed_rate | total | truncation_rate |
|---|---|---|---|---|---|---|
| direct | 0.166667 | 10 | 0 | 0 | 60 | 0 |
| mapped | 0.15 | 9 | 0 | 0 | 60 | 0 |
| optimized_mapped | 0.166667 | 10 | 0 | 0 | 60 | 0 |
| target_native | 0.25 | 15 | 0 | 0 | 60 | 0 |

### Category slices
| category | direct | mapped | optimized_mapped | target_native |
|---|---|---|---|---|
| Code Repository Understanding | 0 | 0 | 0 | 0.333333 |
| Long In-context Learning | 0.153846 | 0.153846 | 0.153846 | 0.307692 |
| Long Structured Data Understanding | 0.5 | 0.5 | 0.5 | 0 |
| Long-dialogue History Understanding | 0.153846 | 0.153846 | 0.153846 | 0.153846 |
| Multi-Document QA | 0.307692 | 0.230769 | 0.307692 | 0.153846 |
| Single-Document QA | 0.0769231 | 0.0769231 | 0.0769231 | 0.384615 |

### Length slices
| length | direct | mapped | optimized_mapped | target_native |
|---|---|---|---|---|
| medium | 0.0882353 | 0.0882353 | 0.0882353 | 0.235294 |
| short | 0.269231 | 0.230769 | 0.269231 | 0.269231 |

### Paired CIs and improvements
| mapped_minus_native_bootstrap_ci | optimized_minus_native | optimized_minus_native_bootstrap_ci | improvement_over_direct | improvement_over_mapped |
|---|---|---|---|---|
| `[-0.23333333333333334, 0.03333333333333333]` | -0.0833333 | `[-0.21666666666666667, 0.06666666666666667]` | 0 | 0.0166667 |

### Disagreements
| n | examples |
|---|---|
| 45 | `[{"answers": {"direct": "D", "mapped": "A", "optimized_mapped": "A", "target_native": "B"}, "case_id": "66ebc95f5a08c7b9b35df497", "category": "Single-Document QA", "correct": {"direct": false, "mapped": false, "optimized_mapped": false, "target_native": true}, "expected_answer": "B", "length_bucket": "short"}, {"answers": {"direct": "A", "mapped": "A", "optimized_mapped": "A", "target_native": "C"}, "case_id": "66ebd9895a08c7b9b35e0c7c", "category": "Single-Document QA", "correct": {"direct": false, "mapped": false, "optimized_mapped": false, "target_native": true}, "expected_answer": "C", "length_bucket": "medium"}, {"answers": {"direct": "C", "mapped": "C", "optimized_mapped": "C", "target_native": "A"}, "case_id": "66ed0cb0821e116aacb1e6c1", "category": "Single-Document QA", "correct": {"direct": false, "mapped": false, "optimized_mapped": false, "target_native": true}, "expected_answer": "A", "length_bucket": "medium"}, {"answers": {"direct": "A", "mapped": "A", "optimized_mapped": "A", "target_native": "D"}, "case_id": "66f2b676821e116aacb2b27a", "category": "Single-Document QA", "correct": {"direct": false, "mapped": false, "optimized_mapped": false, "target_native": false}, "expected_answer": "B", "length_bucket": "short"}, {"answers": {"direct": "A", "mapped": "A", "optimized_mapped": "A", "target_native": "B"}, "case_id": "66f53892821e116aacb33225", "category": "Single-Document QA", "correct": {"direct": false, "mapped": false, "optimized_mapped": false, "target_native": true}, "expected_answer": "B", "length_bucket": "medium"}, {"answers": {"direct": "D", "mapped": "A", "optimized_mapped": "D", "target_native": "A"}, "case_id": "66f67c18bb02136c067c21b8", "category": "Single-Document QA", "correct": {"direct": false, "mapped": false, "optimized_mapped": false, "target_native": false}, "expected_answer": "C", "length_bucket": "short"}, {"answers": {"direct": "A", "mapped": "A", "optimized_mapped": "A", "target_native": "D"}, "case_id": "66f95c18bb02136c067c52e1", "category": "Single-Document QA", "correct": {"direct": false, "mapped": false, "optimized_mapped": false, "target_native": false}, "expected_answer": "B", "length_bucket": "medium"}, {"answers": {"direct": "A", "mapped": "A", "optimized_mapped": "A", "target_native": "C"}, "case_id": "670397b5bb02136c067ccec6", "category": "Single-Document QA", "correct": {"direct": false, "mapped": false, "optimized_mapped": false, "target_native": false}, "expected_answer": "B", "length_bucket": "medium"}, {"answers": {"direct": "A", "mapped": "A", "optimized_mapped": "A", "target_native": "D"}, "case_id": "66ec0f7f821e116aacb19dde", "category": "Multi-Document QA", "correct": {"direct": false, "mapped": false, "optimized_mapped": false, "target_native": false}, "expected_answer": "B", "length_bucket": "medium"}, {"answers": {"direct": "A", "mapped": "A", "optimized_mapped": "A", "target_native": "D"}, "case_id": "66efa466821e116aacb23219", "category": "Multi-Document QA", "correct": {"direct": false, "mapped": false, "optimized_mapped": false, "target_native": false}, "expected_answer": "C", "length_bucket": "medium"}]` |

## TTFT, cost, and break-even

Dollar estimates assume **$3.5 per H100-hour**. Measured timing, GPU-seconds, transferred bytes, and memory remain separate from this configurable price assumption.

### TTFT p50/p95/mean, saved, and speedup
| prefix_length | method | p50_ms | p95_ms | mean_ms | saved_ms_vs_target_native_p50 | speedup_vs_target_native_p50 |
|---|---|---|---|---|---|---|
| 128 | direct | 28.6201 | 29.4417 | 28.7576 | -14.7038 | 0.486243 |
| 128 | optimized_mapped | 47.2435 | 51.0606 | 48.0075 | -33.3271 | 0.294566 |
| 128 | ridge_mapped | 51.194 | 55.3822 | 52.059 | -37.2777 | 0.271835 |
| 128 | target_native | 13.9163 | 14.4072 | 13.9874 | 0 | 1 |
| 512 | direct | 30.8109 | 31.2639 | 30.8765 | -10.88 | 0.646879 |
| 512 | optimized_mapped | 49.5732 | 51.1024 | 49.7439 | -29.6423 | 0.40205 |
| 512 | ridge_mapped | 53.7352 | 55.5935 | 53.9279 | -33.8042 | 0.37091 |
| 512 | target_native | 19.9309 | 20.0571 | 19.9438 | 0 | 1 |
| 2048 | direct | 61.0952 | 62.7425 | 61.3212 | 7.12299 | 1.11659 |
| 2048 | optimized_mapped | 79.6403 | 84.0406 | 80.2539 | -11.4221 | 0.856579 |
| 2048 | ridge_mapped | 83.8792 | 85.9301 | 84.281 | -15.661 | 0.813291 |
| 2048 | target_native | 68.2182 | 70.3507 | 68.314 | 0 | 1 |
| 4096 | direct | 110.385 | 111.368 | 110.533 | 28.8824 | 1.26165 |
| 4096 | optimized_mapped | 128.138 | 130.575 | 128.64 | 11.1292 | 1.08685 |
| 4096 | ridge_mapped | 133.203 | 138.266 | 133.889 | 6.06406 | 1.04552 |
| 4096 | target_native | 139.267 | 142.029 | 139.743 | 0 | 1 |
| 8192 | direct | 223.858 | 226.154 | 224.124 | 78.4973 | 1.35066 |
| 8192 | optimized_mapped | 252.51 | 255.194 | 252.783 | 49.8457 | 1.1974 |
| 8192 | ridge_mapped | 257.457 | 258.84 | 257.536 | 44.8985 | 1.17439 |
| 8192 | target_native | 302.355 | 304.32 | 302.128 | 0 | 1 |
| 16384 | direct | 526.019 | 528.925 | 526.474 | 174.499 | 1.33174 |
| 16384 | optimized_mapped | 576.04 | 578.474 | 576.497 | 124.478 | 1.21609 |
| 16384 | ridge_mapped | 588.211 | 590.281 | 588.425 | 112.307 | 1.19093 |
| 16384 | target_native | 700.518 | 703.787 | 700.422 | 0 | 1 |

### Component timings
| prefix_length | component | mean_ms | p50_ms | p95_ms | min_ms | max_ms | std_ms | repetitions | warmups |
|---|---|---|---|---|---|---|---|---|---|
| 128 | injection_target_token | 14.4983 | 14.4108 | 14.9015 | 14.3236 | 15.8809 | 0.29146 | 30 | 10 |
| 128 | optimized_mapped_mapping_only | 18.8305 | 18.6516 | 19.8319 | 18.3323 | 21.0136 | 0.519331 | 30 | 10 |
| 128 | optimized_residual_only | 18.6229 | 18.5974 | 19.1321 | 18.2608 | 19.3175 | 0.243349 | 30 | 10 |
| 128 | ridge_mapping_only | 22.4382 | 22.3609 | 22.6409 | 22.218 | 24.1943 | 0.342835 | 30 | 10 |
| 128 | source_prefill | 13.2002 | 13.1457 | 13.6415 | 13.0166 | 14.2155 | 0.244066 | 30 | 10 |
| 128 | transfer | 0.962784 | 0.961699 | 0.973706 | 0.949555 | 0.975684 | 0.00641459 | 30 | 10 |
| 512 | injection_target_token | 14.6546 | 14.579 | 15.0265 | 14.5219 | 15.9753 | 0.279086 | 30 | 10 |
| 512 | optimized_mapped_mapping_only | 19.1223 | 18.7192 | 21.167 | 18.2676 | 23.4107 | 1.08086 | 30 | 10 |
| 512 | optimized_residual_only | 18.7194 | 18.6277 | 19.3392 | 18.2282 | 20.5789 | 0.414206 | 30 | 10 |
| 512 | ridge_mapping_only | 22.7248 | 22.5733 | 23.7323 | 22.4167 | 23.9634 | 0.404624 | 30 | 10 |
| 512 | source_prefill | 14.5609 | 14.561 | 14.599 | 14.5067 | 14.7218 | 0.0378667 | 30 | 10 |
| 512 | transfer | 1.54472 | 1.54738 | 1.56866 | 1.47842 | 1.57647 | 0.0210933 | 30 | 10 |
| 2048 | injection_target_token | 14.9667 | 14.8938 | 15.0526 | 14.8218 | 16.8192 | 0.349771 | 30 | 10 |
| 2048 | optimized_mapped_mapping_only | 18.6268 | 18.5554 | 19.2563 | 18.2407 | 19.7706 | 0.32937 | 30 | 10 |
| 2048 | optimized_residual_only | 18.6038 | 18.4909 | 19.322 | 18.1647 | 20.4029 | 0.415509 | 30 | 10 |
| 2048 | ridge_mapping_only | 22.7618 | 22.6832 | 23.2767 | 22.5068 | 24.1464 | 0.315641 | 30 | 10 |
| 2048 | source_prefill | 44.7046 | 44.6773 | 44.9626 | 44.3414 | 45.1191 | 0.177893 | 30 | 10 |
| 2048 | transfer | 1.72447 | 1.70954 | 1.8168 | 1.60994 | 1.83679 | 0.0675119 | 30 | 10 |
| 4096 | injection_target_token | 15.8398 | 15.7486 | 16.4119 | 15.6661 | 17.0395 | 0.290076 | 30 | 10 |
| 4096 | optimized_mapped_mapping_only | 18.4444 | 18.3728 | 18.7047 | 18.051 | 21.0576 | 0.507938 | 30 | 10 |
| 4096 | optimized_residual_only | 18.9327 | 18.3744 | 22.4859 | 17.9397 | 22.5164 | 1.3445 | 30 | 10 |
| 4096 | ridge_mapping_only | 23.0916 | 22.8078 | 24.7233 | 22.5523 | 25.2775 | 0.720372 | 30 | 10 |
| 4096 | source_prefill | 93.5499 | 93.297 | 95.261 | 92.2263 | 95.4661 | 0.821268 | 30 | 10 |
| 4096 | transfer | 2.42163 | 2.42054 | 2.52327 | 2.16591 | 2.55281 | 0.0722769 | 30 | 10 |
| 8192 | injection_target_token | 17.4171 | 17.3391 | 17.7848 | 17.2545 | 18.8036 | 0.290789 | 30 | 10 |
| 8192 | optimized_mapped_mapping_only | 29.0654 | 29.0673 | 29.1469 | 28.9908 | 29.1527 | 0.0475604 | 30 | 10 |
| 8192 | optimized_residual_only | 29.0415 | 29.0413 | 29.11 | 28.9664 | 29.1306 | 0.042918 | 30 | 10 |
| 8192 | ridge_mapping_only | 33.9713 | 33.959 | 34.0644 | 33.8797 | 34.1241 | 0.056318 | 30 | 10 |
| 8192 | source_prefill | 205.816 | 205.728 | 208.769 | 202.08 | 210.41 | 1.65299 | 30 | 10 |
| 8192 | transfer | 3.93916 | 3.9371 | 3.98349 | 3.87786 | 3.99063 | 0.0274643 | 30 | 10 |
| 16384 | injection_target_token | 20.9048 | 20.8164 | 21.301 | 20.7507 | 22.5074 | 0.32713 | 30 | 10 |
| 16384 | optimized_mapped_mapping_only | 51.7183 | 51.7145 | 51.8013 | 51.6122 | 51.8311 | 0.0489697 | 30 | 10 |
| 16384 | optimized_residual_only | 51.6947 | 51.6974 | 51.7599 | 51.5594 | 51.792 | 0.0463278 | 30 | 10 |
| 16384 | ridge_mapping_only | 64.4236 | 64.4353 | 64.495 | 64.312 | 64.5265 | 0.0570168 | 30 | 10 |
| 16384 | source_prefill | 506.232 | 506.223 | 509.314 | 502.392 | 509.852 | 1.71345 | 30 | 10 |
| 16384 | transfer | 6.53763 | 6.53008 | 6.60554 | 6.46355 | 6.61552 | 0.0328767 | 30 | 10 |

### Active/reserved cost, memory, and bytes
| prefix_length | method | source_gpu_seconds | target_gpu_seconds | total_gpu_seconds | active_dollars_per_1000_requests | reserved_gpu_seconds | reserved_dollars_per_1000_requests | transferred_bytes | peak_allocated_gpu_memory_bytes |
|---|---|---|---|---|---|---|---|---|---|
| 128 | direct | 0.0132002 | 0.0155574 | 0.0287576 | 0.0279588 | 0.0575152 | 0.0559176 | 16646144 | `{"cuda:0": 9160360448, "cuda:1": 16332403712}` |
| 128 | optimized_mapped | 0.0132002 | 0.0348073 | 0.0480075 | 0.046674 | 0.0960151 | 0.093348 | 16646144 | `{"cuda:0": 9161857024, "cuda:1": 16390697984}` |
| 128 | ridge_mapped | 0.0132002 | 0.0388588 | 0.052059 | 0.0506129 | 0.104118 | 0.101226 | 16646144 | `{"cuda:0": 9160719872, "cuda:1": 16349049856}` |
| 128 | target_native | 0 | 0.0139874 | 0.0139874 | 0.0135988 | 0.0279748 | 0.0271977 | 0 | `{"cuda:0": 9109379584, "cuda:1": 16350062080}` |
| 512 | direct | 0.0145609 | 0.0163156 | 0.0308765 | 0.0300188 | 0.061753 | 0.0600377 | 66977792 | `{"cuda:0": 9460515328, "cuda:1": 16633085952}` |
| 512 | optimized_mapped | 0.0145609 | 0.0351829 | 0.0497439 | 0.0483621 | 0.0994878 | 0.0967242 | 66977792 | `{"cuda:0": 9466541056, "cuda:1": 16861487104}` |
| 512 | ridge_mapped | 0.0145609 | 0.039367 | 0.0539279 | 0.0524299 | 0.107856 | 0.10486 | 66977792 | `{"cuda:0": 9461959168, "cuda:1": 16700063744}` |
| 512 | target_native | 0 | 0.0199438 | 0.0199438 | 0.0193898 | 0.0398875 | 0.0387796 | 0 | `{"cuda:0": 9258277376, "cuda:1": 16701338112}` |
| 2048 | direct | 0.0447046 | 0.0166166 | 0.0613212 | 0.0596179 | 0.122642 | 0.119236 | 268304384 | `{"cuda:0": 10658782720, "cuda:1": 17836234752}` |
| 2048 | optimized_mapped | 0.0447046 | 0.0355493 | 0.0802539 | 0.0780246 | 0.160508 | 0.156049 | 268304384 | `{"cuda:0": 10682904576, "cuda:1": 18744064000}` |
| 2048 | ridge_mapped | 0.0447046 | 0.0395764 | 0.084281 | 0.0819399 | 0.168562 | 0.16388 | 268304384 | `{"cuda:0": 10664564224, "cuda:1": 18104651776}` |
| 2048 | target_native | 0 | 0.068314 | 0.068314 | 0.0664164 | 0.136628 | 0.132833 | 0 | `{"cuda:0": 9852710912, "cuda:1": 18106712576}` |
| 4096 | direct | 0.0935499 | 0.016983 | 0.110533 | 0.107462 | 0.221066 | 0.214925 | 536739840 | `{"cuda:0": 12259459584, "cuda:1": 19438329856}` |
| 4096 | optimized_mapped | 0.0935499 | 0.0350904 | 0.12864 | 0.125067 | 0.257281 | 0.250134 | 536739840 | `{"cuda:0": 12307696640, "cuda:1": 21252263936}` |
| 4096 | ridge_mapped | 0.0935499 | 0.0403387 | 0.133889 | 0.130169 | 0.267777 | 0.260339 | 536739840 | `{"cuda:0": 12271006208, "cuda:1": 19975184384}` |
| 4096 | target_native | 0 | 0.139743 | 0.139743 | 0.135862 | 0.279487 | 0.271723 | 0 | `{"cuda:0": 10646739456, "cuda:1": 19977245184}` |
| 8192 | direct | 0.205816 | 0.0183082 | 0.224124 | 0.217899 | 0.448249 | 0.435797 | 1073610752 | `{"cuda:0": 15459688960, "cuda:1": 22645032960}` |
| 8192 | optimized_mapped | 0.205816 | 0.0469665 | 0.252783 | 0.245761 | 0.505565 | 0.491522 | 1073610752 | `{"cuda:0": 15556211712, "cuda:1": 26270915072}` |
| 8192 | ridge_mapped | 0.205816 | 0.0517198 | 0.257536 | 0.250382 | 0.515072 | 0.500764 | 1073610752 | `{"cuda:0": 15482804224, "cuda:1": 23718762496}` |
| 8192 | target_native | 0 | 0.302128 | 0.302128 | 0.293735 | 0.604255 | 0.58747 | 0 | `{"cuda:0": 12234289664, "cuda:1": 23722920448}` |
| 16384 | direct | 0.506232 | 0.0202423 | 0.526474 | 0.51185 | 1.05295 | 1.0237 | 2147352576 | `{"cuda:0": 21860196864, "cuda:1": 29058189312}` |
| 16384 | optimized_mapped | 0.506232 | 0.0702653 | 0.576497 | 0.560484 | 1.15299 | 1.12097 | 2147352576 | `{"cuda:0": 22053254144, "cuda:1": 36307949056}` |
| 16384 | ridge_mapped | 0.506232 | 0.0821928 | 0.588425 | 0.57208 | 1.17685 | 1.14416 | 2147352576 | `{"cuda:0": 21907494400, "cuda:1": 31205660672}` |
| 16384 | target_native | 0 | 0.700422 | 0.700422 | 0.680966 | 1.40084 | 1.36193 | 0 | `{"cuda:0": 15409377792, "cuda:1": 31214010880}` |

### Break-even latency
| method | interpolated_prefix_length | prefix_length | status |
|---|---|---|---|
| direct | 1440.27 | 2048 | crossover |
| optimized_mapped | 3085.3 | 4096 | crossover |
| ridge_mapped | 3524.35 | 4096 | crossover |

### Break-even cost
| method | interpolated_prefix_length | prefix_length | status |
|---|---|---|---|
| direct | 1448.8 | 2048 | crossover |
| optimized_mapped | 3109.19 | 4096 | crossover |
| ridge_mapped | 3546.52 | 4096 | crossover |

## Limitations

- The frozen RULER acceptance result is `invalid_experiment`. Native generation truncation was 78.75% and optimized truncation was 55.83%, both above the preregistered 1% gate, so recall acceptance is invalid even though descriptive aggregate F1 was favorable.
- Two critical RULER task-context confidence intervals also crossed the frozen -0.10 non-inferiority margin: multiquery at 4K and multivalue at 8K.
- This report never invents absent values. Sections with missing artifacts or fields are marked as not reported.
- Confidence intervals are descriptive unless the upstream artifact documents preregistered inference.
- Pass/reject/inconclusive is derived only from provided acceptance or audit verdict fields.
- LongBench results are a frozen 60-item pilot, not the full 503-question benchmark.
- The pinned exact-fit LongBench pool could supply only 6 code-repository and 2 structured-data examples under the no-truncation 64K rule; the deterministic freezer redistributed the shortfall, so category estimates are uneven and especially uncertain for those two categories.
- Timing and cost results apply to the reported split-H100 host and runtime. The H100 hourly price is an explicit configurable assumption, not a measured utilization value.

## Exact reproduction commands

The complete model download, case generation, evaluation, scoring, hashing, and validation commands are in `../REPRODUCE.md`.

```bash
python -m research.router.research.real_kv_transfer.campaign_report --protocol-json results/minitron-llama-blog-20260819T000500Z/frozen/campaign-protocol.json --notes-json results/minitron-llama-blog-20260819T000500Z/report/execution-notes.json --audit-json results/minitron-llama-blog-20260819T000500Z/audit/candidate-audit.json --ruler-eval-json results/minitron-llama-blog-20260819T000500Z/ruler/final/evaluation.json --ruler-acceptance-json results/minitron-llama-blog-20260819T000500Z/ruler/final/acceptance.json --longbench-json results/minitron-llama-blog-20260819T000500Z/longbench/final/report.json --ttft-cost-json results/minitron-llama-blog-20260819T000500Z/ttft/final/ttft-cost.json --summary-out results/minitron-llama-blog-20260819T000500Z/report/campaign-summary.json --markdown-out results/minitron-llama-blog-20260819T000500Z/report/BLOG_RESULTS.md --manifest-out results/minitron-llama-blog-20260819T000500Z/report/report-manifest.json
```
