# Qwen3.5-9B to Qwen3.8-27B overnight checkpoint

Checkpoint: 2026-10-19 20:12 PDT

## Completed

- Six real-weight stage-1 structured hybrid-state maps trained on H100s.
- Real-weight mapped continuation smoke passed for all six artifacts.
- Deterministic held-out diagnostics completed on 8 generic-mix prompts and 4 generic-selfstudy prompts at native tails 1, 256, and 1024.
- Twenty-five 100-example canonical screens completed across M0, receiver-native-window, and short-context arms.

## Preliminary conclusion

The typed hybrid-state transfer works end to end and defines a measurable quality/latency frontier, but the current mapper does **not** pass the campaign's strict final-success gate. Pure M0 preserves the largest TTFT advantage but loses too much quality. Replaying 1,024 receiver tokens materially repairs quality while retaining the pre-registered 1.5x timing target, but it remains below native 9B on the long-context aggregate. Replaying 2,048 or 4,096 tokens repairs more quality, at the cost of falling below the 1.5x speed target.

| five completed long-context benchmarks, unweighted mean | A: native 9B | M0 | M1024 | B: native 27B |
|---|---:|---:|---:|---:|
| accuracy | 0.746 | 0.478 | 0.599 | 0.781 |

The five-benchmark mean covers QuALITY, ContractNLI, LongHealth, LongBench v2, and BAMBOO PaperQA. It is a transparent descriptive mean, not the pre-registered paired aggregate. M1024 recovers 12.0 points over M0 and retains a measured 1.53x TTFT speedup, but remains 14.8 points below native 9B and 18.3 points below native 27B. The strongest practical accuracy arm observed so far is replay 2,048; it reaches 0.720 QuALITY, 0.706 ContractNLI, 0.560 LongHealth, 0.454 LongBench, and 0.810 BAMBOO, but its measured TTFT speedup is only 1.27x.

The preliminary recommendation is therefore to continue with the attention-only stage-2 artifact and receiver replay, not to deploy pure M0. The next technical priority is better recurrent-state transfer so that less native replay is required. Code generation and summarization remain major failure modes: BigCodeBench is 0.004 for stage 1 and 0.212 for attention stage 2, versus 0.494 for native 9B and 0.614 for native 27B; QMSum key-fact recall is 0.181 and 0.184, versus 0.456 and 0.475 for the native models. Full MATH-500 demonstrates that receiver-policy training can nevertheless matter substantially on selected tasks: stage 2 rises from stage 1's 0.484 to 0.820, but remains below native 9B at 0.890 and native 27B at 0.936.

## Stage-1 diagnostics

| map | generic-mix M0 KL | selfstudy M0 KL | attention NRMSE, mix | conv NRMSE, mix | recurrent NRMSE, mix |
|---|---:|---:|---:|---:|---:|
| `a001` | 0.6212 | 8.5806 | 0.5350 | 0.6876 | 0.8136 |
| `a01` | 0.6485 | 8.9812 | 0.5352 | 0.6873 | 0.8137 |
| `a1` | 0.7530 | 9.5761 | 0.5438 | 0.6887 | 0.8145 |
| `ctx8192` | 0.6728 | 8.8309 | 0.5360 | 0.6874 | 0.8144 |
| `nu2` | 1.0593 | 10.9681 | 0.5897 | 0.7572 | 0.8168 |
| `nu8` | 0.6429 | **7.8503** | **0.5086** | **0.6465** | **0.8122** |

No mapped prompt met the collapse criterion. The 1,024-token receiver-native tail reduced generic-mix boundary KL to 0.0647 for `a001` and 0.0676 for `nu8`. This validates native replay as the strongest immediate repair, while also showing that recurrent-state reconstruction remains the dominant state-error weakness.

## Canonical 100-example screens

| mapper | benchmark | A native | mapped M0 | B native | chance | retention |
|---|---|---:|---:|---:|---:|---:|
| `a001` | QuALITY letters | 0.83 | 0.42 | 0.83 | 0.25 | 0.2931 |
| `nu2` | QuALITY letters | 0.83 | 0.41 | 0.83 | 0.25 | 0.2759 |
| `nu8` | QuALITY letters | 0.83 | 0.40 | 0.83 | 0.25 | 0.2586 |
| `nu2`, native window 1024 | QuALITY letters | 0.83 | **0.62** | 0.83 | 0.25 | **0.6379** |
| `a001` | ContractNLI letters | 0.76 | 0.33 | 0.77 | 0.3333 | -0.0076 |
| `nu2` | ContractNLI letters | 0.76 | 0.42 | 0.77 | 0.3333 | 0.1985 |
| `nu8` | ContractNLI letters | 0.76 | 0.30 | 0.77 | 0.3333 | -0.0763 |
| `nu2`, native window 1024 | ContractNLI letters | 0.76 | **0.59** | 0.77 | 0.3333 | **0.5878** |

These are preliminary screens, not final claims. Pure M0 mapping remains substantially below both native models. Replaying the final 1,024 receiver tokens is the first arm to recover a majority of the native-over-chance gap on both benchmarks.

### Receiver-native replay ablation

| mapper | native replay | QuALITY | ContractNLI |
|---|---:|---:|---:|
| `nu2` | 256 | 0.51 | 0.57 |
| `nu2` | 512 | 0.56 | 0.50 |
| `nu2` | 1024 | 0.62 | 0.59 |
| `nu2` | 2048 | **0.71** | **0.68** |
| `a001` | 1024 | 0.61 | **0.63** |

The trend is strongest and monotonic for QuALITY. ContractNLI is noisier at 100 examples, but both 1,024 and 2,048 replay recover substantially more quality than M0. At 2,048 replay, `nu2` retains about 79% of the native-over-chance gap on both long-context screens.

### Short-context M0 screens

| mapper | HellaSwag | PIQA | ARC-Challenge |
|---|---:|---:|---:|
| `a001` | 0.66 | **0.85** | **0.95** |
| `nu2` | 0.40 | 0.59 | 0.93 |
| `nu8` | **0.67** | 0.83 | **0.95** |
| 9B native | 0.87 | 0.92 | 0.96 |
| 27B native | 0.90 | 0.93 | 0.98 |

`a001` and `nu8` are the leading pure-M0 maps on short tasks. `nu2` remains useful mainly when paired with receiver-native replay, so mapper selection should be arm-specific rather than based only on state NRMSE or boundary KL.

## Stage-2 receiver-policy refinement

Typed-cache policy generation and Hopper backward training now run end to end. Five 20-step artifacts and four 40-step correction-family ablations completed on real weights.

| base | rank | learning rate | heldout KL, step 0 | best heldout KL | best step |
|---|---:|---:|---:|---:|---:|
| `a001` | 8 | 3e-4 | 1.1406 | 1.0622 | 20 |
| `nu8` | 8 | 3e-4 | 0.8541 | **0.6131** | 20 |
| `nu2` | 8 | 3e-4 | 1.3190 | 1.2783 | 20 |
| `nu2` | 8 | 1e-4 | 1.3190 | 1.3050 | 16 |
| `nu2` | 16 | 1e-4 | 1.3190 | 1.2932 | 20 |

`nu8` rank 8 at 3e-4 is the clear policy-KL winner. However, the first canonical screens show that the heldout KL gain does not directly improve pure M0 accuracy: stage-2 `nu8` scored 0.40 QuALITY and 0.29 ContractNLI, essentially unchanged from its stage-1 M0 scores. With a 1,024-token native replay it scored 0.61 QuALITY and **0.69 ContractNLI**, the best ContractNLI result so far. Its short-task scores were 0.66 HellaSwag, 0.84 PIQA, and 0.95 ARC-Challenge, also approximately unchanged. This means the current receiver-policy objective improves the repaired continuation regime more reliably than the raw mapped boundary.

### Forty-step correction-family ablation

| stage-1 base | correction | rank | heldout KL, step 0 | best heldout KL | best step |
|---|---|---:|---:|---:|---:|
| `nu8` | attention only | 8 | 0.8541 | 0.4758 | 40 |
| `nu8` | convolution only | 8 | 0.8541 | 0.8541 | 0 |
| `nu8` | recurrent only | 8 | 0.8541 | 0.7465 | 40 |
| `nu8` | attention + convolution + recurrent | 16 | 0.8541 | **0.4080** | 40 |

Attention corrections account for nearly all useful receiver-policy improvement. Convolution-only refinement did not improve the heldout objective. The all-state rank-16 artifact has the best heldout KL, but that proxy does not select the strongest benchmark arm.

| artifact and deployment arm | QuALITY | ContractNLI |
|---|---:|---:|
| attention-only rank 8, M0 | 0.40 | 0.40 |
| attention-only rank 8, native replay 1024 | 0.61 | 0.70 |
| attention-only rank 8, native replay 2048 | **0.71** | **0.73** |
| all-state rank 16, M0 | **0.46** | 0.36 |
| all-state rank 16, native replay 1024 | 0.58 | 0.69 |

These are 100-example screens. The promoted preliminary arm is attention-only rank 8 with a 2,048-token receiver-native replay. It matches the best QuALITY screen from stage 1 and raises ContractNLI from 0.68 to 0.73. Relative to the corresponding native baselines, it retains about 79% of the QuALITY and 91% of the ContractNLI native-over-chance gaps.

## Split-GPU TTFT

The protocol used two H100 80GB GPUs, three warmups, 30 repetitions, and two QuALITY contexts with a median length of 7,157.5 tokens.

| arm | median TTFT | native 27B TTFT | speedup | saved |
|---|---:|---:|---:|---:|
| `a001` M0 context handoff | 350.5 ms | 756.0 ms | **2.16x** | 405.5 ms |
| stage-2 attention-only M0 context handoff | 392.2 ms | 750.0 ms | **1.91x** | 357.8 ms |
| `nu2` with native window 1024 | 446.8 ms | 760.1 ms | **1.70x** | 313.3 ms |
| stage-2 attention-only with native window 1024 | 501.6 ms | 765.4 ms | **1.53x** | 263.9 ms |
| stage-2 attention-only with native window 2048 | 598.5 ms | 757.7 ms | **1.27x** | 159.2 ms |
| stage-2 attention-only with native window 4096 | 789.4 ms | 760.9 ms | **0.96x** | -28.4 ms |

The promoted attention-only mapper's pure handoff preserves a 1.91x TTFT speedup on the measured QuALITY contexts, but its full accuracy is only 0.496. Replaying 1,024 receiver tokens gives 1.53x speedup, while the 2,048-token promoted arm trades more speed for quality and still preserves a measured 1.27x speedup. At 2,048 replay, mapper plus transfer accounts for about 42.8 ms and native replay about 288.9 ms at the median. The 4,096-token arm raises accuracy further but takes 789.4 ms versus 760.9 ms for native 27B on the 7,157.5-token median QuALITY context, so it no longer provides a TTFT advantage. The measured frontier is therefore M0 at 1.91x, replay 1,024 at 1.53x, replay 2,048 at 1.27x, and replay 4,096 at 0.96x.

## Overnight full-screen results

The initial sixteen-H100 full-screen wave completed across Deepseek, Hannah, and Nipun. Deepseek ran the 2,048-replay long-context suite and replay controls, Hannah ran 4,096 replay and timing, and Nipun ran short-context and artifact-family controls. A second wave is using freed GPUs for correction-family, stage-one, and additional artifact-family ablations.

Every job uses the pinned Qwen revisions, receiver tokenizer, a single generic artifact, isolated resumable caches, and up to the benchmark's full canonical example count. The committed launch scripts make the allocation reproducible.

The first full long-context ablation has completed on all 84 BAMBOO PaperQA 16k questions:

| arm | accuracy | native-over-chance retention |
|---|---:|---:|
| native 9B | 0.8571 | n/a |
| attention-only mapper, M0 | 0.7262 | 0.7547 |
| attention-only mapper, native replay 1024 | 0.7381 | 0.7736 |
| attention-only mapper, native replay 2048 | 0.8095 | 0.8868 |
| attention-only mapper, native replay 4096 | **0.8333** | **0.9245** |
| native 27B | 0.8810 | 1.0000 |

A 2,048-token receiver replay recovers 8.3 accuracy points over pure mapping, while 4,096 replay recovers 10.7 points and retains 92.5% of the receiver's native-over-chance margin. The timing frontier shows that 2,048 replay remains faster than native 27B at 1.27x, whereas 4,096 replay is slightly slower at 0.96x.

Additional full canonical results now available:

| benchmark | n | native 9B | mapped M0 | replay 1024 | replay 2048 | replay 4096 | native 27B |
|---|---:|---:|---:|---:|---:|---:|---:|
| QuALITY | 500 | 0.824 | 0.496 | 0.658 | 0.720 | **0.816** | 0.864 |
| ContractNLI | 500 | 0.690 | 0.452 | 0.624 | 0.706 | **0.756** | 0.750 |
| LongHealth test | 200 | 0.855 | 0.450 | 0.550 | 0.560 | **0.635** | 0.855 |
| LongBench v2 28k | 97 | 0.505 | 0.268 | 0.423 | 0.454 | **0.474** | 0.557 |

The full QuALITY screen confirms the replay effect with much narrower uncertainty: 2,048-token replay reaches 0.720, while 4,096 replay reaches 0.816 and retains 92.2% of the receiver's native-over-chance margin, nearly matching native 9B at 0.824. ContractNLI rises monotonically from 0.452 M0 to 0.624, 0.706, and 0.756 as replay grows; the 4,096 point estimate slightly exceeds native 27B at 0.750, although their confidence intervals overlap. LongHealth similarly reaches 0.635 at 4,096 replay, or 66.4% retention. LongBench v2 rises from near-chance 0.268 M0 to 0.423, 0.454, and 0.474 across 1,024, 2,048, and 4,096 replay, with the largest replay recovering 73.1% of the receiver margin.

The stage-1 versus stage-2 replay controls are mixed rather than uniformly favorable to distillation. At 4,096 replay, stage 1 scores 0.804 QuALITY and 0.762 ContractNLI, while the attention-only stage-2 artifact scores 0.816 and 0.756. On BAMBOO, stage 2 scores 0.8333 versus 0.7976 for stage 1, a 3.6-point gain. On LongHealth at 4,096 both score 0.635, and on LongBench at 2,048 both score 0.454. Stage 2 therefore improves selected tasks but does not dominate stage 1, so its promotion is based on broader benchmark and policy-KL evidence.

The canonical split-GPU timing run confirms that 4,096 replay is not a latency-efficient deployment point at the measured 7k context length: it is 0.96x native 27B TTFT. Accuracy and speed therefore define a real frontier rather than a single dominant replay length.

The artifact-selection controls support the attention-only promotion despite the all-state artifact's lower heldout KL, but not on every individual benchmark. At 2,048 replay, attention-only rank 8 beats all-state rank 16 on BAMBOO, 0.8095 versus 0.7976, and LongBench, 0.454 versus 0.423. On the full 500-example QuALITY and ContractNLI screens, all-state scores 0.714 and 0.704, compared with 0.720 and 0.706 for attention-only. On LongHealth, however, all-state scores 0.580 versus 0.560 for attention-only. At M0, all-state is slightly better on QuALITY, 0.514 versus 0.496, but worse on ContractNLI, 0.436 versus 0.452. The aggregate evidence favors the smaller attention-only correction, while the LongHealth result shows that all-state corrections may help selected recurrent-state-sensitive tasks.

The full 2,048-replay correction-family comparison shows small, task-dependent differences:

| stage-2 correction family | QuALITY | ContractNLI |
|---|---:|---:|
| attention only | **0.720** | 0.706 |
| convolution only | 0.716 | 0.706 |
| recurrent only | 0.714 | **0.710** |
| all state | 0.714 | 0.704 |

Attention-only has the best QuALITY result and recurrent-only has the best ContractNLI result, but the spread is at most 0.6 points. This agrees with the heldout KL result that attention corrections carry most of the gain, while also showing that benchmark differences among correction families are small after native replay.

The full 500-example short-context M0 comparison is also complete:

| benchmark | native 9B | stage-1 mapped M0 | attention stage-2 mapped M0 | native 27B |
|---|---:|---:|---:|---:|
| HellaSwag | 0.850 | 0.618 | **0.622** | 0.892 |
| PIQA | 0.882 | **0.808** | 0.786 | 0.888 |
| ARC-Challenge | 0.952 | **0.918** | 0.890 | 0.984 |

Pure M0 transfer remains task dependent. Stage 2 gains 0.4 points on HellaSwag but loses 2.2 points on PIQA and 2.8 points on ARC-Challenge relative to stage 1. Together with the long-context controls, this means stage-2 policy KL improvement does not yet translate into a uniformly better generic mapper. Stage 1 and attention-only stage 2 remain co-candidates pending the reasoning and generation suites.

## Midnight reasoning checkpoint

The repository's real `kvt.reason` acceptance path initially failed because the continuous generator assumed every prefix was a legacy tuple cache and indexed `c[0][0]`. Qwen3.5 correctly returns a typed `Qwen35Cache` whose linear layers carry convolution and recurrent states. Commit `9fb8fc0b` adds a Qwen-specific continuous generator that left-pads full-attention histories, batches fixed linear states, reuses the native dynamic cache between decode steps, and rebuilds it only when rows are refilled.

A real-weight two-row ZebraLogic smoke then completed on one H100 with the stage-2 attention artifact: 2 prompts, 32 generated tokens each, 59.3 ms per decode step, 34 aggregate tokens/s, and 72.5 GB peak HBM. Both rows produced coherent reasoning and ended only because the deliberately short 32-token smoke budget was exhausted. This validates the typed cache, mapper, batched decode, result writer, and public reasoning CLI together.

Eight independent H100 jobs are now active for the overnight reasoning comparison. Each uses batch 2, a 4,096-token generation budget, isolated result/cache roots, and either stage 1 or attention-only stage 2:

| GPU pair | benchmark | examples | deployment arm |
|---|---|---:|---|
| 0-1 | ZebraLogic | 40 per artifact | M0 |
| 2-3 | QuALITY thinking | 50 per artifact | receiver replay 2,048 |
| 4-5 | ContractNLI thinking | 50 per artifact | receiver replay 2,048 |
| 6-7 | LongHealth thinking | 30 per artifact | receiver replay 2,048 |

After launch, all eight mapped processes were live. Observed HBM usage ranged from 69.9 to 76.8 GB and GPU utilization from 56% to 96%, confirming that the full eight-GPU wave is executing rather than queued.

Eight additional H100s on the Hannah and Nipun hosts were then assigned to matched native baselines for the same item counts and 4,096-token budgets: native 9B and native 27B for each of ZebraLogic, QuALITY thinking, ContractNLI thinking, and LongHealth thinking. All eight native jobs were live after model loading. Native-9B jobs used 18.4 to 23.3 GB HBM, native-27B jobs used 53.4 to 62.1 GB, and every GPU showed active utilization. The overnight reasoning comparison therefore has mapped stage 1, mapped stage 2, native 9B, and native 27B running concurrently rather than comparing against stale baselines.

The first reasoning-on screens have completed and were archived with valid JSONL rows:

| benchmark | n | native 9B | stage 1 | attention stage 2 | native 27B | transfer arm |
|---|---:|---:|---:|---:|---:|---|
| QuALITY thinking | 50 | 0.660 | 0.460 | 0.480 | 0.640 | replay 2,048 |
| ContractNLI thinking | 50 | 0.480 | 0.500 | **0.540** | **0.540** | replay 2,048 |
| LongHealth thinking | 30 | 0.500 | 0.400 | 0.400 | 0.667 | replay 2,048 |
| ZebraLogic | 40 | 0.600 | 0.150 | 0.150 | 0.525 | M0 |

The strongest preliminary result is ContractNLI thinking, where stage 2 matches native 27B at 0.540 and exceeds both stage 1 and native 9B on the fixed 50-item screen. QuALITY shows a smaller stage-2 gain over stage 1, 0.480 versus 0.460, but both remain below the native arms. LongHealth is unchanged by stage 2 at 0.400 and remains well below both natives, consistent with the earlier evidence that recurrent-state transfer is the weakest part of the mapper. ZebraLogic is the clearest failure mode: both mapped artifacts reach only 0.150 versus 0.600 for native 9B and 0.525 for native 27B. Stage-2 attention refinement does not improve the symbolic-logic failure.

The expanded 100-item QuALITY-thinking comparison is also complete:

| benchmark | n | native 9B | stage 1 | attention stage 2 | native 27B | transfer arm |
|---|---:|---:|---:|---:|---:|---|
| QuALITY thinking | 100 | 0.660 | **0.460** | 0.450 | 0.670 | replay 2,048 |
| ContractNLI thinking | 100 | 0.530 | 0.590 | **0.600** | 0.560 | replay 2,048 |

The larger QuALITY screen reverses the one-point stage-2 edge seen at 50 items and instead gives stage 1 a one-point edge. Both mapped arms remain about 20 points below the native models. ContractNLI behaves differently: stage 2 gains one point over stage 1, exceeds native 9B by seven points, and exceeds native 27B by four points on the fixed 100-item screen. These point estimates show real task-specific gains, though the sample is still too small for a claim that transfer generally outperforms native decoding.

On the same first 50 QuALITY items, the replay-2,048 correction-family scores are all-state 0.500, attention-only 0.480, stage 1 0.460, convolution-only 0.460, and recurrent-only 0.360. All-state is best for this subset, while recurrent-only materially degrades it. Without replay, attention-only scores 0.320 and all-state scores 0.360, confirming that the native suffix repair remains essential even after stage-2 correction.

On the fixed 50-item ContractNLI family screen, all-state scores 0.600, recurrent-only 0.560, attention-only 0.540, stage 1 scores 0.500, and convolution-only scores 0.500. Here all-state corrections lead by six points over attention-only and ten over stage 1, showing that correction-family effects are task dependent rather than universally dominated by attention-only refinement.

Freed H100s were immediately recycled into paired 50-item MATH-500 M0 generation screens, paired 100-item QMSum screens with 2,048 replay, and additional BAMBOO/LongBench reasoning screens. The first QMSum batch-2 attempt OOMed on the longest contexts at 78.9 GB usage, so both QMSum artifacts were relaunched at batch 1 with expandable CUDA segments. The first LongBench batch-2 attempt similarly OOMed and was relaunched at batch 1. Matched native 9B and native 27B MATH-500 and QMSum jobs completed on four additional H100s.

The first generation and expanded reasoning results are now available:

- **MATH-500, 50 items, M0:** stage 1 scores 0.360 and attention stage 2 scores 0.560 under the canonical `math_verify` scorer, versus 0.600 for both native 9B and native 27B. The receiver-policy refinement therefore recovers 20 points over the stage-1 mapper and closes 83% of the mapped-to-native accuracy deficit on this generation screen.
- **QMSum, 100 items, replay 2,048 for mapped arms:** canonical frozen-key-fact recall is 0.456 for native 9B, 0.181 for stage 1, 0.184 for attention stage 2, and 0.475 for native 27B. ROUGE-L is 0.197, 0.158, 0.163, and 0.196 respectively. Stage 2 barely improves over stage 1 and remains 27.2 points below native 9B, so the current transfer does not preserve summarization quality even with receiver replay.
- **BAMBOO reasoning, 30 items, replay 2,048:** native 9B scores 0.633, stage 1 scores 0.533, attention stage 2 scores 0.600, and native 27B scores 0.533. Stage 2 gains 6.7 points over stage 1, comes within 3.3 points of native 9B, and exceeds the native-27B point estimate on this small fixed subset.

The batch-1 LongBench comparison is complete on 30 fixed items: native 9B scores 0.267, stage 1 and attention stage 2 each score 0.400 with 2,048-token replay, and native 27B scores 0.667. Transfer recovers 30% of the native-9B-to-native-27B accuracy gap on this subset. All four MATH arms are complete and canonically scored.

The third wave completed all twelve jobs without failures. Its larger and full-dataset reasoning screens are:

| benchmark | n | native 9B | stage 1 | attention stage 2 | native 27B | transfer arm |
|---|---:|---:|---:|---:|---:|---|
| LongHealth thinking | 100 | 0.600 | 0.390 | 0.450 | **0.630** | replay 2,048 |
| BAMBOO PaperQA thinking | 84 | **0.655** | 0.524 | 0.583 | 0.631 | replay 2,048 |
| ZebraLogic | 40 | 0.600 | **0.625** | 0.575 | 0.525 | replay 2,048 |

Stage 2 improves over stage 1 by six points on both LongHealth and BAMBOO. It remains 15 to 18 points below the native models on LongHealth, but closes to within 4.8 points of native 27B and 7.2 points of native 9B on the full BAMBOO screen. ZebraLogic provides the strongest evidence that receiver replay repairs the symbolic-logic collapse: stage 1 rises from 0.150 at M0 to 0.625 with replay 2,048, and stage 2 rises from 0.150 to 0.575. The stage-1 replay arm slightly exceeds both native point estimates on the fixed 40-item Zebra screen, although the sample is too small to claim superiority.

The third-wave LongBench correction-family controls also completed on the same fixed 30 items:

| artifact | LongBench thinking accuracy | replay |
|---|---:|---:|
| stage 1 | 0.400 | 2,048 |
| attention stage 2 | 0.400 | 2,048 |
| recurrent stage 2 | 0.433 | 2,048 |
| all-state stage 2 | **0.467** | 2,048 |
| native 9B | 0.267 | n/a |
| native 27B | **0.667** | n/a |

All-state gains 6.7 points over attention-only and stage 1 on this subset, while recurrent-only gains 3.3 points. This is consistent with long-context reasoning benefiting from corrections beyond attention, despite attention-only remaining the smaller and more reliable general candidate.

All raw JSONL files and logs for the third wave are archived under `raw/reasoning/reason-wave3-20261020/`.

The fourth correction-family wave completed all eight repaired jobs. Combined with the earlier stage-1, attention, and native controls, its 2,048-replay results are:

| benchmark | stage 1 | attention | convolution | recurrent | all state | native 9B | native 27B |
|---|---:|---:|---:|---:|---:|---:|---:|
| LongHealth thinking, n=100 | 0.390 | **0.450** | 0.390 | 0.440 | 0.440 | 0.600 | 0.630 |
| BAMBOO thinking, n=84 | 0.524 | **0.583** | 0.524 | 0.560 | 0.560 | 0.655 | 0.631 |
| LongBench thinking, n=30 | 0.400 | 0.400 | 0.400 | 0.433 | **0.467** | 0.267 | 0.667 |
| ZebraLogic, n=40 | 0.625 | 0.575 | n/r | n/r | 0.575 | 0.600 | 0.525 |

Attention-only remains the strongest stage-2 family on the larger LongHealth and full BAMBOO screens. All-state is strongest on the small LongBench subset, while convolution-only never improves over stage 1 on these three benchmarks. All-state does not improve ZebraLogic over attention-only, and both trail the stage-1 replay arm. This makes stage 1 plus replay and attention stage 2 plus replay the two defensible general deployment candidates; the larger all-state artifact is a task-specific LongBench candidate rather than the default.

The two missing code-generation suites now use newly rebuilt canonical frozen splits rather than substitute data. DevEval's repeated gold check retained 1,291 of 1,825 candidates and selected 500 evaluation items across 77 repositories. BigCodeBench's three repeated gold runs retained 1,132 of 1,140 tasks and selected 500 evaluation items across 94 library groups. The split, scorable set, builder log, and DevEval manifest are archived under `raw/code-provenance/` with SHA-256 digests recorded by the archive.

All eight GPU generation arms are live and error-free. DevEval currently has 231 native-9B, 140 stage-1, 146 stage-2, and 167 native-27B rows. BigCodeBench currently has 169 native-9B, 63 stage-1, 143 stage-2, and 86 native-27B rows. The unequal counts reflect throughput differences, not differing item sets; every arm targets the same frozen 500-item order and uses the canonical retry budget.

After the fourth reasoning wave freed Deepseek, four H100s were assigned to the complete 500-item MATH screen for native 9B, stage 1, attention stage 2, and native 27B. The other four H100s run items 250 through 499 of the same verified BigCodeBench split, one per arm, to accelerate the slower code screen. These tail shards use the exact result keys and frozen order of the primary Nipun jobs so the disjoint rows can be merged without changing the benchmark definition. All eight processes passed dataset loading and entered real model loading or generation.

QMSum judging is complete for all four arms. The scorer froze 2 to 8 key facts for each of the 274 evaluation items using pinned Gemini 2.5 Flash settings, then judged each arm's same 100 generated items with zero missing judgments. Complete generations, score rows, frozen facts, logs, and SHA-256 manifest are archived under `raw/generation/qmsum-100/`.

## 06:23 PDT generation checkpoint

All three generation hosts were inspected through live GPU utilization, process commands, result JSONL files, and logs. No model-generation traceback, OOM, or scorer failure was present. The first canonical full result is complete:

| benchmark | arm | items | canonical passes | pass@1 |
|---|---|---:|---:|---:|
| BigCodeBench | native Qwen3.5-9B | 500 | 247 | **0.494** |
| BigCodeBench | stage-1 mapper | 500 | 2 | **0.004** |
| BigCodeBench | stage-2 attention mapper | 500 | 106 | **0.212** |
| BigCodeBench | native Qwen3.8-27B | 500 | 307 | **0.614** |
| DevEval | native Qwen3.5-9B | 500 | 205 | **0.410** |
| DevEval | stage-1 mapper | 500 | 120 | **0.240** |
| DevEval | stage-2 attention mapper | 500 | 130 | **0.260** |
| DevEval | native Qwen3.8-27B | 500 | 259 | **0.518** |

The BigCodeBench score uses the frozen 500-item, 94-library-group split and the verified `bcb-score-v1+env-966da43a1f1b` execution environment. The first pass contained 497 normal completions, two loops, and one out-of-budget row. The budget retry passed that row, producing 247 merged passes. Results, retry, generation log, scorer log, and SHA-256 manifest are archived under `raw/generation/bcb-native9/`.

The DevEval score uses the frozen 500-item, 77-repository split and the repository harness isolated in the verified DevEval environment. Native 9B's first pass produced 201 passes; retrying its 49 budget-limited rows added four passes, for 205 merged passes. Native 27B produced 258 first-pass passes and one additional retry pass, for 259. Stage 1 produced 119 first-pass passes and one additional retry pass, for 120. Results and SHA-256 manifests are archived under `raw/generation/deveval-native9/`, `raw/generation/deveval-stage1/`, and `raw/generation/deveval-native27/`.

The BigCodeBench mapped arms completed by fail-closed merging of their primary and disjoint tail outputs. Stage 1 scored only 2/500 and none of its fourteen budget retries passed the canonical execution harness. Attention stage 2 scored 104/500 on the first pass; five budget retries added two passes, for 106/500. Native 27B scored 306 first-pass passes and one retry pass, for 307/500. Stage 2 is a large improvement over stage 1 but retains only 34.5% of native-27B BigCodeBench pass@1 and remains well below native 9B's 247/500, so the current M0 mapper does not preserve code-generation capability. Evidence is archived under `raw/generation/bcb-stage1/`, `raw/generation/bcb-stage2/`, and `raw/generation/bcb-native27/`.

The attention-stage-2 DevEval arm scores 130/500 after retries, versus 120/500 for stage 1, 205/500 for native 9B, and 259/500 for native 27B. Stage 2 gains ten passes, or 2.0 points absolute, over stage 1, but still loses 15 points absolute to native 9B and 25.8 points to native 27B. Complete evidence is archived under `raw/generation/deveval-stage1/` and `raw/generation/deveval-stage2/`.

Generation was also accelerated rather than left on the original critical path. The stage-2 BigCodeBench primary and items-250-to-499 tail covered all 500 unique IDs. Their merge passed the fail-closed settings and duplicate-consistency checks. The redundant generation processes were replaced by one five-row retry job, and the complete arm is now canonically scored and archived.

Six additional H100s were provisioned on the Lily, Megha, and David hosts. The exact campaign environment, code, pinned checkpoints, mapper artifacts, and frozen MATH split were deployed and hash-checked. Megha and David now run four disjoint native MATH shards. Lily exposed a host-level CUDA initialization failure despite healthy `nvidia-smi`; GPU reset, fabric-manager repair, and a reboot did not clear CUDA error 802, so its two GPUs were excluded rather than risking invalid runs. Freed original H100s were reassigned to stage-1 and stage-2 MATH shards. After DevEval completed, Hannah's four H100s were assigned to native-9B items 250-499 and stage-1/stage-2 items 125-249, closing the remaining native-9B coverage gap and accelerating the mapped lower halves. All shards use the same frozen split and canonical retry budget.

## 08:15 PDT MATH-500 checkpoint

All five usable GPU hosts were inspected through their detached processes, JSONL outputs, logs, and live GPU utilization. No traceback, CUDA OOM, runtime error, or assertion failure was found. Exact unique-ID coverage from first-pass files was 450/500 for native 9B, 374/500 for native 27B, 318/500 for stage 1, 410/500 for attention stage 2, and 75/500 for the optional all-state stage-2 ablation. No arm was merged prematurely. Overlapping shards remain live until one fail-closed 500-ID union is available.

The slowest core gap is stage 1's middle quarter. Nipun's remaining idle H100 was assigned to a new stage-1 items-150-to-249 shard. The optional all-state MATH ablation runs as disjoint lower and upper halves on David and Nipun. Together with the existing Deepseek, Hannah, Megha, and David shards, all 20 usable H100s are now doing campaign work. Lily's two GPUs remain excluded by the host-level CUDA error 802.

At the 18-hour checkpoint, the optional all-state MATH ablation was deferred to protect the 24-hour preliminary deadline. Its partial outputs were preserved. Those two H100s were reassigned to the final native-9B and native-27B 50-item blocks, while the stage-1, attention-stage-2, and existing native shards continue. The primary A/M0/M1024/B quality and TTFT evidence is already complete; the full MATH screen is the remaining report enhancement rather than a blocker for the preliminary conclusion.

## 08:50 PDT MATH-500 checkpoint

Exact first-pass unique-ID coverage reached 500/500 for native 9B, 460/500 for native 27B, 402/500 for stage 1, and 477/500 for attention stage 2. The native-9B union was built from the primary and disjoint upper shard using the fail-closed merger; it accepted 500 unique rows with compatible settings and consistent overlaps. The canonical `math_verify` scorer passed 445/500 first-pass rows, for 0.890 pass@1 before budget retries. Forty-four out-of-budget rows are now running through the canonical 16,384-token retry path on Hannah.

The redundant native-9B primary process was stopped only after the complete union was verified and scored. Its H100 was immediately reassigned to a stage-1 items-125-to-199 shard. Native 27B, stage 1, and attention stage 2 remain in active final coverage; no failing process or invalid shard was observed.

## 09:40 PDT preliminary-report freeze

Four full 500-item MATH-500 first-pass arms are now complete, canonically scored, checksum-verified, and archived:

| arm | first-pass pass@1 | passes | budget-limited or malformed rows |
|---|---:|---:|---|
| native Qwen3.5-9B | 0.890 | 445/500 | 44 out of budget, 2 looped |
| stage 1 | 0.484 | 242/500 | 54 out of budget, 6 without a boxed answer, 18 looped |
| attention stage 2 | 0.820 | 410/500 | 27 out of budget, 12 without a boxed answer, 4 looped |
| native Qwen3.8-27B | **0.936** | 468/500 | 27 out of budget |

Attention stage 2 gains 33.6 points over stage 1, closing 82.8% of the stage-1-to-native-9B deficit. It still trails native 9B by 7.0 points and native 27B by 11.6 points on this first pass. Unlike BigCodeBench and DevEval, MATH therefore shows substantial receiver-policy recovery and capability retention, but the mapper still does not match the smaller source model. Budget retries remain active and may raise all four arms; the frozen table deliberately reports the directly comparable first pass rather than mixing arms with incomplete retry coverage.

The stage-2 union contains exactly 500 unique IDs and 500 canonical score rows. It was assembled using deterministic primary-first precedence, adding range-shard rows only for IDs absent from the primary output. Forty-five independently sampled overlap IDs had different text and were excluded rather than double-counted or silently substituted. This sampling-overlap limitation is recorded in the archive README. The complete first-pass evidence and SHA-256 manifest are under `raw/generation/math500-full-first-pass/`.

Stage 1 reached 500/500 unique first-pass IDs at 10:19 PDT and scored 242/500. Its 54 budget-limited rows were immediately assigned to the freed Deepseek H100 for canonical retries. The native-9B, attention-stage-2, and native-27B retry jobs also remain active on Hannah and Nipun. QMSum generation and frozen-key-fact judging are complete for all four arms with zero missing judgments. Lily's two GPUs remain excluded because CUDA error 802 persisted after reset, fabric-manager repair, and reboot.

## Evidence

Raw deterministic diagnostics: `raw/stage1-six-map-diagnostics.json`.
