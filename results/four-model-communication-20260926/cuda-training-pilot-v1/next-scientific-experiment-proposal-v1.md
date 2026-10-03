# Next scientific experiment: paired source-sensitivity ablation

## Evidence and hypothesis

The completed CUDA pilot established a usable FP32 training runtime, not quality. On the four factual smoke cases, the parent mapped score was 1/4 and the 64-update endpoint was 0/4; natural-document mean NLL excess worsened from 0.44636 to 0.52779, so step 0 was selected. Separately, the frozen 32-case CUDA counterfactual diagnostic found that native generations changed for 32/32 source swaps while mapped generations were unchanged for 27/32. Among 30 native-valid cases, every normalized mapped source response was classified weak and median response was approximately -0.000054.

The next experiment should test one hypothesis: **the current CE+KL+MSE objective permits a source-insensitive shortcut, and an explicit paired-source ranking term can make the mapper use source differences.** Failure to fit even training-pair source margins would instead point toward an information/architecture bottleneck. Development failure after successful training-pair fit would point toward generalization or case coverage. These are diagnostic interpretations, not causal conclusions from loss alone.

## One bounded matched experiment

Run two sequential arms from the identical bound step-4608 parent, each with a fresh optimizer and the completed GH200 FP32 runtime. Do not initialize from the failed pilot endpoint.

- Predeclare 32 pairs from the exact 64 scheduled pilot training cases. Pair deterministically within category where possible, require distinct case IDs and different gold continuation/answer digests, and bind the resulting order before model load. Each arm performs 32 updates and consumes every scheduled case once. No development or held-out identity enters training.
- The **control arm** retains CE=1, KL=1, MSE=.02 and the pilot optimizer. The **sensitivity arm** retains those terms and adds a symmetric sequence-log-likelihood ranking loss. For pair A/B, require A's gold to score at least one nat per supervised token higher with source A than source B, and conversely for B. Fix coefficient 1.0 and margin 1.0 before execution; do not tune them.
- Both arms execute and record the same own-source and cross-source forwards, schedule, query order, dtypes, kernels, clipping, checkpoints, and measurements. The control computes the ranking statistic with coefficient zero. This matched control distinguishes the new objective from another pass over the data.
- Evaluate both endpoints and the common parent on the already frozen 32-case counterfactual diagnostic (original and counterfactual source for the same query), plus the exact eight pilot development cases as a natural/factual guard. Do not use any prior held-out result, create a new held-out set, select a checkpoint, or promote an endpoint.
- Retain full-native/split-native parity, physical pre-mapper source-zero, target-zero, and no-context arms. Require frozen Phi weights, source-only mapped forwarding, immutable source caches, exact case order, exact+EOS scoring, and the existing token-level preference calculation.

## Preregistered decision

Call the source-sensitivity hypothesis supported for this bounded diagnostic only if the sensitivity arm satisfies all of the following against the fresh matched control:

1. Source-consistent mapped generation changes occur on at least 16/32 counterfactual pairs and on at least eight more pairs than control. The historical 5/32 changes are descriptive only.
2. On the 30 previously native-valid cases, the mapped preference shift has the native direction on at least 24/30 and median native-normalized response is at least 0.05.
3. Combined original+counterfactual exact+EOS improves by at least 8/64, original-source exact+EOS regresses by no more than 2/32, and the four natural-document mean NLL excess worsens by no more than 0.05 relative to control.
4. Physical source-zero exact+EOS is at most 2/32 on each branch, original/counterfactual source-zero logits remain equal within the frozen numeric tolerance, and native/split-native parity still passes.

If both arms improve similarly, attribute the result to matched exposure and mark the objective test inconclusive. If the sensitivity arm establishes positive margins on at least 56/64 training directions but misses the development criteria, stop and investigate generalization/data coverage. If it cannot establish positive margins on 56/64 training directions despite finite nonzero gradients and verified updates, stop objective tuning and test mapper capacity or source representation with a separately planned mechanism study. Passing this diagnostic authorizes only a larger preregistered development study; it does not qualify a route or permit held-out screening. The mesh remains 0/48 qualified.

## Resource bound and input evidence

Execute arms sequentially under the pilot's frozen admission, process-memory ceiling, lock, timeout, and zero-allocation cleanup. The completed 64-update run took about 155 seconds. Thirty-two paired updates expose the same 64 training cases but add cross-source forwards; budget approximately 4–6 minutes per arm and at most 15 minutes including both evaluations and model reuse. Peak model memory should remain at the pilot envelope because arms and forwards are sequential; allow two endpoint adapter checkpoints plus journals, approximately under 1 GiB beyond existing inputs. Fresh admission must verify this bound rather than infer capacity from the estimate.

Evidence bindings: `schedule-v1.json` SHA-256 `748c3550a42495f1223f90bb8b5100ee1c256e4e78ecb010771189fe525dca3f`; parent/endpoint pilot `result.json` `01e3d134609425d239c340ce76616b885427b0592c343f2a88b6246b42e7e4c6`; step-0 summary `0deec813d99669de1c67572f0d1b42293eb817d4ad6ea03b6dbb4383f3e32991`; step-64 summary `c66250453d086f0b1cdc46b7efce1ef8ce2618541e7c6e11bdb89b8839c451c0`; counterfactual score `930af7d8566cd2ef1864f177dfdec3df1614f1d78bab200d6ced12b02eecd8f0`. Execution is conditional on those exact approved inputs being present on GH200; no new upload is part of this proposal.
